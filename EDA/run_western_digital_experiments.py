"""Fit the Western Digital ablations and evaluate them on future observations."""

import argparse
import gc
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from build_western_digital_experiment_data import HOURS, HISTORY, LOCATION, OUTPUT, PEER, PENDING, RAW, REALLOCATED


BATCH = 240_000
MAX_BIN = 32
THREADS = 4
LABEL = 3
LEAD = 4
DRIVE = 0
DAY = 1
MODEL = 5
CENTER = 6


class Design:
    def __init__(self, matrix, metadata, names, columns, train_end, location=False):
        self.matrix = matrix
        self.metadata = metadata
        self.columns = [names.index(name) for name in columns]
        self.models = np.unique(metadata[:train_end, MODEL])
        self.centers = np.unique(metadata[:train_end, CENTER]) if location else np.array([], dtype="int32")
        self.names = columns + [f"model_{i}" for i in self.models] + [f"center_{i}" for i in self.centers]

    def batch(self, begin, end):
        block = self.metadata[begin:end]
        return np.column_stack([
            self.matrix[begin:end][:, self.columns],
            block[:, MODEL, None] == self.models,
            block[:, CENTER, None] == self.centers,
        ]).astype("float32", copy=False)


class TrainingBatches(xgb.DataIter):
    def __init__(self, design, end, prefix):
        super().__init__(cache_prefix=str(prefix), on_host=False)
        self.design = design
        self.end = end
        self.position = 0

    def reset(self):
        self.position = 0

    def next(self, input_data):
        if self.position >= self.end:
            return False
        end = min(self.position + BATCH, self.end)
        input_data(data=self.design.batch(self.position, end), label=self.design.metadata[self.position:end, LABEL])
        self.position = end
        return True


def fit(design, end, rounds, work):
    labels = design.metadata[:end, LABEL]
    positives = int(labels.sum())
    if not positives:
        raise ValueError("No positive training observations")
    params = {"objective": "binary:logistic", "tree_method": "hist", "max_bin": MAX_BIN, "nthread": THREADS,
              "max_depth": 3, "eta": 0.13, "min_child_weight": 20, "reg_lambda": 5, "seed": 42,
              "scale_pos_weight": math.sqrt((len(labels) - positives) / positives)}
    with TemporaryDirectory(dir=work) as scratch:
        iterator = TrainingBatches(design, end, Path(scratch) / "train")
        data = xgb.ExtMemQuantileDMatrix(iterator, nthread=THREADS, max_bin=MAX_BIN)
        model = xgb.train(params, data, num_boost_round=rounds, verbose_eval=False)
        del data, iterator
        gc.collect()
    return model


def predict(design, model, start, end):
    scores = np.empty(end - start, dtype="float32")
    for begin in range(start, end, BATCH):
        stop = min(begin + BATCH, end)
        scores[begin - start:stop - start] = model.inplace_predict(design.batch(begin, stop))
    return scores


def rule_score(matrix, names, start, end):
    scores = np.zeros(end - start, dtype="float32")
    for name in (PENDING, REALLOCATED, "HDD Uncorrectable Sector Count"):
        np.maximum(scores, np.nan_to_num(matrix[start:end, names.index(name)], nan=0), out=scores)
    return scores


def threshold_for_budget(scores, labels, budget):
    negative = scores[labels == 0]
    allowance = int(budget * len(negative) / 100_000)
    if allowance == 0:
        return float(np.nextafter(negative.max(), np.float32(np.inf)))
    # Reject ties at the boundary so the validation false-alert budget is respected.
    cut = np.partition(negative, len(negative) - allowance - 1)[len(negative) - allowance - 1]
    return float(np.nextafter(cut, np.float32(np.inf)))


def daily_top_alerts(scores, rows, budget):
    alerts = np.zeros(len(rows), dtype=bool)
    boundaries = np.r_[0, np.flatnonzero(np.diff(rows[:, DAY])) + 1, len(rows)]
    quota = 0.0
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        quota += (end - start) * budget / 100_000
        take = int(quota)
        quota -= take
        if take:
            # Mix consecutive drive IDs for stable, outcome-independent tie-breaking.
            hashed = rows[start:end, DRIVE].astype("uint64") * np.uint64(11400714819323198485)
            order = np.lexsort((hashed, -scores[start:end]))
            alerts[start + order[:take]] = True
    return alerts


def event_metrics(alerts, rows):
    positive = rows[:, LABEL] == 1
    flagged = alerts & positive
    events = np.unique(rows[positive, DRIVE]).size
    best_lead = np.zeros(int(rows[:, DRIVE].max()) + 1, dtype="int8")
    np.maximum.at(best_lead, rows[flagged, DRIVE], rows[flagged, LEAD])
    hits = best_lead[best_lead > 0]
    false_alarms = int(np.count_nonzero(alerts & ~positive))
    return {"events": events, "events_caught": len(hits), "recall": len(hits) / events if events else 0,
            "false_alert_rows": false_alarms, "false_alerts_per_100k": 100_000 * false_alarms / np.count_nonzero(~positive),
            "median_lead_days": float(np.median(hits)) if len(hits) else np.nan}


def matched_cases(matrix, rows, names, models):
    """Same model and date, up to five earlier-age-matched controls per event."""
    age = matrix[:, names.index(HOURS)]
    columns = [PENDING, REALLOCATED, "pending_d7", "reallocated_d7", "pending_d7_above_model_peers"]
    indices = [names.index(col) for col in columns]
    matches = []
    for case in np.flatnonzero((rows[:, LEAD] == 7) & np.isfinite(age)):
        date = rows[case, DAY]
        left, right = np.searchsorted(rows[:, DAY], date, side="left"), np.searchsorted(rows[:, DAY], date, side="right")
        pool = np.arange(left, right)
        age_gap = np.abs(age[pool] - age[case])
        controls = (rows[pool, MODEL] == rows[case, MODEL]) & (rows[pool, LABEL] == 0) & (age_gap <= 1000)
        pool = pool[controls]
        if not len(pool):
            continue
        order = np.lexsort((rows[pool, DRIVE], np.abs(age[pool] - age[case])))
        pool = pool[order[:5]]
        record = {"drive_key": int(rows[case, DRIVE]), "model": models[rows[case, MODEL]],
                  "date": str(np.datetime64(int(date), "D")), "split": int(rows[case, 2]), "controls": len(pool)}
        for name, index in zip(columns, indices):
            comparison = matrix[pool, index]
            valid = comparison[np.isfinite(comparison)]
            record[name] = float(matrix[case, index] - np.median(valid)) if len(valid) else np.nan
        matches.append(record)
    cases = pd.DataFrame(matches)
    summary = []
    for (split, group) in cases.groupby("split"):
        for name in columns:
            values = group[name].dropna()
            summary.append({"split": split, "feature": name, "matched_cases": len(values),
                            "cases_higher": int(values.gt(0).sum()), "cases_lower": int(values.lt(0).sum()),
                            "ties": int(values.eq(0).sum()), "median_difference": values.median()})
    return cases, pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--budget", type=float, default=20)
    parser.add_argument("--skip-refit", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip experiments already saved with these settings")
    args = parser.parse_args()
    if args.rounds <= 0 or not 0 < args.budget < 100_000:
        parser.error("rounds must be positive and budget must be between 0 and 100000")

    info = json.loads((OUTPUT / "dataset_info.json").read_text(encoding="utf-8"))
    rows = np.load(OUTPUT / "rows.npy", mmap_mode="r")[:info["used_rows"]]
    matrix = np.load(OUTPUT / "features.npy", mmap_mode="r")[:len(rows)]
    names = info["features"]
    train_end, valid_end = np.searchsorted(rows[:, 2], [1, 2])
    labels_val = rows[train_end:valid_end, LABEL]
    labels_test = rows[valid_end:, LABEL]
    split_summary = {name: {"rows": len(part), "positive_rows": int(part[:, LABEL].sum()),
                             "events": len(np.unique(part[part[:, LABEL] == 1, DRIVE]))}
                     for name, part in zip(("train", "validation", "test"), (rows[:train_end], rows[train_end:valid_end], rows[valid_end:]))}
    print(split_summary, flush=True)
    (OUTPUT / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    raw_smart = [name for name in names if name.startswith("HDD ")]
    experiments = {"A_rule": None, "B_current": RAW, "C_history": RAW + HISTORY,
                   "D_model_peers": RAW + HISTORY + PEER,
                   "E_all_smart": raw_smart + HISTORY + PEER,
                   "F_vault_context": RAW + HISTORY + PEER + LOCATION}
    model_labels = {code: name for name, code in info["models"].items()}
    settings = {"rounds": args.rounds, "budget": args.budget, "eligible_rows": len(rows)}
    settings_path = OUTPUT / "run_settings.json"
    metrics_path = OUTPUT / "experiment_metrics.csv"
    model_metrics_path = OUTPUT / "test_metrics_by_model.csv"
    if args.resume:
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Resume settings differ from the original run")
        metrics = pd.read_csv(metrics_path).to_dict("records") if metrics_path.exists() else []
        model_metrics = pd.read_csv(model_metrics_path).to_dict("records") if model_metrics_path.exists() else []
    else:
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        metrics, model_metrics = [], []
    if not args.resume or not (OUTPUT / "matched_summary.csv").exists():
        cases, paired = matched_cases(matrix, rows, names, model_labels)
        cases.to_csv(OUTPUT / "matched_cases.csv", index=False, encoding="utf-8-sig")
        paired.to_csv(OUTPUT / "matched_summary.csv", index=False, encoding="utf-8-sig")
    test_rows = rows[valid_end:]

    for name, columns in experiments.items():
        if any(metric["experiment"] == name for metric in metrics):
            continue
        print(f"Running {name}", flush=True)
        if columns is None:
            val = rule_score(matrix, names, train_end, valid_end)
            test = rule_score(matrix, names, valid_end, len(rows))
        else:
            design = Design(matrix, rows, names, columns, train_end, location=name == "F_vault_context")
            model_path = OUTPUT / f"{name}.ubj"
            model = fit(design, train_end, args.rounds, OUTPUT)
            model.set_attr(feature_columns=json.dumps(design.names))
            model.save_model(model_path)
            val = predict(design, model, train_end, valid_end)
            test = predict(design, model, valid_end, len(rows))
            del model, design

        threshold = threshold_for_budget(val, labels_val, args.budget)
        val_stats = event_metrics(val >= threshold, rows[train_end:valid_end])
        threshold_alerts = test >= threshold
        fixed_alerts = daily_top_alerts(test, test_rows, args.budget)
        test_stats = event_metrics(threshold_alerts, test_rows)
        fixed = event_metrics(fixed_alerts, test_rows)
        metrics.append({"experiment": name, "validation_threshold": threshold,
                        "validation_ap": average_precision_score(labels_val, val),
                        "test_ap": average_precision_score(labels_test, test),
                        **{f"validation_{k}": v for k, v in val_stats.items()},
                        **{f"test_{k}": v for k, v in test_stats.items()},
                        **{f"daily_budget_{k}": v for k, v in fixed.items()}})
        for code, label in model_labels.items():
            selected_rows = test_rows[:, MODEL] == code
            if not selected_rows.any():
                continue
            subset = test_rows[selected_rows]
            subset_stats = event_metrics(fixed_alerts[selected_rows], subset)
            model_metrics.append({"experiment": name, "model": label, "rows": len(subset), **subset_stats})
        pd.DataFrame(model_metrics).to_csv(model_metrics_path, index=False, encoding="utf-8-sig")
        pd.DataFrame(metrics).to_csv(metrics_path, index=False, encoding="utf-8-sig")
        print(f"{name}: validation {val_stats['events_caught']}/{val_stats['events']}, "
              f"test {test_stats['events_caught']}/{test_stats['events']}, "
              f"fixed daily budget {fixed['events_caught']}/{fixed['events']}", flush=True)
        del val, test

    if not args.skip_refit:
        selected = max(metrics[1:], key=lambda row: (row["validation_recall"], row["validation_ap"]))["experiment"]
        print(f"Refitting {selected} on all eligible periods, after freezing evaluation.", flush=True)
        design = Design(matrix, rows, names, experiments[selected], len(rows), location=selected == "F_vault_context")
        model = fit(design, len(rows), args.rounds, OUTPUT)
        model.set_attr(feature_columns=json.dumps(design.names), selected_experiment=selected,
                       training_rows=str(len(rows)), used_for_metrics="false")
        model.save_model(OUTPUT / "final_all_periods.ubj")
        print(f"Saved final model fit on {len(rows):,} rows: {selected}", flush=True)


if __name__ == "__main__":
    main()
