"""Compare all SMART features, longer history, hard negatives and location context."""

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from build_western_digital_followup import CONTEXT, ENSEMBLE, LOCATION_LEVELS, OUT, OUTPUT, PERSISTENCE
from build_western_digital_experiment_data import HISTORY
from run_western_digital_experiments import BATCH, CENTER, DAY, DRIVE, LABEL, MAX_BIN, MODEL, THREADS
from run_western_digital_experiments import daily_top_alerts, event_metrics, predict, threshold_for_budget


BUDGET = 20
HASH_BUCKETS = 8


def repeated_hard_negatives(rows, train_end):
    """Flag repeated high scores using out-of-time RF scores from 2025 training only."""
    windows = json.loads((ENSEMBLE / "windows.json").read_text(encoding="utf-8"))["oof"]
    parts = []
    for window in windows:
        start, end = window["start"], window["end"]
        assert end <= train_end and window["train_end"] < start
        prob = np.load(ENSEMBLE / "base" / "rf_history" / f"{window['name']}.npy", mmap_mode="r")
        values = prob[:, 1:].sum(axis=1)
        part = pd.DataFrame(rows[start:end, [DRIVE, DAY, LABEL, MODEL]], columns=["drive", "day", "label", "model"])
        part["score"] = values
        part["row"] = np.arange(start, end, dtype="int32")
        parts.append(part)
    scored = pd.concat(parts, ignore_index=True)
    selected = []
    for _, group in scored.groupby("model", sort=False):
        threshold = group.loc[group.label.eq(0), "score"].quantile(0.997)
        if pd.isna(threshold):
            continue
        n = max(1, int(len(group) * 0.003))
        # Break score ties deterministically instead of marking every zero-score row.
        candidates = group.loc[group.score.ge(threshold) & group.score.gt(0)]
        selected.append(candidates.nlargest(n, "score"))
    alerts = pd.concat(selected).sort_values(["drive", "day"])
    previous = alerts.groupby("drive")["day"].diff()
    indices = alerts.loc[alerts.label.eq(0) & previous.between(1, 14), "row"].to_numpy()
    mask = np.zeros(train_end, dtype=bool)
    mask[indices] = True
    return mask


class Design:
    def __init__(self, matrix, extra, topology, rows, names, train_end, history=False, location=False):
        self.metadata = rows
        self.matrix, self.extra, self.topology = matrix, extra, topology
        self.raw = [i for i, name in enumerate(names) if name.startswith("HDD ")]
        self.columns = self.raw + ([names.index(col) for col in HISTORY] if history else [])
        self.new = list(range(len(PERSISTENCE + CONTEXT))) if history else list(range(len(PERSISTENCE), len(PERSISTENCE + CONTEXT)))
        self.models = np.unique(rows[:train_end, MODEL])
        self.centers = np.unique(rows[:train_end, CENTER]) if location else []
        self.levels = []
        if location:
            for i, title in enumerate(LOCATION_LEVELS):
                known = np.unique(topology[:train_end, i])
                allowed = np.zeros(int(topology[:, i].max()) + 2, dtype=bool)
                allowed[known[known >= 0]] = True
                self.levels.append((title, allowed))
        self.names = ([names[i] for i in self.columns] + [(PERSISTENCE + CONTEXT)[i] for i in self.new]
                      + [f"model_{i}" for i in self.models] + [f"center_{i}" for i in self.centers]
                      + [f"{title}_bucket_{i}" for title, _ in self.levels for i in range(HASH_BUCKETS)])

    def batch(self, start, end):
        metadata = self.metadata[start:end]
        columns = [self.matrix[start:end][:, self.columns], self.extra[start:end][:, self.new],
                   metadata[:, MODEL, None] == self.models]
        if self.levels:
            columns.append(metadata[:, CENTER, None] == self.centers)
        for i, (_, allowed) in enumerate(self.levels):
            codes = self.topology[start:end, i]
            known = (codes >= 0) & allowed[codes]
            hashed = (codes.astype("uint64") * np.uint64(11400714819323198485)) >> np.uint64(61)
            columns.append((hashed[:, None] == np.arange(HASH_BUCKETS)) & known[:, None])
        return np.column_stack(columns).astype("float32", copy=False)


class Batches(xgb.DataIter):
    def __init__(self, design, weights, prefix):
        super().__init__(cache_prefix=str(prefix), on_host=False)
        self.design, self.weights = design, weights
        self.start = 0

    def reset(self):
        self.start = 0

    def next(self, input_data):
        if self.start >= len(self.weights):
            return False
        end = min(self.start + BATCH, len(self.weights))
        input_data(data=self.design.batch(self.start, end), label=self.design.metadata[self.start:end, LABEL],
                   weight=self.weights[self.start:end])
        self.start = end
        return True


class TrainingProgress(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        if (epoch + 1) % 8 == 0:
            print(f"Finished {epoch + 1} trees", flush=True)
        return False


def fit(design, weights, rounds):
    with TemporaryDirectory(dir=OUT) as work:
        source = Batches(design, weights, Path(work) / "train")
        train = xgb.ExtMemQuantileDMatrix(source, nthread=THREADS, max_bin=MAX_BIN)
        booster = xgb.train({"objective": "binary:logistic", "tree_method": "hist", "max_bin": MAX_BIN,
                             "max_depth": 3, "eta": .13, "min_child_weight": 20, "reg_lambda": 5,
                             "nthread": THREADS, "seed": 42}, train, num_boost_round=rounds,
                            callbacks=[TrainingProgress()])
        del train, source
        gc.collect()
    return booster


def within_model_quota(scores, rows):
    alerts = np.zeros(len(rows), dtype=bool)
    for code in np.unique(rows[:, MODEL]):
        mask = rows[:, MODEL] == code
        alerts[mask] = daily_top_alerts(scores[mask], rows[mask], BUDGET)
    return alerts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Run just these candidates and preserve the other results")
    args = parser.parse_args()
    info = json.loads((OUTPUT / "dataset_info.json").read_text(encoding="utf-8"))
    extra_info = json.loads((OUT / "feature_manifest.json").read_text(encoding="utf-8"))
    rows = np.load(OUTPUT / "rows.npy", mmap_mode="r")[:info["used_rows"]]
    matrix = np.load(OUTPUT / "features.npy", mmap_mode="r")[:len(rows)]
    extra = np.load(OUT / "history_context.npy", mmap_mode="r")
    topology = np.load(OUT / "topology.npy", mmap_mode="r")
    assert len(rows) == extra_info["rows"] == len(extra) == len(topology)
    train_end, valid_end = np.searchsorted(rows[:, 2], [1, 2])
    hard = repeated_hard_negatives(rows, train_end)
    default_weights = np.ones(train_end, dtype="float32")
    positive = rows[:train_end, LABEL] == 1
    default_weights[positive] = np.sqrt((~positive).sum() / positive.sum())
    hard_weights = default_weights.copy()
    hard_weights[hard] *= 3
    print(f"{len(rows):,} eligible rows; {hard.sum():,} OOF repeated negative rows weighted", flush=True)
    model_names = {code: name for name, code in info["models"].items()}
    summaries, model_metrics = [], []
    cases = [("all_smart", False, False, False), ("persistence", True, False, False),
             ("persistence_hard", True, True, False), ("persistence_hard_location", True, True, True),
             ("persistence_location", True, False, True)]
    if args.only:
        unknown = set(args.only).difference(case[0] for case in cases)
        if unknown:
            parser.error(f"Unknown candidates: {sorted(unknown)}")
        cases = [case for case in cases if case[0] in args.only]
        for name, records in (("metrics.csv", summaries), ("metrics_by_model.csv", model_metrics)):
            path = OUT / name
            if path.exists():
                old = pd.read_csv(path, encoding="utf-8-sig")
                records.extend(old.loc[~old.experiment.isin(args.only)].to_dict("records"))

    for name, history, weighted, location in cases:
        print(f"Fit {name}: {train_end:,} train rows", flush=True)
        design = Design(matrix, extra, topology, rows, info["features"], train_end, history, location)
        path = OUT / f"{name}.ubj"
        if path.exists():
            model = xgb.Booster()
            model.load_model(path)
        else:
            model = fit(design, hard_weights if weighted else default_weights, rounds=32)
            model.set_attr(feature_columns=json.dumps(design.names), training_rows=str(train_end))
            model.save_model(path)
        val_score = predict(design, model, train_end, valid_end)
        test_score = predict(design, model, valid_end, len(rows))
        threshold = threshold_for_budget(val_score, rows[train_end:valid_end, LABEL], BUDGET)

        for period, scores, frame in (("validation", val_score, rows[train_end:valid_end]),
                                      ("test", test_score, rows[valid_end:])):
            policies = {"frozen_threshold": scores >= threshold, "global_quota": daily_top_alerts(scores, frame, BUDGET),
                        "model_quota": within_model_quota(scores, frame)}
            if period == "test":
                retrospective = threshold_for_budget(scores, frame[:, LABEL], BUDGET)
                policies["diagnostic_fp_cap"] = scores >= retrospective
            ap = average_precision_score(frame[:, LABEL], scores)
            for policy, flags in policies.items():
                stats = event_metrics(flags, frame)
                positive = frame[:, LABEL] == 1
                tp = int((flags & positive).sum())
                precision = tp / flags.sum() if flags.any() else 0.0
                row_recall = tp / positive.sum()
                summaries.append({"experiment": name, "period": period, "policy": policy, "ap": ap,
                                  "accuracy": np.mean(flags == positive), "precision": precision, "row_recall": row_recall,
                                  "f1": 2 * tp / (flags.sum() + positive.sum()), **stats})
                if period == "test" and policy in ("global_quota", "model_quota"):
                    for code, model_name in model_names.items():
                        keep = frame[:, MODEL] == code
                        if keep.any():
                            model_metrics.append({"experiment": name, "policy": policy, "model": model_name,
                                                  **event_metrics(flags[keep], frame[keep])})
        pd.DataFrame(summaries).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(model_metrics).to_csv(OUT / "metrics_by_model.csv", index=False, encoding="utf-8-sig")
        print(pd.DataFrame(summaries).query('experiment == @name and period == "test"')
              [["policy", "events_caught", "events", "false_alerts_per_100k", "precision"]].to_string(index=False), flush=True)
        del model, val_score, test_score
        gc.collect()
    (OUT / "run_details.json").write_text(json.dumps({"eligible_rows": len(rows), "train_rows": int(train_end),
        "validation_rows": int(valid_end - train_end), "test_rows": len(rows) - int(valid_end),
        "hard_negative_rows": int(hard.sum()), "hard_negative_multiplier": 3, "rounds": 32,
        "alert_budget_per_100k": BUDGET}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
