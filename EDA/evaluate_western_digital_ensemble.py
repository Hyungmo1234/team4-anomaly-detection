"""Calibrate, compare and combine the full-period Western Digital timing models."""

import gc
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve

import train_western_digital_timing as training
from build_western_digital_experiment_data import INPUTS
from run_western_digital_experiments import daily_top_alerts, event_metrics, threshold_for_budget
import run_western_digital_experiments as binary


OUT = training.OUT
BUDGET = 20
BATCH = training.BATCH
MIDPOINTS = np.array([1, 2.5, 5.5], dtype=np.float32)
METHODS = ("or", "and", "hard", "soft", "weighted_soft")


def risk(probabilities):
    return probabilities[:, 1:].sum(axis=1)


def conditional(probabilities):
    scores = np.maximum(probabilities[:, 1:], 1e-7)
    return scores / scores.sum(axis=1, keepdims=True)


class Calibrator:
    def fit(self, probabilities, labels):
        scores = risk(probabilities)
        self.event = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(scores, labels > 0)
        positive = labels > 0
        self.when = LogisticRegression(max_iter=100).fit(np.log(conditional(probabilities[positive])), labels[positive])
        return self

    def transform(self, probabilities):
        p = self.event.predict(risk(probabilities))
        q = self.when.predict_proba(np.log(conditional(probabilities)))
        return np.column_stack((1 - p, q * p[:, None])).astype("float32")


def source_for(name, window):
    return np.load(OUT / "base" / name / f"{window}.npy", mmap_mode="r")


def write_calibrated(name, window, calibrator):
    source = source_for(name, window)
    directory = OUT / "calibrated"
    directory.mkdir(exist_ok=True)
    path = directory / f"{name}_{window}.npy"
    values = np.lib.format.open_memmap(path.with_suffix(".partial.npy"), mode="w+", dtype="float32", shape=source.shape)
    for start in range(0, len(values), BATCH):
        values[start:start + BATCH] = calibrator.transform(source[start:start + BATCH])
    values.flush()
    del values
    path.with_suffix(".partial.npy").replace(path)
    return np.load(path, mmap_mode="r")


def alert_mask(scores, rows, threshold):
    return (scores >= threshold) & (scores >= 0)


def cutoff(scores, rows):
    return max(0.0, threshold_for_budget(scores, rows[:, 3], BUDGET))


def alert_ids(alerts, rows):
    return np.unique(rows[alerts & (rows[:, 3] == 1), 0])


def budget_pick(scores, rows):
    return daily_top_alerts(scores, rows, BUDGET) & (scores >= 0)


def false_alert_curve(name, window, scores, rows):
    negative = scores[rows[:, 3] == 0]
    budgets = (5, 10, 20, 50)
    positions = [max(0, len(negative) - int(budget * len(negative) / 100_000) - 1) for budget in budgets]
    cutoffs = np.partition(negative, positions)[positions]
    return [{"candidate": name, "window": window, "false_alert_cap_per_100k": budget,
             **event_metrics(alert_mask(scores, rows, float(np.nextafter(cut, np.float32(np.inf)))), rows)}
            for budget, cut in zip(budgets, cutoffs)]


def metrics(name, scores, probabilities, rows, threshold, ap):
    outcome = np.asarray(rows[:, 3]) > 0
    alerts = alert_mask(scores, rows, threshold)
    daily = budget_pick(scores, rows)
    hit = alerts & outcome
    n_alerts = int(alerts.sum())
    lead = rows[outcome, 4]
    timing = conditional(probabilities[outcome])
    when = timing.argmax(axis=1) + 1
    true_window = training.timing_classes(lead)
    result = {
        "candidate": name, "threshold": threshold, "rows": len(rows), "positive_rows": int(outcome.sum()),
        "row_TP": int(hit.sum()), "row_FP": int((alerts & ~outcome).sum()),
        "row_FN": int((~alerts & outcome).sum()), "row_TN": int((~alerts & ~outcome).sum()),
        "row_precision": hit.sum() / n_alerts if n_alerts else 0.0,
        "row_recall": hit.sum() / outcome.sum(), "ap": ap,
        "timing_macro_f1": f1_score(true_window, when, labels=[1, 2, 3], average="macro", zero_division=0),
        "timing_mae_days": np.abs((timing @ MIDPOINTS) - lead).mean(),
    }
    result.update(event_metrics(alerts, rows))
    result.update({f"budget_{key}": value for key, value in event_metrics(daily, rows).items()})
    return result


def subgroup_metrics(name, scores, rows, models):
    daily = budget_pick(scores, rows)
    labels = rows[:, 5]
    results = []
    for code, model in models.items():
        select = labels == code
        if select.any():
            results.append({"candidate": name, "hdd_model": model, "rows": int(select.sum()),
                            **event_metrics(daily[select], rows[select])})
    return results


def choose_representatives(baselines):
    return [max((f"{family}_{features}" for features in training.FEATURE_SETS), key=lambda name: rank(baselines[name]))
            for family in training.FAMILIES]


def rank(record):
    return record["events_caught"], -record["false_alert_rows"], record["ap"]


def jaccard(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else np.nan


def complementarity(alerts, rows, label):
    positive = rows[:, 3] == 1
    all_events = np.unique(rows[positive, 0])
    hits = {name: alert_ids(mask, rows) for name, mask in alerts.items()}
    paired = []
    for left, right in itertools.combinations(alerts, 2):
        a, b = alerts[left], alerts[right]
        both = np.intersect1d(hits[left], hits[right])
        union = np.union1d(hits[left], hits[right])
        paired.append({"window": label, "left": left, "right": right,
                       "tp_jaccard": jaccard(a & positive, b & positive),
                       "fp_jaccard": jaccard(a & ~positive, b & ~positive),
                       "fn_jaccard": jaccard(~a & positive, ~b & positive),
                       "events_both": len(both), "events_either": len(union),
                       "events_left_only": len(hits[left]) - len(both),
                       "events_right_only": len(hits[right]) - len(both),
                       "event_jaccard": len(both) / len(union) if len(union) else np.nan})
    union = np.unique(np.concatenate(list(hits.values())))
    unique = []
    for name, seen in hits.items():
        other = np.unique(np.concatenate([value for key, value in hits.items() if key != name]))
        unique.extend({"window": label, "candidate": name, "drive_key": event, "kind": "only_detected"}
                      for event in np.setdiff1d(seen, other))
    unique.extend({"window": label, "candidate": "all", "drive_key": event, "kind": "missed_by_all"}
                  for event in np.setdiff1d(all_events, union))
    return paired, unique, hits


def shortlist(paired, hits):
    ordered = sorted(paired, key=lambda row: (row["events_either"], min(row["events_left_only"], row["events_right_only"])),
                     reverse=True)
    groups = [(row["left"], row["right"]) for row in ordered[:3]]
    core = groups[0]
    existing = np.union1d(hits[core[0]], hits[core[1]])
    extra = max((name for name in hits if name not in core), key=lambda name: len(np.setdiff1d(hits[name], existing)))
    return groups + [(*core, extra)]


def mixture(probs, weights):
    out = np.zeros(probs[0].shape, dtype="float32")
    for matrix, weight in zip(probs, weights):
        for start in range(0, len(out), BATCH):
            out[start:start + BATCH] += matrix[start:start + BATCH] * weight
    return out


def combine(method, members, probabilities, base_thresholds, weights=None):
    probs = [probabilities[key] for key in members]
    if method in {"soft", "weighted_soft"}:
        if weights is None:
            weights = [1 / len(members)] * len(members)
        pred = mixture(probs, weights)
        return risk(pred), pred
    if method in {"or", "and"}:
        pred = np.array(probs[0], copy=True)
        scores = risk(pred)
        for matrix in probs[1:]:
            other = risk(matrix)
            take = other > scores if method == "or" else other < scores
            pred[take] = matrix[take]
            scores[take] = other[take]
        return scores, pred
    votes = np.zeros(len(probs[0]), dtype="uint8")
    for key, matrix in zip(members, probs):
        votes += risk(matrix) >= base_thresholds[key]
    pred = mixture(probs, [1 / len(probs)] * len(probs))
    scores = votes + 0.99 * risk(pred)
    scores[votes <= len(members) // 2] = -1
    return scores, pred


def weight_options(count):
    return [tuple(value / 4 for value in values) for values in itertools.product(range(1, 4), repeat=count)
            if sum(values) == 4]


def trial(method, members, probabilities, base_thresholds, rows, weights=None):
    scores, pred = combine(method, members, probabilities, base_thresholds, weights)
    threshold = cutoff(scores, rows)
    result = event_metrics(alert_mask(scores, rows, threshold), rows)
    return {"method": method, "members": list(members), "weights": weights, "threshold": threshold, **result}


def stack_input(probabilities, anomaly=None):
    columns = 4 * len(probabilities) + int(anomaly is not None)
    matrix = np.empty((len(probabilities[0]), columns), dtype="float32")
    for i, values in enumerate(probabilities):
        for start in range(0, len(matrix), BATCH):
            matrix[start:start + BATCH, i * 4:(i + 1) * 4] = np.log(
                np.clip(values[start:start + BATCH], 1e-7, 1)
            )
    if anomaly is not None:
        matrix[:, -1] = anomaly
    return matrix


class Stacker:
    def fit(self, probabilities, labels, anomaly=None):
        x = stack_input(probabilities, anomaly)
        self.event = LogisticRegression(C=0.25, max_iter=60).fit(x, labels > 0)
        keep = labels > 0
        self.when = LogisticRegression(C=0.25, max_iter=500).fit(x[keep], labels[keep])
        return self

    def predict(self, probabilities, anomaly=None):
        output = np.empty((len(probabilities[0]), 4), dtype="float32")
        for start in range(0, len(output), BATCH):
            stop = start + BATCH
            x = stack_input([matrix[start:stop] for matrix in probabilities],
                            None if anomaly is None else anomaly[start:stop])
            p = self.event.predict_proba(x)[:, 1]
            q = self.when.predict_proba(x)
            output[start:stop] = np.column_stack((1 - p, q * p[:, None]))
        return output


def oof_matrix(name, windows):
    return np.concatenate([source_for(name, window.name) for window in windows])


def isolation_scores(data):
    folder = OUT / "isolation"
    folder.mkdir(exist_ok=True)
    keys = [window.name for window in data.windows] + ["validation", "test"]
    for window in [*data.windows, data.validation]:
        outputs = [window, data.test] if window.name == "validation" else [window]
        if all((folder / f"{item.name}.npy").exists() for item in outputs):
            continue
        print(f"Fit Isolation Forest through time cutoff for {window.name}", flush=True)
        design = training.Design(data, training.FEATURE_SETS["history"], window.train_end)
        labels = data.rows[:window.train_end, 3]
        count = np.count_nonzero(labels == 0)
        scratch = folder / "healthy_matrix.npy"
        normal = np.lib.format.open_memmap(scratch, mode="w+", dtype="float32", shape=(count, design.width))
        position = 0
        for start in range(0, window.train_end, BATCH):
            end = min(start + BATCH, window.train_end)
            values = design.values(start, end)[labels[start:end] == 0]
            normal[position:position + len(values)] = values
            position += len(values)
        model = training.IsolationForest(n_estimators=36, max_samples=4096, random_state=42, n_jobs=1).fit(normal)
        del normal
        scratch.unlink(missing_ok=True)
        for target in outputs:
            scores = np.empty(target.end - target.start, dtype="float32")
            with training.joblib.parallel_backend("threading", n_jobs=training.THREADS):
                for start in range(target.start, target.end, BATCH):
                    end = min(start + BATCH, target.end)
                    scores[start - target.start:end - target.start] = -model.score_samples(design.values(start, end))
            np.save(folder / f"{target.name}.npy", scores)
        if window.name == "validation":
            training.joblib.dump(model, folder / "model.joblib")
        del model
        gc.collect()
    return {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in keys}


def pr_points(name, scores, labels):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    take = np.unique(np.linspace(0, len(precision) - 1, min(1500, len(precision))).astype(int))
    ap = float(-np.sum(np.diff(recall) * precision[:-1]))
    return pd.DataFrame({"candidate": name, "precision": precision[take], "recall": recall[take],
                         "threshold": np.r_[thresholds, np.nan][take]}), ap


def timing_confusion(name, pred, rows):
    positive = rows[:, 3] == 1
    truth = training.timing_classes(rows[positive, 4])
    estimate = conditional(pred[positive]).argmax(1) + 1
    return [{"candidate": name, "actual_window": a, "predicted_window": b,
             "rows": int(np.count_nonzero((truth == a) & (estimate == b)))}
            for a, b in itertools.product(range(1, 4), repeat=2)]


def save_selected_alerts(scores, probabilities, rows, threshold, model_labels):
    selected = alert_mask(scores, rows, threshold)
    codes = rows[selected]
    pred = probabilities[selected]
    table = pd.DataFrame({
        "date": pd.to_datetime(codes[:, 1], unit="D").strftime("%Y-%m-%d"),
        "drive_key": codes[:, 0], "hdd_model": pd.Series(codes[:, 5]).map(model_labels),
        "alert_score": scores[selected], "p_within_7d": risk(pred),
        "p_day_1": pred[:, 1], "p_day_2_3": pred[:, 2], "p_day_4_7": pred[:, 3],
        "conditional_expected_days": conditional(pred) @ MIDPOINTS,
        "observed_failure_within_7d": codes[:, 3],
        "recorded_lead_days": np.where(codes[:, 3] == 1, codes[:, 4], np.nan),
    })
    table.to_csv(OUT / "selected_test_alerts.csv", index=False, encoding="utf-8-sig")


def binary_reference(data, val, test):
    design = binary.Design(data.matrix, data.rows, data.names, training.RAW + training.HISTORY, data.validation.train_end)
    model = training.xgb.Booster()
    model.load_model(training.DATA / "C_history.ubj")
    stored = pd.read_csv(training.DATA / "experiment_metrics.csv").set_index("experiment")
    threshold = float(stored.loc["C_history", "validation_threshold"])
    for window, row_set in ((data.validation, val), (data.test, test)):
        scores = binary.predict(design, model, window.start, window.end)
        yield window.name, scores, row_set, threshold


def drive_registry(data):
    target = OUT / "drive_registry.csv"
    if target.exists():
        lookup = pd.read_csv(target, dtype={"serial_number": str})
    else:
        serials = set()
        for source in INPUTS:
            with pd.read_csv(source, usecols=["serial_number"], chunksize=600_000) as chunks:
                for chunk in chunks:
                    serials.update(chunk["serial_number"].dropna().unique())
        # The experiment builder assigns IDs from the sorted serial index.
        lookup = pd.DataFrame({"serial_number": sorted(serials)}).rename_axis("drive_key").reset_index()
        lookup.to_csv(target, index=False, encoding="utf-8-sig")
    if data.rows[:, 0].max() >= len(lookup):
        raise ValueError("Drive registry does not cover the experiment's encoded drive IDs")
    return lookup


def write_report(table, frozen):
    rows = table.loc[table["window"].eq("test")]
    lines = [
        "# Western Digital 고장 시점 분류 및 앙상블", "",
        "2025년 2분기부터 2026년 3분기까지의 적격 관측 43,902,287행을 사용했다. "
        "예측 구간은 1일 뒤, 2~3일 뒤, 4~7일 뒤, 7일 내 고장 기록 없음이다.", "",
        f"2025년 4분기 검증으로 사전에 선택한 실험은 `{frozen['selected']}`이다. "
        f"개별 기준은 `{frozen['best_single']}`, 결합 후보는 `{frozen['best_ensemble']}`이다.", "",
        "경보 기준은 검증 구간에서 음성 10만 행당 오경보 20건을 상한으로 선택했다. "
        "고정 기준과, 날짜별 경보량을 같은 예산에 맞춘 결과를 함께 기록했다. "
        "2026년은 이미 EDA와 이진 모델 실험에서 확인한 기간이므로, 이번 시간순 평가는 외부 신규 데이터 검증과 구분한다.", "",
        "| 후보 | 고정 기준 포착 | 동일 경보량 포착 | 실제 오경보 / 음성 10만 행 | AP | 시점 MAE(일) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows.itertuples():
        mae = "—" if pd.isna(row.timing_mae_days) else f"{row.timing_mae_days:.2f}"
        lines.append(f"| `{row.candidate}` | {row.events_caught}/{row.events} | {row.budget_events_caught}/{row.events} | "
                     f"{row.false_alerts_per_100k:.2f} | {row.ap:.5f} | {mae} |")
    lines.extend([
        "", "시점 MAE는 실제 7일 내 고장 기록이 있는 행에서, 각 양성 구간 확률을 조건부로 정규화해 "
        "구간 대표값 1일, 2.5일, 5.5일로 계산했다. 기록된 고장일을 기준으로 한 오차다.", "",
        "- [전체 평가 지표](metrics.csv) 및 [HDD 모델별 평가](metrics_by_hdd_model.csv)",
        "- [모델 간 TP·FP·FN과 고장 포착 중복](complementarity.csv) 및 [고유 탐지·공통 누락](unique_or_missed_events.csv)",
        "- [고장 시점 혼동행렬](timing_confusion.csv), [검증 PR 곡선](pr_validation.png), [평가 PR 곡선](pr_test.png)",
        "- [같은 오경보 상한에서의 이벤트 포착](event_recall_by_false_alert_budget.csv). 2026년 행은 사후 진단용이며 경보 기준 선정에는 사용하지 않았다.",
        "- [선택 모델의 경보 및 시점 확률](selected_test_alerts.csv), [2026년 평가 전 동결한 구성](selection_before_test.json)",
    ])
    (OUT / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plots(metrics_table, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = pd.concat(points, ignore_index=True)
    curve.to_csv(OUT / "pr_curves.csv", index=False)
    for period in ("validation", "test"):
        group = metrics_table.loc[metrics_table["window"].eq(period)]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharex=True, sharey=True)
        period_curve = curve.loc[curve["window"].eq(period)]
        panels = (("Current values", "_current$"), ("Current values + history", "_history$"),
                  ("Ensemble and binary reference", "^ensemble_|^binary_reference"))
        for ax, (title, pattern) in zip(axes, panels):
            names = group.loc[group["candidate"].str.contains(pattern, regex=True), "candidate"]
            for name in names:
                path = period_curve.loc[period_curve["candidate"].eq(name)]
                ax.plot(path["recall"], path["precision"], label=name, linewidth=1.2)
            ax.set(title=title, xlabel="Recall (drive-days)", xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.22)
            ax.legend(fontsize=7, frameon=False)
        axes[0].set_ylabel("Precision (drive-days)")
        fig.suptitle(f"Western Digital / {period}")
        fig.tight_layout()
        fig.savefig(OUT / f"pr_{period}.png", dpi=135)
        plt.close(fig)


def main():
    data = training.Data()
    oof_labels = np.concatenate([data.target(window.start, window.end) for window in data.windows])
    val = data.rows[data.validation.start:data.validation.end]
    test = data.rows[data.test.start:data.test.end]
    names = [f"{family}_{features}" for family in training.FAMILIES for features in training.FEATURE_SETS]
    calibrators, validated, baselines, thresholds = {}, {}, {}, {}
    results, curves, confusions, by_model, event_curves = [], [], [], [], []
    model_labels = {code: name for name, code in data.info["models"].items()}

    def record(name, window, scores, pred, threshold):
        rows = val if window == "validation" else test
        points, ap = pr_points(name, scores, rows[:, 3])
        result = metrics(name, scores, pred, rows, threshold, ap)
        results.append({"window": window, **result})
        curves.append(points.assign(window=window))
        event_curves.extend(false_alert_curve(name, window, scores, rows))
        confusions.extend({"window": window, **item} for item in timing_confusion(name, pred, rows))
        by_model.extend({"window": window, **item} for item in subgroup_metrics(name, scores, rows, model_labels))
        return result

    for name in names:
        print(f"Calibrate and validate {name}", flush=True)
        calibrators[name] = Calibrator().fit(oof_matrix(name, data.windows), oof_labels)
        validated[name] = write_calibrated(name, "validation", calibrators[name])
        scores = risk(validated[name])
        thresholds[name] = cutoff(scores, val)
        baselines[name] = record(name, "validation", scores, validated[name], thresholds[name])
    training.joblib.dump(calibrators, OUT / "calibrators.joblib")

    representatives = choose_representatives(baselines)
    val_alerts = {name: alert_mask(risk(validated[name]), val, thresholds[name]) for name in representatives}
    paired, unique, hits = complementarity(val_alerts, val, "validation")
    groups = shortlist(paired, hits)
    best = {}
    all_trials = []
    for members in groups:
        for method in METHODS:
            weights = weight_options(len(members)) if method == "weighted_soft" else [None]
            for weight in weights:
                row = trial(method, members, validated, thresholds, val, weight)
                all_trials.append(row)
                previous = best.get(method)
                if previous is None or (row["events_caught"], -row["false_alert_rows"]) > (previous["events_caught"], -previous["false_alert_rows"]):
                    best[method] = row
    pd.DataFrame(all_trials).to_csv(OUT / "validation_ensemble_trials.csv", index=False)

    for method, item in best.items():
        scores, pred = combine(method, item["members"], validated, thresholds, item["weights"])
        record(f"ensemble_{method}", "validation", scores, pred, item["threshold"])

    strongest = max(best.values(), key=lambda row: (row["events_caught"], -row["false_alert_rows"], -len(row["members"])))
    members = strongest["members"]
    iso = isolation_scores(data)
    oof_anomaly = np.concatenate([iso[window.name] for window in data.windows]).astype("float32")
    stackers = {}
    val_raw = [source_for(name, "validation") for name in members]
    for name, hybrid in (("ensemble_stack", False), ("ensemble_stack_isolation", True)):
        print(f"Fit {name} on chronological OOF predictions", flush=True)
        model = Stacker().fit([oof_matrix(member, data.windows) for member in members], oof_labels,
                              oof_anomaly if hybrid else None)
        pred = model.predict(val_raw, iso["validation"] if hybrid else None)
        scores = risk(pred)
        threshold = cutoff(scores, val)
        record(name, "validation", scores, pred, threshold)
        stackers[name] = (model, threshold, hybrid)
    training.joblib.dump(stackers, OUT / "stackers.joblib")

    best_single = max(representatives, key=lambda name: rank(baselines[name]))
    val_results = {row["candidate"]: row for row in results}
    top_ensemble = max((name for name in val_results if name.startswith("ensemble_")), key=lambda name: rank(val_results[name]))
    winner = (top_ensemble if val_results[top_ensemble]["events_caught"] > baselines[best_single]["events_caught"]
              else best_single)
    frozen = {"best_single": best_single, "best_ensemble": top_ensemble, "selected": winner,
              "thresholds": thresholds, "representatives": representatives, "ensembles": best,
              "stack_members": members, "stack_thresholds": {name: value[1] for name, value in stackers.items()}}
    training.put_json(OUT / "selection_before_test.json", frozen)
    print(f"Frozen before evaluating 2026: {winner}", flush=True)

    for window, scores, rows, threshold in binary_reference(data, val, test):
        labels = rows[:, 3] == 1
        points, ap = pr_points("binary_reference_C", scores, labels)
        results.append({"window": window, "candidate": "binary_reference_C", "threshold": threshold,
                        "rows": len(rows), "positive_rows": int(labels.sum()), "ap": ap,
                        **event_metrics(scores >= threshold, rows),
                        **{f"budget_{k}": v for k, v in event_metrics(daily_top_alerts(scores, rows, BUDGET), rows).items()}})
        curves.append(points.assign(window=window))
        event_curves.extend(false_alert_curve("binary_reference_C", window, scores, rows))

    tested, test_alerts = {}, {}
    winner_scores = None
    for name in names:
        tested[name] = write_calibrated(name, "test", calibrators[name])
        scores = risk(tested[name])
        record(name, "test", scores, tested[name], thresholds[name])
        if name == winner:
            winner_scores = scores
            save_selected_alerts(scores, tested[name], test, thresholds[name], model_labels)
        if name in representatives:
            test_alerts[name] = alert_mask(scores, test, thresholds[name])
        print(f"Evaluated 2026: {name}", flush=True)
    for method, item in best.items():
        scores, pred = combine(method, item["members"], tested, thresholds, item["weights"])
        record(f"ensemble_{method}", "test", scores, pred, item["threshold"])
        if f"ensemble_{method}" == winner:
            winner_scores = scores
            save_selected_alerts(scores, pred, test, item["threshold"], model_labels)
    for name, (model, threshold, hybrid) in stackers.items():
        pred = model.predict([source_for(member, "test") for member in members], iso["test"] if hybrid else None)
        record(name, "test", risk(pred), pred, threshold)
        if name == winner:
            winner_scores = risk(pred)
            save_selected_alerts(winner_scores, pred, test, threshold, model_labels)

    test_pairs, test_unique, _ = complementarity(test_alerts, test, "test")
    table = pd.DataFrame(results)
    table.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_model).to_csv(OUT / "metrics_by_hdd_model.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired + test_pairs).to_csv(OUT / "complementarity.csv", index=False, encoding="utf-8-sig")
    registry = drive_registry(data)
    events = pd.DataFrame(unique + test_unique)
    if not events.empty:
        events = events.merge(registry, on="drive_key", how="left", validate="many_to_one")
    events.to_csv(OUT / "unique_or_missed_events.csv", index=False, encoding="utf-8-sig")
    alerts_file = OUT / "selected_test_alerts.csv"
    alert_table = pd.read_csv(alerts_file, encoding="utf-8-sig").merge(registry, on="drive_key", how="left", validate="many_to_one")
    alert_table.to_csv(alerts_file, index=False, encoding="utf-8-sig")
    if winner_scores is None:
        raise ValueError(f"No test prediction for selected candidate {winner}")
    chosen_hits = alert_ids(budget_pick(winner_scores, test), test)
    baseline_hits = alert_ids(budget_pick(risk(tested[best_single]), test), test)
    event_changes = pd.DataFrame(
        [{"drive_key": event, "comparison": "selected_only"} for event in np.setdiff1d(chosen_hits, baseline_hits)]
        + [{"drive_key": event, "comparison": "baseline_only"} for event in np.setdiff1d(baseline_hits, chosen_hits)],
        columns=["drive_key", "comparison"],
    ).merge(registry, on="drive_key", how="left", validate="many_to_one")
    event_changes.to_csv(OUT / "selected_vs_best_single_events.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusions).to_csv(OUT / "timing_confusion.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(event_curves).to_csv(OUT / "event_recall_by_false_alert_budget.csv", index=False, encoding="utf-8-sig")
    plots(table, curves)
    write_report(table, frozen)
    print(table[["window", "candidate", "events", "events_caught", "budget_events_caught", "ap"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    from evaluate_western_digital_ensemble import main as run

    run()
