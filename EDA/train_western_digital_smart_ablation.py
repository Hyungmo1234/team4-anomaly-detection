"""Compare the SMART feature sets and training class ratios on shared HDD splits."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


CASES = {
    "A": (7, False, None),
    "B": (7, True, None),
    "C": (3, False, None),
    "D": (3, True, None),
    "E": (7, False, 10),
    "F": (7, True, 10),
    "G": (3, False, 10),
    "H": (3, True, 10),
}
EXCLUDED_SMART = ("HDD Power_On_Hours", "HDD Total_LBAs_Written", "HDD Total_LBAs_Read")


def sample_training_negatives(cache, names, target_column, training_counts, ratio, seed):
    negative_count, positive_count = map(int, training_counts)
    requested = positive_count * ratio
    if requested > negative_count:
        raise ValueError(f"학습 음성이 부족합니다. 1:{ratio}에 {requested:,}행이 필요하고 {negative_count:,}행이 있습니다.")
    rng = np.random.default_rng(np.random.SeedSequence([seed, target_column]))
    sampled = np.sort(rng.choice(negative_count, size=requested, replace=False))

    # Store per-day negative ordinals so shuffled SGD epochs use the same sampled rows.
    offsets = {}
    start = 0
    for name in names:
        with np.load(cache / name) as batch:
            negatives = (batch["split"] == 0) & (batch["target"][:, target_column] == 0)
            end = start + int(negatives.sum())
        left, right = np.searchsorted(sampled, (start, end))
        offsets[name] = sampled[left:right] - start
        start = end
    if start != negative_count:
        raise RuntimeError("학습 음성 행 수와 준비된 배치의 행 수가 일치하지 않습니다.")
    return offsets, requested


def ablation_batches(base_batches, names, columns, negative_offsets):
    def batches(split, order=None):
        if split != 0 or negative_offsets is None:
            for X, labels in base_batches(split, order):
                yield X if columns is None else X[:, columns], labels
            return

        for name in names if order is None else order:
            for X, labels in base_batches(0, (name,)):
                selected = labels == 1
                selected[np.flatnonzero(labels == 0)[negative_offsets[name]]] = True
                if selected.any():
                    X = X[selected]
                    yield X if columns is None else X[:, columns], labels[selected]

    return batches


def run_smart_ablation(baseline, inputs, root, cases, models, collect_dates, read_days, timeline, *, seed=42):
    if not cases or set(cases) - CASES.keys() or not models or set(models) - set(baseline["MODELS"]):
        raise ValueError("A~H 케이스와 지원 모델을 선택하세요.")
    engines = baseline["load_engines"](models)
    cache, meta = baseline["prepare"](inputs, root, collect_dates, read_days, timeline, seed)
    results_dir = cache / "smart_ablation"
    results_dir.mkdir(exist_ok=True)
    metrics_path = results_dir / "metrics.csv"
    records = pd.read_csv(metrics_path).to_dict("records") if metrics_path.is_file() else []
    names = meta["batches"]
    numeric = baseline["NUMERIC_COLUMNS"]
    removed = [numeric.index(column) for column in EXCLUDED_SMART]
    sample_plans = {}

    def save_metric(case, model, prediction, counts, members=""):
        horizon, drop_linear, ratio = CASES[case]
        record = {
            "Case": case, "Target": f"target_{horizon}d", "Excluded linear SMART": drop_linear,
            "Training": "All" if ratio is None else f"1:{ratio}", "Model": model,
            "Train positive rows": int(counts[0, 1]), "Train negative rows": int(counts[0, 0]),
            "Ensemble members": members, **baseline["metrics_at_validation_threshold"](prediction),
        }
        records[:] = [row for row in records if (row["Case"], row["Model"]) != (case, model)] + [record]
        temporary = metrics_path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(metrics_path)
        print(f"{case} {model}  Precision={record['Precision']:.6f}  Recall={record['Recall']:.6f}"
              f"  F1={record['F1']:.6f}", flush=True)

    print(f"결과 경로 {metrics_path}", flush=True)
    for case in cases:
        horizon, drop_linear, ratio = CASES[case]
        base_case = "A" if horizon == 7 else "C"
        base_batches, width, max_nonzero, counts = baseline["case_data"](cache, meta, base_case)
        columns = None
        if drop_linear:
            columns = np.delete(np.arange(width), removed)
            width = len(columns)
            max_nonzero -= len(removed)

        negative_offsets = None
        if ratio is not None:
            key = (horizon, ratio)
            if key not in sample_plans:
                target_column = 0 if horizon == 7 else 1
                sample_plans[key] = sample_training_negatives(cache, names, target_column, counts[0], ratio, seed)
            negative_offsets, sampled_count = sample_plans[key]
            counts[0, 0] = sampled_count
        batches = ablation_batches(base_batches, names, columns, negative_offsets)
        print(f"{case}  {horizon}일  피처 {width:,}열  학습 양성 {counts[0, 1]:,}행 / 음성 {counts[0, 0]:,}행",
              flush=True)

        prediction_paths = {name: results_dir / f"{case}_{name}.npz" for name in baseline["PARAMETERS"]}
        if case in ("A", "C"):
            for name, new_path in prediction_paths.items():
                previous = cache / "results" / new_path.name
                if not new_path.is_file() and previous.is_file():
                    prediction_paths[name] = previous

        for name in models:
            if name == "ensemble":
                continue
            path = prediction_paths[name]
            if path.is_file():
                print(f"{case} {name} 저장된 예측 재사용", flush=True)
                prediction = baseline["load_predictions"](path)
            else:
                print(f"{case} {name} 학습 시작", flush=True)
                with TemporaryDirectory(prefix=f"{case}_{name}_", dir=results_dir) as folder:
                    prediction = baseline["train_predict"](name, batches, width, max_nonzero, counts, names,
                                                           engines, seed, Path(folder))
                baseline["save_predictions"](path, prediction)
            save_metric(case, name, prediction, counts)
            del prediction
        if "ensemble" in models:
            available = {name: path for name, path in prediction_paths.items() if path.is_file()}
            prediction, members = baseline["ensemble_predictions"](available)
            save_metric(case, "ensemble", prediction, counts, " + ".join(members))
            del prediction

    return pd.DataFrame(records).sort_values(["Case", "F1"], ascending=[True, False]), metrics_path
