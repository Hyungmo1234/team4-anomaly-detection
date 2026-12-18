"""Fit the selected timing ensemble using a grouped train_test_split across all quarters."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split

import train_western_digital_timing as timing
from build_western_digital_experiment_data import OUTPUT
from run_western_digital_experiments import daily_top_alerts, event_metrics


OUT = OUTPUT.parent / "western_digital_pooled"
PREVIOUS = timing.OUT
MEMBERS = {"xgb_history": 0.25, "lgbm_current": 0.25, "rf_history": 0.50}
SCORE_BATCH = 250_000


def prepare_split(rows):
    drives = np.unique(rows[:, 0])
    failed = np.unique(rows[rows[:, 3] == 1, 0])
    train, validation = train_test_split(drives, test_size=0.10, random_state=42, stratify=np.isin(drives, failed))
    if np.intersect1d(train, validation).size:
        raise ValueError("Train and validation contain the same HDD")
    is_validation = np.zeros(int(drives.max()) + 1, dtype=bool)
    is_validation[validation] = True
    mask = is_validation[rows[:, 0]]
    order = np.concatenate([np.flatnonzero(~mask), np.flatnonzero(mask)]).astype("int32")
    end = int(np.count_nonzero(~mask))
    details = {
        "method": "sklearn.model_selection.train_test_split on drive IDs, stratified by any positive label",
        "random_state": 42, "validation_drive_fraction": 0.10, "train_rows": end, "validation_rows": len(rows) - end,
        "train_drives": len(train), "validation_drives": len(validation), "overlapping_drives": 0,
        "train_events": int(np.isin(train, failed).sum()), "validation_events": int(np.isin(validation, failed).sum()),
    }
    pd.DataFrame({"drive_key": drives, "partition": np.where(is_validation[drives], "validation", "train")}).to_csv(
        OUT / "drive_split.csv", index=False)
    timing.put_json(OUT / "split_summary.json", details)
    print(details, flush=True)
    return order, end


class IndexedMatrix:
    def __init__(self, values, order):
        self.values, self.order = values, order

    def __getitem__(self, item):
        return self.values[self.order[item]]


class PooledData:
    def __init__(self):
        self.info = json.loads((OUT / "dataset_info.json").read_text(encoding="utf-8"))
        self.names = self.info["features"]
        source = np.load(OUT / "rows.npy", mmap_mode="r")[:self.info["used_rows"]]
        order, self.train_end = prepare_split(source)
        self.matrix = IndexedMatrix(np.load(OUT / "features.npy", mmap_mode="r"), order)
        self.rows = np.lib.format.open_memmap(OUT / "split_rows.npy", mode="w+", dtype="int32", shape=source.shape)
        for start in range(0, len(source), SCORE_BATCH):
            stop = min(start + SCORE_BATCH, len(source))
            self.rows[start:stop] = source[order[start:stop]]
        self.rows.flush()

    def target(self, start, end):
        return timing.timing_classes(self.rows[start:end, 4])


def report_metrics(name, raw_probabilities, validation):
    risk = raw_probabilities[:, 1:].sum(axis=1)
    alerts = daily_top_alerts(risk, validation, budget=20)
    positive = validation[:, 3] == 1
    tp = int(np.count_nonzero(alerts & positive))
    seen = raw_probabilities[positive][:, 1:]
    totals = seen.sum(axis=1, keepdims=True)
    timing_probs = np.divide(seen, totals, out=np.full(seen.shape, 1 / 3, dtype="float32"), where=totals > 0)
    expected = timing_probs @ np.array([1, 2.5, 5.5])
    return {"candidate": name, "ap": average_precision_score(positive, risk),
            "accuracy": float(np.mean(positive == alerts)), "precision": tp / alerts.sum(),
            "row_recall": tp / positive.sum(), "f1": 2 * tp / (alerts.sum() + positive.sum()),
            "timing_mae_days": float(np.mean(np.abs(expected - validation[positive, 4]))),
            "timing_macro_f1": f1_score(timing.timing_classes(validation[positive, 4]), timing_probs.argmax(1) + 1,
                                        labels=[1, 2, 3], average="macro", zero_division=0),
            **event_metrics(alerts, validation)}


def main():
    timing.OUT = OUT
    data = PooledData()
    val = timing.Window("validation", data.train_end, data.train_end, len(data.rows))
    validation = data.rows[val.start:val.end]
    merged = np.zeros((len(validation), 4), dtype="float32")
    metrics = []
    for name, weight in MEMBERS.items():
        family, source = name.split("_")
        directory = OUT / name
        directory.mkdir(exist_ok=True)
        path = directory / "validation.npy"
        suffix = {"rf": "joblib", "xgb": "ubj", "lgbm": "txt"}[family]
        model_path = directory / f"model.{suffix}"
        depth = json.loads((PREVIOUS / "base" / name / "depth_selection.json").read_text(encoding="utf-8"))["chosen_depth"]
        if not (model_path.exists() and path.exists()):
            print(f"Fitting {name}: {data.train_end:,} rows, depth {depth}", flush=True)
            design = timing.Design(data, timing.FEATURE_SETS[source], data.train_end)
            model = timing.fit(family, depth, design, data.train_end, directory / "working_matrix.npy")
            timing.score(family, model, design, val, path)
            if family == "rf":
                timing.joblib.dump(model, model_path)
            elif family == "lgbm":
                model.booster_.save_model(model_path)
            else:
                model.save_model(model_path)
            timing.put_json(directory / "design.json", {"classes": timing.CLASS_NAMES, "features": timing.FEATURE_SETS[source],
                            "model_codes": design.models.tolist(), "depth": depth, "training_rows": data.train_end})
            del model
        probability = np.load(path, mmap_mode="r")
        for start in range(0, len(merged), SCORE_BATCH):
            merged[start:start + SCORE_BATCH] += weight * probability[start:start + SCORE_BATCH]
        metrics.append(report_metrics(name, probability, validation))
        pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
        print(metrics[-1], flush=True)

    np.save(OUT / "ensemble_validation_probabilities.npy", merged)
    metrics.append(report_metrics("weighted_soft", merged, validation))
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    timing.put_json(OUT / "model_settings.json", {"members": MEMBERS, "classes": timing.CLASS_NAMES,
                    "validation_policy": "predefined daily quota: 20 per 100000 observations",
                    "scores": "weighted averages of class-weighted base model outputs, not calibrated probabilities"})
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
