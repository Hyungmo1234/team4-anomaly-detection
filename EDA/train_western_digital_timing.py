"""Train five native-NaN models on the four Western Digital timing classes."""

import argparse
import gc
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "4")
OUT = Path(__file__).resolve().parent / "western_digital_ensemble"
sys.path.insert(0, str(OUT / ".deps"))

import catboost
import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score

from build_western_digital_experiment_data import HISTORY, RAW
from build_western_digital_experiment_data import OUTPUT as DATA
from run_western_digital_experiments import daily_top_alerts, event_metrics


BATCH = 200_000
FAMILIES = ("rf", "et", "xgb", "lgbm", "catboost")
FEATURE_SETS = {"current": RAW, "history": RAW + HISTORY}
CLASS_NAMES = ("no_failure_within_7d", "day_1", "day_2_3", "day_4_7")
DEPTHS = (3, 5)
ESTIMATORS = {"rf": 12, "et": 12, "xgb": 24, "lgbm": 24, "catboost": 24}
THREADS = 4


def put_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as handle:
        tmp = Path(handle.name)
        json.dump(value, handle, indent=2, ensure_ascii=False)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def timing_classes(lead):
    return np.select([lead == 1, (lead >= 2) & (lead <= 3), lead >= 4], [1, 2, 3], default=0).astype("uint8")


def day_number(date):
    return int(np.datetime64(date, "D").astype("int32"))


@dataclass(frozen=True)
class Window:
    name: str
    train_end: int
    start: int
    end: int


class Data:
    def __init__(self):
        self.info = json.loads((DATA / "dataset_info.json").read_text(encoding="utf-8"))
        self.rows = np.load(DATA / "rows.npy", mmap_mode="r")[: self.info["used_rows"]]
        self.matrix = np.load(DATA / "features.npy", mmap_mode="r")[:len(self.rows)]
        self.names = self.info["features"]
        day = np.array(self.rows[:, 1], copy=True)
        if np.any(day[1:] < day[:-1]):
            raise ValueError("Feature input is not in chronological order")
        self.windows = []
        for month in ("2025-07", "2025-08", "2025-09"):
            start = np.datetime64(month, "M").astype("datetime64[D]")
            end = (np.datetime64(month, "M") + 1).astype("datetime64[D]")
            cut, lo, hi = day.searchsorted([day_number(start - 7), day_number(start), day_number(end - 7)])
            self.windows.append(Window(month, int(cut), int(lo), int(hi)))
        train, valid = np.searchsorted(self.rows[:, 2], [1, 2])
        self.validation = Window("validation", int(train), int(train), int(valid))
        self.test = Window("test", int(train), int(valid), len(self.rows))

    def target(self, start, end):
        return timing_classes(self.rows[start:end, 4])


class Design:
    def __init__(self, data, columns, train_end):
        self.data = data
        self.columns = [data.names.index(name) for name in columns]
        self.models = np.unique(data.rows[:train_end, 5])
        self.width = len(self.columns) + len(self.models)

    def values(self, start, end):
        return np.column_stack((
            self.data.matrix[start:end][:, self.columns],
            self.data.rows[start:end, 5, None] == self.models,
        )).astype("float32", copy=False)


class Batches(xgb.DataIter):
    def __init__(self, design, end, prefix, labels, weight):
        super().__init__(cache_prefix=str(prefix), on_host=False)
        self.design, self.end, self.labels, self.weight = design, end, labels, weight
        self.position = 0

    def reset(self):
        self.position = 0

    def next(self, input_data):
        if self.position >= self.end:
            return False
        end = min(self.position + BATCH, self.end)
        labels = self.labels[self.position:end]
        input_data(data=self.design.values(self.position, end), label=labels,
                   weight=np.where(labels > 0, self.weight, 1).astype("float32"))
        self.position = end
        return True


def classifier(family, depth, positive_weight, count=None):
    count = ESTIMATORS[family] if count is None else count
    weights = {0: 1.0, **dict.fromkeys((1, 2, 3), positive_weight)}
    if family == "rf":
        return RandomForestClassifier(n_estimators=count, max_depth=depth, min_samples_leaf=15,
                                      class_weight=weights, random_state=42, n_jobs=3)
    if family == "et":
        return ExtraTreesClassifier(n_estimators=count, max_depth=depth, min_samples_leaf=15,
                                    class_weight=weights, random_state=42, n_jobs=3)
    if family == "xgb":
        return xgb.XGBClassifier(n_estimators=count, max_depth=depth, tree_method="hist", max_bin=32,
                                 objective="multi:softprob", num_class=4, n_jobs=THREADS, random_state=42)
    if family == "lgbm":
        return lightgbm.LGBMClassifier(n_estimators=count, max_depth=depth, num_leaves=2 ** depth,
                    class_weight=weights, objective="multiclass", max_bin=32, n_jobs=THREADS,
                    force_col_wise=True, histogram_pool_size=256, verbosity=-1, random_state=42)
    return catboost.CatBoostClassifier(iterations=count, depth=depth, loss_function="MultiClass",
                 class_weights=list(weights.values()), thread_count=THREADS, border_count=32,
                 allow_writing_files=False, bootstrap_type="No", verbose=False, random_seed=42)


def verify_environment():
    versions = {"sklearn": sklearn.__version__, "xgboost": xgb.__version__,
                "lightgbm": lightgbm.__version__, "catboost": catboost.__version__}
    sample = np.tile(np.array([[0, np.nan], [np.nan, 1], [2, 2], [3, 3]], dtype="float32"), (12, 1))
    labels = np.tile(np.arange(4), 12)
    for family in FAMILIES:
        m = classifier(family, 3, 1.0, count=2)
        m.fit(sample, labels)
        scores = m.predict_proba(sample)
        if scores.shape != (len(sample), 4) or not np.isfinite(scores).all() or not np.allclose(scores.sum(1), 1):
            raise ValueError(f"Native NaN multiclass check failed for {family}")
    iso = IsolationForest(n_estimators=2, random_state=42).fit(sample)
    if not np.isfinite(iso.score_samples(sample)).all():
        raise ValueError("Native NaN check failed for Isolation Forest")
    put_json(OUT / "environment.json", versions)
    print(f"Five native-NaN classifiers and Isolation Forest verified: {versions}", flush=True)


def fit(family, depth, design, end, matrix_path):
    labels = design.data.target(0, end)
    counts = np.bincount(labels, minlength=4)
    if np.min(counts) == 0:
        raise ValueError(f"A training fold is missing a bucket: {counts}")
    weight = float(np.sqrt(counts[0] / counts[1:].sum()))
    if family == "xgb":
        with TemporaryDirectory(dir=OUT) as cache:
            iterator = Batches(design, end, Path(cache) / "cache", labels, weight)
            train = xgb.ExtMemQuantileDMatrix(iterator, max_bin=32, nthread=THREADS)
            model = xgb.train({"objective": "multi:softprob", "num_class": 4, "max_depth": depth,
                               "eta": 0.15, "max_bin": 32, "nthread": THREADS,
                               "tree_method": "hist", "min_child_weight": 16, "seed": 42},
                              train, num_boost_round=ESTIMATORS[family], verbose_eval=False)
            del train, iterator
            gc.collect()
        return model

    values = np.lib.format.open_memmap(matrix_path, mode="w+", dtype="float32", shape=(end, design.width))
    for start in range(0, end, BATCH):
        stop = min(start + BATCH, end)
        values[start:stop] = design.values(start, stop)
    values.flush()
    model = classifier(family, depth, weight)
    try:
        if family == "catboost":
            with TemporaryDirectory(dir=OUT) as cache:
                pool = catboost.Pool(values, label=labels, thread_count=THREADS)
                pool.quantize(border_count=32, used_ram_limit="2gb")
                pool.save(str(Path(cache) / "train"))
                del pool
                model.fit(catboost.Pool("quantized://" + str(Path(cache) / "train"), thread_count=THREADS))
        else:
            model.fit(values, labels)
    finally:
        del values
        gc.collect()
        matrix_path.unlink(missing_ok=True)
    return model


def score(family, model, design, window, path):
    draft = path.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(draft, mode="w+", dtype="float32", shape=(window.end - window.start, 4))
    try:
        for start in range(window.start, window.end, BATCH):
            end = min(start + BATCH, window.end)
            values = design.values(start, end)
            if family == "xgb":
                probabilities = model.inplace_predict(values)
            elif family == "lgbm":
                probabilities = model.booster_.predict(values, num_threads=THREADS)
            else:
                probabilities = model.predict_proba(values)
            if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
                raise ValueError(f"Invalid probabilities: {family} {window.name}")
            output[start - window.start:end - window.start] = probabilities
        output.flush()
    finally:
        del output
    draft.replace(path)


def train_candidate(data, family, feature_set, budget):
    tag = f"{family}_{feature_set}"
    folder = OUT / "base" / tag
    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / "working_matrix.npy"
    first = data.windows[0]
    settings = folder / "depth_selection.json"
    if settings.exists():
        chosen = json.loads(settings.read_text(encoding="utf-8"))["chosen_depth"]
    else:
        choices = []
        for depth in DEPTHS:
            path = folder / f"{first.name}_depth{depth}.npy"
            if not path.exists():
                print(f"Fit {tag} depth={depth} fold={first.name} rows={first.train_end:,}", flush=True)
                design = Design(data, FEATURE_SETS[feature_set], first.train_end)
                model = fit(family, depth, design, first.train_end, scratch)
                score(family, model, design, first, path)
                del model
                gc.collect()
            rows = data.rows[first.start:first.end]
            risk = np.load(path, mmap_mode="r")[:, 1:].sum(axis=1)
            events = event_metrics(daily_top_alerts(risk, rows, budget), rows)["events_caught"]
            choices.append({"depth": depth, "events_caught": events, "ap": average_precision_score(rows[:, 3], risk)})
        chosen = max(choices, key=lambda row: (row["events_caught"], row["ap"], -row["depth"]))["depth"]
        put_json(settings, {"chosen_depth": chosen, "comparison": choices})
    source = folder / f"{first.name}_depth{chosen}.npy"
    first_oof = folder / f"{first.name}.npy"
    if not first_oof.exists():
        os.link(source, first_oof)

    for window in data.windows[1:]:
        target = folder / f"{window.name}.npy"
        if target.exists():
            continue
        print(f"Fit {tag} depth={chosen} fold={window.name} rows={window.train_end:,}", flush=True)
        design = Design(data, FEATURE_SETS[feature_set], window.train_end)
        model = fit(family, chosen, design, window.train_end, scratch)
        score(family, model, design, window, target)
        del model
        gc.collect()

    validation, test = folder / "validation.npy", folder / "test.npy"
    suffix = {"xgb": "ubj", "catboost": "cbm", "lgbm": "txt"}.get(family, "joblib")
    model_path = folder / f"model.{suffix}"
    if not (validation.exists() and test.exists() and model_path.exists()):
        print(f"Fit {tag} depth={chosen} final 2025 train rows={data.validation.train_end:,}", flush=True)
        design = Design(data, FEATURE_SETS[feature_set], data.validation.train_end)
        model = fit(family, chosen, design, data.validation.train_end, scratch)
        score(family, model, design, data.validation, validation)
        score(family, model, design, data.test, test)
        if family in {"xgb", "catboost"}:
            model.save_model(model_path)
        elif family == "lgbm":
            model.booster_.save_model(model_path)
        else:
            joblib.dump(model, model_path)
        put_json(folder / "design.json", {"columns": FEATURE_SETS[feature_set], "model_codes": design.models.tolist(),
                                          "classes": CLASS_NAMES, "training_rows": data.validation.train_end})
        del model
        gc.collect()
    print(f"Completed {tag}: 3 OOF windows, validation and 2026 test predictions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--feature-set", nargs="+", choices=FEATURE_SETS, default=tuple(FEATURE_SETS))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    verify_environment()
    if args.verify_only:
        return
    data = Data()
    put_json(OUT / "windows.json", {
        "oof": [window.__dict__ for window in data.windows],
        "validation": data.validation.__dict__, "test": data.test.__dict__, "classes": CLASS_NAMES,
        "eligible_rows": len(data.rows), "alert_budget_per_100k": 20,
    })
    for family in args.family:
        for feature_set in args.feature_set:
            train_candidate(data, family, feature_set, budget=20)


if __name__ == "__main__":
    main()
