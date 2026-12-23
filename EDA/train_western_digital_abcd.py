"""Full-row Western Digital classification with HDD-disjoint holdouts."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split


CASES = {"A": (7, False), "B": (7, True), "C": (3, False), "D": (3, True)}
MODELS = ("logistic", "random_forest", "xgboost", "lightgbm", "ensemble")
SCORE = "SMART Deviation Shifted Product"
RAW_COLUMNS = (
    "HDD Spin_Up_Time", "HDD Start_Stop_Count", "HDD Power_On_Hours",
    "HDD Temperature_Celsius", "HDD Total_LBAs_Written", "HDD Total_LBAs_Read",
)
LOCATION = ("datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num")
NUMERIC_COLUMNS = (SCORE, *RAW_COLUMNS)
PARAMETERS = {
    "logistic": dict(loss="log_loss", alpha=1e-5, average=True, learning_rate="invscaling", eta0=0.005, power_t=0.2),
    "random_forest": dict(n_estimators=16, max_depth=6, min_samples_leaf=128,
                          max_features=0.5, bootstrap=False, n_jobs=2),
    "xgboost": dict(objective="binary:logistic", tree_method="hist", max_depth=5, max_bin=64,
                    min_child_weight=20, eta=0.08, reg_lambda=2, eval_metric="aucpr",
                    subsample=1, colsample_bytree=1, nthread=4),
    "lightgbm": dict(objective="binary", num_leaves=15, max_depth=5, min_child_samples=200,
                     learning_rate=0.06, max_bin=63, n_estimators=300, metric="average_precision",
                     subsample=1, colsample_bytree=1, n_jobs=4, force_col_wise=True, verbosity=-1),
}


def load_engines(models):
    engines = {}
    for name in ("xgboost", "lightgbm"):
        if name in models:
            try:
                engines[name] = __import__(name)
            except ImportError as error:
                raise RuntimeError(f"현재 커널에서 {name}을 불러올 수 없습니다. 13절의 의존성 셀을 확인하세요.") from error
    if "xgboost" in engines and not hasattr(engines["xgboost"], "ExtMemQuantileDMatrix"):
        raise RuntimeError("디스크 배치 학습에는 ExtMemQuantileDMatrix를 제공하는 XGBoost가 필요합니다.")
    return engines


def split_drives(paths, drives, first_failure, last_seen, seed):
    """Use each drive's observed 3d/7d positive labels as the stratification key."""
    candidate_drives = drives[first_failure <= last_seen.max()]
    horizon_flags = np.zeros((len(drives), 2), dtype=bool)
    for path in paths:
        for batch in pd.read_csv(path, usecols=["serial_number", "date"], chunksize=600_000):
            possible = batch.loc[batch["serial_number"].isin(candidate_drives)]
            ids = drives.get_indexer(possible["serial_number"])
            day = possible["date"].to_numpy(dtype="datetime64[D]").astype("int32")
            lead = first_failure[ids] - day
            for i, horizon in enumerate((7, 3)):
                np.logical_or.at(horizon_flags[:, i], ids, (lead >= 1) & (lead <= horizon))
        print(f"HDD 층화 기준 확인 완료 {path.name}", flush=True)

    strata = horizon_flags.sum(axis=1)
    if np.unique(strata, return_counts=True)[1].min() < 10:
        strata = horizon_flags[:, 0]
    train_valid, test = train_test_split(np.arange(len(drives)), test_size=0.20, stratify=strata, random_state=seed)
    train, valid = train_test_split(train_valid, test_size=0.125, stratify=strata[train_valid], random_state=seed)
    partition = np.zeros(len(drives), dtype=np.uint8)
    partition[valid] = 1
    partition[test] = 2
    return train, partition


def make_targets(lead, remaining_observation):
    targets = []
    for horizon in (7, 3):
        positive = (lead >= 1) & (lead <= horizon)
        negative = (lead > horizon) & (remaining_observation >= horizon)
        targets.append(np.where(positive, 1, np.where(negative, 0, -1)))
    return np.column_stack(targets).astype("int8")


def category_codes(frame, books):
    categories = [frame["model"].astype("string").fillna("(missing)")]
    key = frame[LOCATION[0]].astype("string").fillna("(missing)")
    categories.append(key)
    for name in LOCATION[1:]:
        # Carry the ancestors with each level, so identical slot numbers in different pods are distinct.
        key = key.str.cat(frame[name].astype("string").fillna("(missing)"), sep=" / ")
        categories.append(key)
    matrix = np.empty((len(frame), len(books)), dtype="int32")
    for column, (values, book) in enumerate(zip(categories, books)):
        codes, keys = pd.factorize(values, sort=False)
        local_to_global = np.array([book.setdefault(str(key), len(book)) for key in keys], dtype="int32")
        matrix[:, column] = local_to_global[codes]
    return matrix


def fit_cache(paths, work, collect_dates, read_days, timeline, seed):
    drives, last_seen, first_failure, input_counts = collect_dates(paths)
    train, partition = split_drives(paths, drives, first_failure, last_seen, seed)
    score_columns = timeline["DEVIATION_SMART_COLUMNS"]
    reference = timeline["fit_deviation_models"](
        read_days(paths, score_columns, smart_dtype="float64"),
        score_columns, drives, train, last_seen, first_failure, work,
    )
    timeline["save_deviation_reference"](reference, work / "deviation_reference.json")

    read_columns = list(dict.fromkeys([*score_columns, *RAW_COLUMNS]))
    books = [{} for _ in range(1 + len(LOCATION))]
    known_codes = [set() for _ in books]
    counts = np.zeros((2, 3, 2), dtype="int64")
    n = np.zeros(len(NUMERIC_COLUMNS))
    total = np.zeros_like(n)
    squared = np.zeros_like(n)
    names = []
    day_reader = read_days(paths, read_columns, smart_dtype="float64",
                           extra_dtypes={name: "string" for name in LOCATION})
    for date, frame in day_reader:
        ids = drives.get_indexer(frame["serial_number"])
        if (ids < 0).any():
            raise ValueError(f"인덱스에 없는 HDD가 있습니다: {date}")
        day = int(np.datetime64(date, "D").astype("int32"))
        target = make_targets(first_failure[ids] - day, last_seen[ids] - day)
        eligible = (target >= 0).any(axis=1)
        if not eligible.any():
            continue
        rows = frame.loc[eligible]
        split = partition[ids[eligible]]
        target = target[eligible]
        raw = rows[list(RAW_COLUMNS)].to_numpy(dtype="float64")
        numeric = np.column_stack((timeline["transform_deviation_product"](rows, reference), raw))
        numeric[~np.isfinite(numeric)] = np.nan
        categories = category_codes(rows, books)
        train_rows = split == 0
        if train_rows.any():
            fit_values = numeric[train_rows]
            finite = np.isfinite(fit_values)
            n += finite.sum(axis=0)
            clean = np.where(finite, fit_values, 0.0)
            total += clean.sum(axis=0)
            squared += np.square(clean).sum(axis=0)
            for i, observed in enumerate(known_codes):
                observed.update(np.unique(categories[train_rows, i]).tolist())
        for i in range(2):
            known = target[:, i] >= 0
            counts[i] += np.bincount(2 * split[known] + target[known, i], minlength=6).reshape(3, 2)

        filename = f"{date}.npz"
        np.savez(work / filename, numeric=numeric.astype("float32"), categories=categories, split=split, target=target)
        names.append(filename)
        if date[5:] in {"01-01", "04-01", "07-01", "10-01"}:
            print(f"{date}까지 배치 {len(names):,}개 준비", flush=True)

    if (counts == 0).any():
        raise ValueError("3일·7일 학습, 검증, 테스트 모두에 확정된 양성과 음성이 필요합니다.")
    center = np.divide(total, n, out=np.zeros_like(n), where=n > 0)
    variance = np.divide(squared, n, out=np.zeros_like(n), where=n > 0) - center ** 2
    scale = np.sqrt(np.maximum(variance, 0))
    scale[scale == 0] = 1
    train_categories = [{key: value for key, value in book.items() if value in known}
                        for book, known in zip(books, known_codes)]
    return {
        "batches": names, "raw_rows": sum(input_counts), "counts": counts.tolist(), "center": center.tolist(),
        "scale": scale.tolist(), "category_sizes": [len(book) for book in books], "train_categories": train_categories,
        "partition_hdds": np.bincount(partition, minlength=3).tolist(), "seed": seed,
    }


def dataset_key(paths, seed):
    sources = [(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    helper = Path(__file__)
    digest = hashlib.sha256(json.dumps([sources, seed], ensure_ascii=False).encode())
    digest.update(helper.read_bytes())
    digest.update(helper.with_name("plot_western_digital_model_timelines.py").read_bytes())
    return digest.hexdigest()[:16]


def prepare(paths, root, collect_dates, read_days, timeline, seed):
    root.mkdir(parents=True, exist_ok=True)
    cache = root / dataset_key(paths, seed)
    manifest = cache / "prepared.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if all((cache / name).is_file() for name in meta["batches"]):
            print(f"기존 전체 행 배치 재사용: {cache}", flush=True)
            return cache, meta
        raise RuntimeError(f"저장된 배치 일부가 없습니다: {cache}")
    with TemporaryDirectory(prefix="prepare_", dir=root) as folder:
        work = Path(folder)
        meta = fit_cache(paths, work, collect_dates, read_days, timeline, seed)
        (work / "prepared.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        work.replace(cache)
    return cache, meta


def case_data(cache, meta, case):
    horizon, use_location = CASES[case]
    target_column = 0 if horizon == 7 else 1
    category_count = 1 + len(LOCATION) if use_location else 1
    lookups, width = [], len(NUMERIC_COLUMNS)
    for size, known in zip(meta["category_sizes"][:category_count], meta["train_categories"][:category_count]):
        lookup = np.full(size, -1, dtype="int32")
        codes = sorted(known.values())
        lookup[codes] = width + np.arange(len(codes))
        lookups.append(lookup)
        width += len(codes)
    center = np.asarray(meta["center"], dtype="float32")
    scale = np.asarray(meta["scale"], dtype="float32")
    numeric_indices = np.arange(len(NUMERIC_COLUMNS), dtype="int32")

    def batches(split, order=None):
        for name in meta["batches"] if order is None else order:
            with np.load(cache / name) as batch:
                target = batch["target"][:, target_column]
                selected = (batch["split"] == split) & (target >= 0)
                if not selected.any():
                    continue
                numeric = (batch["numeric"][selected] - center) / scale
                codes = batch["categories"][selected, :category_count]
                y = target[selected]
            numeric[~np.isfinite(numeric)] = 0  # training-mean imputation after scaling
            one_hot_indices = np.column_stack([lookup[codes[:, i]] for i, lookup in enumerate(lookups)])
            indices = np.column_stack((np.broadcast_to(numeric_indices, numeric.shape), one_hot_indices))
            known = indices >= 0
            values = np.column_stack((numeric, np.ones(one_hot_indices.shape, dtype="float32")))
            indptr = np.empty(len(y) + 1, dtype="int32")
            indptr[0] = 0
            np.cumsum(known.sum(axis=1), out=indptr[1:])
            X = csr_matrix((values[known], indices[known], indptr), shape=(len(y), width))
            yield X, y

    return batches, width, len(NUMERIC_COLUMNS) + category_count, np.asarray(meta["counts"][target_column])


def materialize(batches, rows, width, max_nonzero_per_row):
    # Preallocate once to avoid keeping a list of sparse batches and another concatenated copy.
    max_nnz = rows * max_nonzero_per_row
    data = np.empty(max_nnz, dtype="float32")
    indices = np.empty(max_nnz, dtype="int32")
    indptr = np.empty(rows + 1, dtype="int32")
    target = np.empty(rows, dtype="int8")
    indptr[0] = 0
    row = used = 0
    for X, y in batches:
        data[used:used + X.nnz] = X.data
        indices[used:used + X.nnz] = X.indices
        indptr[row + 1:row + len(y) + 1] = X.indptr[1:] + used
        target[row:row + len(y)] = y
        row += len(y)
        used += X.nnz
    if row != rows:
        raise RuntimeError(f"학습 배열 행 수가 일치하지 않습니다: {row} / {rows}")
    return csr_matrix((data[:used], indices[:used], indptr), shape=(rows, width)), target


def predict_batches(batches, predict):
    scores, labels = [], []
    for X, y in batches:
        scores.append(np.asarray(predict(X), dtype="float32"))
        labels.append(y)
    return (
        np.concatenate(scores) if scores else np.array([], dtype="float32"),
        np.concatenate(labels) if labels else np.array([], dtype="int8"),
    )


def train_predict(name, batches, width, max_nonzero, counts, names, engines, seed, scratch):
    weight = float(np.sqrt(counts[0, 0] / counts[0, 1]))
    params = PARAMETERS[name].copy()
    if name == "logistic":
        model = SGDClassifier(**params, random_state=seed)
        rng = np.random.default_rng(seed)
        for epoch in range(2):
            seen = 0
            for X, y in batches(0, rng.permutation(names)):
                model.partial_fit(X, y, classes=[0, 1], sample_weight=np.where(y == 1, weight, 1).astype("float32"))
                seen += len(y)
            if seen != counts[0].sum():
                raise RuntimeError("로지스틱 학습에 전달한 행 수가 일치하지 않습니다.")
            print(f"로지스틱 epoch {epoch + 1}/2, {seen:,}행", flush=True)
        def predict(X):
            return model.predict_proba(X)[:, 1]
    elif name == "xgboost":
        xgb = engines[name]

        class DiskBatches(xgb.DataIter):
            def __init__(self, split):
                self.split = split
                super().__init__(cache_prefix=str(scratch / f"split_{split}"), on_host=False)
                self.reset()

            def reset(self):
                self.iterator = iter(batches(self.split))

            def next(self, input_data):
                item = next(self.iterator, None)
                if item is None:
                    return False
                X, y = item
                input_data(data=X, label=y)
                return True

        train_iter, valid_iter = DiskBatches(0), DiskBatches(1)
        train = xgb.ExtMemQuantileDMatrix(train_iter, max_bin=params["max_bin"], nthread=4)
        valid = xgb.ExtMemQuantileDMatrix(valid_iter, max_bin=params["max_bin"], nthread=4, ref=train)
        if train.num_row() != counts[0].sum() or valid.num_row() != counts[1].sum():
            raise RuntimeError("XGBoost의 학습 또는 검증 행 수가 일치하지 않습니다.")
        model = xgb.train(
            dict(params, scale_pos_weight=weight, seed=seed), train, num_boost_round=200,
            evals=[(valid, "validation")], early_stopping_rounds=20, verbose_eval=10,
        )
        last_round = model.best_iteration + 1
        del valid, train, valid_iter, train_iter

        def predict(X):
            return model.inplace_predict(X, iteration_range=(0, last_round))
    else:
        X, y = materialize(batches(0), int(counts[0].sum()), width, max_nonzero)
        weights = np.where(y == 1, weight, 1).astype("float32")
        if name == "random_forest":
            model = RandomForestClassifier(**params, random_state=seed)
            model.fit(X, y, sample_weight=weights)
        else:
            lgbm = engines[name]
            X_valid, y_valid = materialize(batches(1), int(counts[1].sum()), width, max_nonzero)
            model = lgbm.LGBMClassifier(**params, random_state=seed)
            model.fit(X, y, sample_weight=weights, eval_set=[(X_valid, y_valid)],
                      callbacks=[lgbm.early_stopping(30, first_metric_only=True), lgbm.log_evaluation(10)])
            del X_valid, y_valid
        del X, y, weights

        def predict(X):
            return model.predict_proba(X)[:, 1]

    valid, valid_y = predict_batches(batches(1), predict)
    test, test_y = predict_batches(batches(2), predict)
    if len(valid_y) != counts[1].sum() or len(test_y) != counts[2].sum():
        raise RuntimeError("검증 또는 테스트에 전달한 행 수가 일치하지 않습니다.")
    return dict(valid=valid, valid_y=valid_y, test=test, test_y=test_y)


def metrics_at_validation_threshold(predictions):
    y_valid, valid = predictions["valid_y"], predictions["valid"]
    y_test, test = predictions["test_y"], predictions["test"]
    precision, recall, thresholds = precision_recall_curve(y_valid, valid, drop_intermediate=True)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=precision + recall > 0)
    threshold = thresholds[f1.argmax()]
    predicted = test >= threshold
    positive = y_test == 1
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    return {
        "Precision": tp / max(tp + fp, 1), "Recall": tp / max(tp + fn, 1),
        "F1": 2 * tp / max(2 * tp + fp + fn, 1), "AP": average_precision_score(y_test, test),
        "TP": tp, "FP": fp, "FN": fn, "Threshold": float(threshold),
        "Test rows": len(y_test), "Test positive rows": int(positive.sum()),
    }


def save_predictions(path, prediction):
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("wb") as output:
            np.savez(output, **prediction)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_predictions(path):
    with np.load(path) as saved:
        return dict(saved)


def ensemble_predictions(paths):
    ranked = []
    for model, path in paths.items():
        with np.load(path) as saved:
            ranked.append((average_precision_score(saved["valid_y"], saved["valid"]), model))
    members = [name for _, name in sorted(ranked, reverse=True)[:2]]
    if len(members) != 2:
        raise ValueError("소프트 보팅에는 완료된 개별 모델이 두 개 이상 필요합니다.")
    left, right = [load_predictions(paths[member]) for member in members]
    if any(not np.array_equal(left[name], right[name]) for name in ("valid_y", "test_y")):
        raise RuntimeError("앙상블의 검증·테스트 행 순서가 다릅니다.")
    for key in ("valid", "test"):
        left[key] = 0.5 * (left[key] + right[key])
    return left, members


def run_experiments(paths, root, cases, models, collect_dates, read_days, timeline, *, seed=42):
    if not cases or set(cases) - CASES.keys() or not models or set(models) - set(MODELS):
        raise ValueError("A/B/C/D 케이스와 지원 모델을 선택하세요.")
    engines = load_engines(models)
    cache, meta = prepare(paths, root, collect_dates, read_days, timeline, seed)
    results_dir = cache / "results"
    results_dir.mkdir(exist_ok=True)
    metrics_path = results_dir / "metrics.csv"
    records = pd.read_csv(metrics_path).to_dict("records") if metrics_path.is_file() else []

    def save_metric(case, name, prediction, members=""):
        record = {
            "Case": case, "Target": f"target_{CASES[case][0]}d",
            "Location": CASES[case][1], "Model": name, "Ensemble members": members,
            **metrics_at_validation_threshold(prediction),
        }
        records[:] = [r for r in records if (r["Case"], r["Model"]) != (case, name)] + [record]
        temp_path = metrics_path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temp_path, index=False, encoding="utf-8-sig")
        temp_path.replace(metrics_path)
        print(f"{case} {name}: Precision={record['Precision']:.6f}, Recall={record['Recall']:.6f}, F1={record['F1']:.6f}",
              flush=True)

    print(f"원본 {meta['raw_rows']:,}행, HDD 분할(학습/검증/테스트) {meta['partition_hdds']}", flush=True)
    print(f"결과 경로: {metrics_path}", flush=True)
    for case in cases:
        batches, width, max_nonzero, counts = case_data(cache, meta, case)
        print(f"{case} {CASES[case]} (학습/검증/테스트 행 수 {counts.sum(axis=1).tolist()})", flush=True)
        paths_by_model = {name: results_dir / f"{case}_{name}.npz" for name in PARAMETERS}
        for name in models:
            if name == "ensemble":
                continue
            path = paths_by_model[name]
            if path.is_file():
                prediction = load_predictions(path)
            else:
                print(f"{case} {name} 학습 시작", flush=True)
                with TemporaryDirectory(prefix=f"{case}_{name}_", dir=cache) as folder:
                    prediction = train_predict(name, batches, width, max_nonzero, counts, meta["batches"],
                                               engines, seed, Path(folder))
                save_predictions(path, prediction)
            save_metric(case, name, prediction)
            del prediction
        if "ensemble" in models:
            available = {name: path for name, path in paths_by_model.items() if path.is_file()}
            prediction, members = ensemble_predictions(available)
            save_metric(case, "ensemble", prediction, " + ".join(members))
            del prediction
    return pd.DataFrame(records).sort_values(["Case", "F1"], ascending=[True, False]), metrics_path
