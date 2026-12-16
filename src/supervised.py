"""분류와 회귀.

시간 열이 있으면 뒤쪽을 평가로 남기고 순서를 섞지 않는다.
스케일이 필요한 모델만 학습 구간으로 표준화한다.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance

from src.catalog import spec_by_key
from src.metrics import binary_curves, binary_metrics, multiclass_metrics, regression_metrics
from src.unsupervised import _matrix

SHAP_KEYS = {
    "tree",
    "rf",
    "extra_trees",
    "gb",
    "hist_gb",
    "adaboost",
    "xgb",
    "lgbm",
    "tree_reg",
    "rf_reg",
    "gb_reg",
    "hist_gb_reg",
    "xgb_reg",
    "lgbm_reg",
}


@dataclass
class SupervisedResult:
    key: str
    name: str
    task: str
    params: dict
    seconds: float
    sampled: bool
    n_train: int
    n_test: int
    metrics: dict
    curves: dict | None
    importance: np.ndarray | None
    feature_names: list
    y_test: np.ndarray | None = None
    score_test: np.ndarray | None = None
    pred_test: np.ndarray | None = None
    multiclass: bool = False
    error: str | None = None
    run_id: str = ""
    note: str = ""
    threshold: float = 0.5


@dataclass
class SupervisedBatch:
    data_key: tuple
    task: str
    target: str
    feature_names: list
    row_pos: np.ndarray
    train_pos: np.ndarray
    test_pos: np.ndarray
    protocol: str
    positive_label: object
    results: list
    warnings: list
    threshold: float = 0.5


def infer_task(series: pd.Series) -> str:
    values = series.dropna()
    if values.nunique(dropna=True) <= 1:
        return "invalid"
    if bool(pd.api.types.is_bool_dtype(values)) or int(values.nunique(dropna=True)) <= 12:
        return "classification"
    if pd.api.types.is_numeric_dtype(values):
        return "regression"
    return "classification"


def choose_positive(y) -> object | None:
    values = pd.unique(y)
    if len(values) != 2:
        return None
    preferred = {"1", "1.0", "true", "yes", "failure", "anomaly", "fault"}
    for value in values:
        if str(value).strip().lower() in preferred:
            return value
    return pd.Series(y).value_counts().idxmin()


def make_split(n: int, y, times, test_size: float, task: str, groups=None):
    if groups is not None and len(pd.unique(np.asarray(groups))) >= 2:
        from sklearn.model_selection import GroupShuffleSplit

        train, test = next(
            GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42).split(
                np.arange(n), y, np.asarray(groups)
            )
        )
        return train, test, f"그룹 단위 {test_size:.0%} 평가 (같은 그룹은 한쪽에만)"
    if times is not None:
        order = np.argsort(np.asarray(times))
        cut = int(round(n * (1.0 - test_size)))
        cut = min(max(cut, 1), n - 1)
        return order[:cut], order[cut:], f"시간 순 뒤 {test_size:.0%} 평가"
    from sklearn.model_selection import train_test_split

    strat = None
    if task == "classification":
        _, counts = np.unique(y, return_counts=True)
        if len(counts) > 1 and counts.min() >= 2:
            strat = y
    try:
        train, test = train_test_split(np.arange(n), test_size=test_size, random_state=42, stratify=strat)
    except ValueError:
        train, test = train_test_split(np.arange(n), test_size=test_size, random_state=42)
        strat = None
    kind = "계층 추출" if strat is not None else "무작위 분할"
    return train, test, f"{kind} {test_size:.0%} 평가"


def _sample_rows(X, y, n, task: str, seed: int = 42):
    if len(y) <= n:
        return X, y, False
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    strat = y if task == "classification" else None
    try:
        take, _ = train_test_split(idx, train_size=n, random_state=seed, stratify=strat)
    except ValueError:
        take = np.random.default_rng(seed).choice(idx, n, replace=False)
    return X[take], y[take], True


def _cw(spec, enabled: bool) -> dict:
    if enabled and spec.balance == "class_weight":
        return {"class_weight": "balanced"}
    return {}


def _xgb_kwargs(params, ytr, spec, class_weight: bool, seed: int) -> dict:
    kw = dict(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )
    if spec.family == "classification" and class_weight and spec.balance == "xgb" and len(np.unique(ytr)) == 2:
        pos = max(int((ytr == 1).sum()), 1)
        neg = int((ytr == 0).sum())
        kw["scale_pos_weight"] = neg / pos
    return kw


def build_estimator(spec, params: dict, ytr, class_weight: bool, seed: int = 42):
    key = spec.key
    cw = _cw(spec, class_weight)
    if key == "dummy":
        return DummyClassifier(strategy=params.get("strategy", "most_frequent"), random_state=seed)
    if key == "logreg":
        # sklearn 1.10은 alpha(=1/C)를 받고, 3.11용 1.7은 C를 받는다. 화면의 C는 그대로 둔다.
        common = dict(max_iter=800, random_state=seed, **cw)
        if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
            return LogisticRegression(alpha=1.0 / float(params["C"]), **common)
        return LogisticRegression(C=float(params["C"]), **common)
    if key == "knn":
        return KNeighborsClassifier(n_neighbors=int(params["n_neighbors"]))
    if key == "tree":
        return DecisionTreeClassifier(max_depth=int(params["max_depth"]), random_state=seed, **cw)
    if key == "rf":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
            n_jobs=-1,
            **cw,
        )
    if key == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
            n_jobs=-1,
            **cw,
        )
    if key == "gb":
        return GradientBoostingClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
        )
    if key == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=int(params["max_iter"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
            **cw,
        )
    if key == "adaboost":
        return AdaBoostClassifier(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            random_state=seed,
        )
    if key == "svm":
        kernel = params.get("kernel", "linear")
        c_value = float(params["C"])
        if kernel == "rbf":
            return SVC(C=c_value, kernel="rbf", probability=True, random_state=seed)
        try:
            base = LinearSVC(C=c_value, dual="auto", max_iter=4000, random_state=seed, **cw)
        except TypeError:
            base = LinearSVC(C=c_value, max_iter=4000, random_state=seed, **cw)
        return CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    if key == "nb":
        return GaussianNB(var_smoothing=float(params["var_smoothing"]))
    if key == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(int(params["hidden"]),),
            max_iter=int(params["max_iter"]),
            random_state=seed,
        )
    if key == "xgb":
        from xgboost import XGBClassifier

        kw = _xgb_kwargs(params, ytr, spec, class_weight, seed)
        try:
            return XGBClassifier(**kw)
        except TypeError:
            kw.pop("tree_method", None)
            return XGBClassifier(**kw)
    if key == "lgbm":
        from lightgbm import LGBMClassifier

        kw = _xgb_kwargs(params, ytr, spec, class_weight, seed)
        kw.pop("tree_method", None)
        kw.pop("verbosity", None)
        kw.pop("scale_pos_weight", None)
        kw["verbose"] = -1
        if class_weight and spec.balance == "lgbm":
            kw["class_weight"] = "balanced"
        return LGBMClassifier(**kw)
    if key == "linear":
        return LinearRegression()
    if key == "ridge":
        return Ridge(alpha=float(params["alpha"]))
    if key == "lasso":
        return Lasso(alpha=float(params["alpha"]), max_iter=5000, random_state=seed)
    if key == "tree_reg":
        return DecisionTreeRegressor(max_depth=int(params["max_depth"]), random_state=seed)
    if key == "rf_reg":
        return RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
            n_jobs=-1,
        )
    if key == "gb_reg":
        return GradientBoostingRegressor(
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
        )
    if key == "hist_gb_reg":
        return HistGradientBoostingRegressor(
            max_iter=int(params["max_iter"]),
            learning_rate=float(params["learning_rate"]),
            max_depth=int(params["max_depth"]),
            random_state=seed,
        )
    if key == "knn_reg":
        return KNeighborsRegressor(n_neighbors=int(params["n_neighbors"]))
    if key == "xgb_reg":
        from xgboost import XGBRegressor

        kw = _xgb_kwargs(params, ytr, spec, False, seed)
        try:
            return XGBRegressor(**kw)
        except TypeError:
            kw.pop("tree_method", None)
            return XGBRegressor(**kw)
    if key == "lgbm_reg":
        from lightgbm import LGBMRegressor

        kw = _xgb_kwargs(params, ytr, spec, False, seed)
        kw.pop("tree_method", None)
        kw.pop("verbosity", None)
        kw["verbose"] = -1
        return LGBMRegressor(**kw)
    raise ValueError(f"알 수 없는 모델: {key}")


def _wrap(spec, estimator):
    if spec.scale:
        return Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    return estimator


def _final(model):
    if isinstance(model, Pipeline):
        return model.named_steps["model"]
    return model


def _importance(model, key: str, names: list[str], X_test, y_test, task: str):
    est = _final(model)
    n = len(names)
    if key == "dummy":
        return np.zeros(n)
    if hasattr(est, "feature_importances_"):
        values = np.asarray(est.feature_importances_, dtype=float)
        if values.shape == (n,):
            return values
    if hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float)
        if coef.ndim == 1 and coef.shape == (n,):
            return np.abs(coef)
        if coef.ndim == 2 and coef.shape[1] == n:
            return np.mean(np.abs(coef), axis=0)
    if key == "mlp" and hasattr(est, "coefs_"):
        return np.abs(est.coefs_[0]).sum(axis=1)
    if key == "nb" and hasattr(est, "theta_"):
        theta = np.asarray(est.theta_)
        if theta.shape[0] >= 2:
            return np.abs(theta[1] - theta[0]) if theta.shape[0] == 2 else np.std(theta, axis=0)
    scoring = "r2" if task == "regression" else ("f1_macro" if len(np.unique(y_test)) > 2 else "f1")
    sample_n = min(800, len(X_test))
    try:
        result = permutation_importance(
            model,
            X_test[:sample_n],
            y_test[:sample_n],
            n_repeats=3,
            random_state=42,
            scoring=scoring,
        )
        return np.asarray(result.importances_mean, dtype=float)
    except Exception:
        return None


def _decision_scores(estimator, X_train, y_train, X_test):
    estimator.fit(X_train, y_train)
    dec_tr = np.asarray(estimator.decision_function(X_train), dtype=float).reshape(-1)
    dec_te = np.asarray(estimator.decision_function(X_test), dtype=float).reshape(-1)
    if hasattr(estimator, "classes_") and list(estimator.classes_)[1:] and list(estimator.classes_)[-1] != 1:
        # 양수 방향이 양성 클래스가 아니면 뒤집는다.
        if 1 in list(estimator.classes_) and list(estimator.classes_).index(1) == 0:
            dec_tr = -dec_tr
            dec_te = -dec_te
    lo, hi = np.quantile(dec_tr, [0.01, 0.99])
    scores = np.clip((dec_te - lo) / (hi - lo + 1e-9), 0, 1)
    return estimator, scores


def rescore_supervised(batch: SupervisedBatch, threshold: float) -> SupervisedBatch:
    batch.threshold = float(threshold)
    for result in batch.results:
        if result.error or result.task != "classification" or result.multiclass or result.score_test is None:
            continue
        result.threshold = float(threshold)
        result.metrics = binary_metrics(result.y_test, result.score_test, threshold)
    return batch


def run_supervised(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    model_keys: list[str],
    params_by_model: dict,
    *,
    time_col: str | None,
    task: str | None = None,
    test_size: float = 0.3,
    class_weight: bool = True,
    group_col: str | None = None,
    threshold: float = 0.5,
    data_key=(),
    on_progress=None,
) -> SupervisedBatch:
    if target_col not in df.columns:
        raise ValueError("타깃 열이 없습니다.")
    cols = [c for c in feature_cols if c in df.columns and c != target_col]
    if not cols:
        raise ValueError("타깃을 뺀 수치 피처가 없습니다.")
    resolved = task or infer_task(df[target_col])
    if resolved == "invalid":
        raise ValueError("타깃의 값이 한 종류뿐입니다.")
    if resolved == "classification" and int(df[target_col].nunique(dropna=True)) > 30:
        raise ValueError("클래스 종류가 30개를 넘습니다. 식별자이거나 회귀 타깃일 수 있습니다.")
    keep = np.array(df[target_col].notna().to_numpy(), dtype=bool, copy=True)
    if time_col and time_col in df.columns:
        keep &= pd.to_datetime(df[time_col], errors="coerce").notna().to_numpy()
    if group_col and group_col in df.columns:
        keep &= df[group_col].notna().to_numpy()
    row_pos = np.flatnonzero(keep)
    if len(row_pos) < 20:
        raise ValueError("타깃이 있는 행이 20개 미만입니다.")
    frame = df.iloc[row_pos]
    X = _matrix(frame, cols)
    y = frame[target_col].to_numpy()
    times = pd.to_datetime(frame[time_col], errors="coerce").to_numpy() if time_col and time_col in frame.columns else None
    groups = frame[group_col].astype(str).to_numpy() if group_col and group_col in frame.columns else None
    train_pos, test_pos, protocol = make_split(len(frame), y, times, test_size, resolved, groups=groups)
    std = X[train_pos].std(axis=0)
    keep_cols = std > 1e-8
    warnings = []
    if not keep_cols.all():
        if int(keep_cols.sum()) == 0:
            raise ValueError("모든 피처의 분산이 0입니다.")
        X = X[:, keep_cols]
        cols = [name for name, flag in zip(cols, keep_cols) if flag]
        warnings.append(f"분산이 거의 0인 열 {int((~keep_cols).sum())}개를 뺐습니다.")
    y_train_raw = y[train_pos]
    y_test_raw = y[test_pos]
    positive = choose_positive(y_train_raw) if resolved == "classification" else None
    if resolved == "classification" and len(pd.unique(y_train_raw)) < 2:
        warnings.append("학습 구간에 클래스가 하나뿐입니다. 평가 비율을 줄이거나 다른 타깃을 고르세요.")
    batch = SupervisedBatch(
        data_key=data_key,
        task=resolved,
        target=target_col,
        feature_names=cols,
        row_pos=row_pos,
        train_pos=np.asarray(train_pos),
        test_pos=np.asarray(test_pos),
        protocol=protocol,
        positive_label=positive,
        results=[],
        warnings=warnings,
        threshold=threshold,
    )
    total = len(model_keys)
    for i, key in enumerate(model_keys):
        spec = spec_by_key(key)
        if spec.family != resolved:
            continue
        if on_progress:
            on_progress(i, total, spec.name)
        started = time.perf_counter()
        params = dict(params_by_model.get(key) or {})
        try:
            result = _fit_one(
                spec,
                params,
                X,
                y,
                train_pos,
                test_pos,
                class_weight=class_weight,
                threshold=threshold,
                started=started,
            )
        except Exception as exc:
            result = SupervisedResult(
                key=key,
                name=spec.name,
                task=resolved,
                params=params,
                seconds=time.perf_counter() - started,
                sampled=False,
                n_train=0,
                n_test=0,
                metrics={},
                curves=None,
                importance=None,
                feature_names=cols,
                error=f"{type(exc).__name__}: {exc}",
            )
        batch.results.append(result)
        if on_progress:
            on_progress(i + 1, total, spec.name)
    return attach_feature_names(batch)


def _fit_one(spec, params, X, y, train_pos, test_pos, class_weight: bool, threshold: float, started: float):
    task = spec.family
    y_train_raw = y[train_pos]
    y_test_raw = y[test_pos]
    positive = choose_positive(y_train_raw) if task == "classification" else None
    if task == "regression":
        ytr = np.asarray(y_train_raw, dtype=float)
        yte = np.asarray(y_test_raw, dtype=float)
        test_keep = np.arange(len(test_pos))
        multiclass = False
        class_labels = None
    elif positive is not None:
        ytr = np.where(np.asarray(y_train_raw) == positive, 1, 0).astype(int)
        yte = np.where(np.asarray(y_test_raw) == positive, 1, 0).astype(int)
        test_keep = np.arange(len(test_pos))
        multiclass = False
        class_labels = [0, 1]
    else:
        classes = list(pd.unique(y_train_raw))
        mapping = {value: i for i, value in enumerate(classes)}
        ytr = np.array([mapping[value] for value in y_train_raw])
        test_keep = np.array([i for i, value in enumerate(y_test_raw) if value in mapping], dtype=int)
        yte = np.array([mapping[y_test_raw[i]] for i in test_keep])
        multiclass = True
        class_labels = classes
    Xtr = X[train_pos]
    Xte = X[test_pos][test_keep]
    limit = spec.max_fit
    if spec.key == "svm" and params.get("kernel") == "rbf":
        limit = 3000 if limit is None else min(limit, 3000)
    note = ""
    sampled = False
    if limit and len(ytr) > limit:
        Xtr, ytr, sampled = _sample_rows(Xtr, ytr, int(limit), task)
        note = f"학습은 {len(ytr):,}행 표본입니다."
    score_idx = np.arange(len(yte))
    if spec.key in {"knn", "knn_reg"} or (spec.key == "svm" and params.get("kernel") == "rbf"):
        if len(yte) > 20000:
            score_idx = np.sort(np.random.default_rng(42).choice(len(yte), 20000, replace=False))
            note = (note + " " if note else "") + "평가도 20,000행만 사용했습니다."
    Xte_s = Xte[score_idx]
    yte_s = yte[score_idx]
    stored = dict(params)
    stored["class_weight"] = "balanced" if class_weight and spec.balance else "none"
    estimator = build_estimator(spec, params, ytr, class_weight)
    model = _wrap(spec, estimator)
    scores = None
    proba = None
    fallback = False
    try:
        model.fit(Xtr, ytr)
    except Exception as exc:
        if spec.key != "svm":
            raise
        fallback = True
        note = (note + " " if note else "") + f"확률 보정에 실패해 결정 점수를 0~1로 맞췄습니다 ({exc})."
        scaler = StandardScaler().fit(Xtr) if spec.scale else None
        Xtr_f = scaler.transform(Xtr) if scaler is not None else Xtr
        Xte_f = scaler.transform(Xte_s) if scaler is not None else Xte_s
        try:
            base = LinearSVC(C=float(params["C"]), dual="auto", max_iter=4000, random_state=42, **_cw(spec, class_weight))
        except TypeError:
            base = LinearSVC(C=float(params["C"]), max_iter=4000, random_state=42, **_cw(spec, class_weight))
        base, scores = _decision_scores(base, Xtr_f, ytr, Xte_f)
        model = base
        pred = (scores >= threshold).astype(int)
    if not fallback:
        pred = model.predict(Xte_s)
        if task == "classification":
            scores, proba = _positive_scores(model, Xte_s, binary=not multiclass)
            if scores is None and not multiclass and hasattr(model, "decision_function"):
                # 보정 없는 결정 점수.
                dec = np.asarray(model.decision_function(Xte_s), dtype=float).reshape(-1)
                scores = 1 / (1 + np.exp(-dec))
        else:
            scores = None
    if task == "regression":
        metrics = regression_metrics(yte_s, pred)
        curves = None
        pred_out = np.asarray(pred, dtype=float)
        score_out = None
    elif multiclass:
        metrics = multiclass_metrics(yte_s, pred, y_proba=proba, classes=list(range(len(class_labels))))
        metrics["classes"] = [str(c) for c in class_labels]
        curves = None
        pred_out = np.asarray(pred)
        score_out = None
    else:
        if scores is None:
            scores = pred.astype(float)
        metrics = binary_metrics(yte_s, scores, threshold)
        curves = binary_curves(yte_s, scores)
        pred_out = (scores >= threshold).astype(int)
        score_out = np.asarray(scores, dtype=float)
    importance = _importance(model, spec.key, spec_feature_names(model, len(Xtr[0])), Xte_s, yte_s, task)
    # 중요도 길이가 피처와 같아야 한다.
    names = [f"f{i}" for i in range(Xtr.shape[1])]
    if importance is not None and len(importance) != Xtr.shape[1]:
        importance = None
    return SupervisedResult(
        key=spec.key,
        name=spec.name,
        task=task,
        params=stored,
        seconds=time.perf_counter() - started,
        sampled=sampled,
        n_train=int(len(ytr)),
        n_test=int(len(yte_s)),
        metrics=metrics,
        curves=curves,
        importance=importance,
        feature_names=[],  # 호출부가 채운다
        y_test=np.asarray(yte_s),
        score_test=score_out,
        pred_test=pred_out,
        multiclass=multiclass,
        note=note.strip(),
        threshold=threshold,
    )


def spec_feature_names(model, n: int):
    return [f"f{i}" for i in range(n)]


def _positive_scores(model, X, binary: bool):
    if not hasattr(model, "predict_proba"):
        return None, None
    proba = model.predict_proba(X)
    if not binary:
        return None, proba
    est = _final(model)
    classes = list(getattr(est, "classes_", getattr(model, "classes_", range(proba.shape[1]))))
    if 1 in classes:
        return proba[:, list(classes).index(1)], proba
    return proba[:, -1], proba


def attach_feature_names(batch: SupervisedBatch):
    for result in batch.results:
        result.feature_names = list(batch.feature_names)
    return batch


def run_supervised_named(*args, **kwargs) -> SupervisedBatch:
    batch = run_supervised(*args, **kwargs)
    return attach_feature_names(batch)


def _mean_abs_shap(values) -> np.ndarray:
    if isinstance(values, list):
        stacked = np.stack([np.abs(np.asarray(item, dtype=float)) for item in values], axis=0)
        return stacked.mean(axis=(0, 1))
    array = np.abs(np.asarray(values, dtype=float))
    if array.ndim == 3:
        return array.mean(axis=(0, 2))
    return array.mean(axis=0)


def attach_shap(df: pd.DataFrame, batch: SupervisedBatch, result: SupervisedResult) -> str:
    """트리 모델을 다시 맞춰 SHAP 평균을 붙인다. 추정기는 세션에 남기지 않는다."""
    if result.error or result.key not in SHAP_KEYS:
        return "트리 계열 모델에서만 SHAP을 계산합니다."
    try:
        import shap
    except ImportError:
        return "shap이 없습니다. pip install -r requirements-optional.txt"
    spec = spec_by_key(result.key)
    frame = df.iloc[batch.row_pos]
    matrix = _matrix(frame, batch.feature_names)
    target = frame[batch.target].to_numpy()
    y_train_raw = target[batch.train_pos]
    y_test_raw = target[batch.test_pos]
    if batch.task == "regression":
        ytr = np.asarray(y_train_raw, dtype=float)
        test_keep = np.arange(len(batch.test_pos))
    elif batch.positive_label is not None:
        ytr = np.where(np.asarray(y_train_raw) == batch.positive_label, 1, 0).astype(int)
        test_keep = np.arange(len(batch.test_pos))
    else:
        classes = list(pd.unique(y_train_raw))
        mapping = {value: index for index, value in enumerate(classes)}
        ytr = np.array([mapping[value] for value in y_train_raw])
        test_keep = np.array([i for i, value in enumerate(y_test_raw) if value in mapping], dtype=int)
    Xtr = matrix[batch.train_pos]
    Xte = matrix[batch.test_pos][test_keep]
    cap = 8000 if spec.max_fit is None else min(int(spec.max_fit), 8000)
    Xtr, ytr, sampled = _sample_rows(Xtr, ytr, cap, batch.task)
    params = {key: value for key, value in result.params.items() if key != "class_weight"}
    balanced = result.params.get("class_weight") == "balanced"
    model = _wrap(spec, build_estimator(spec, params, ytr, balanced))
    model.fit(Xtr, ytr)
    estimator = _final(model)
    explain_x = Xte[:200]
    if spec.scale and isinstance(model, Pipeline):
        explain_x = model.named_steps["scaler"].transform(explain_x)
        estimator = model.named_steps["model"]
    explainer = shap.TreeExplainer(estimator)
    values = _mean_abs_shap(explainer.shap_values(explain_x))
    if values.shape[0] != len(batch.feature_names):
        return "SHAP 길이가 피처 수와 맞지 않습니다."
    result.shap_mean = values
    note = "SHAP은 평가 앞 200행을, 학습은 최대 8,000행으로 다시 맞춰 계산했습니다."
    if sampled:
        note += " 학습 행을 줄였습니다."
    return note
