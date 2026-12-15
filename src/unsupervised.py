"""비지도 이상 점수.

모든 모델은 점수가 클수록 이상이다. 거리 기반 모델은 학습 구간으로만
표준화하고, 시간 열이 있으면 뒤쪽은 평가용으로 남긴다.
느린 모델은 max_fit 행만 학습한 뒤 전체 행에 점수를 매긴다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.catalog import spec_by_key
from src.metrics import anomaly_mask, binary_curves, binary_metrics, score_threshold


@dataclass
class AnomalyResult:
    key: str
    name: str
    params: dict
    seconds: float
    sampled: bool
    n_fit: int
    n_rows: int
    scores: np.ndarray | None
    threshold: float
    metrics: dict
    curves: dict | None
    extras: dict
    error: str | None = None
    run_id: str = ""
    note: str = ""
    feature_names: list = field(default_factory=list)


@dataclass
class AnomalyBatch:
    data_key: tuple
    feature_names: list
    row_pos: np.ndarray
    fit_pos: np.ndarray
    eval_pos: np.ndarray
    y_bin: np.ndarray | None
    label_name: str | None
    time_col: str | None
    time_cut: object
    results: list
    warnings: list
    baseline_mean: np.ndarray
    baseline_std: np.ndarray
    protocol: str
    rate: float = 0.02
    lookback: float = 48
    persist: int = 3
    focus_key: str | None = None


def _matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    block = df.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    med = block.median(numeric_only=True)
    filled = block.fillna(med).fillna(0.0)
    return np.nan_to_num(filled.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def _drop_constant(X: np.ndarray, names: list[str], fit_pos: np.ndarray):
    std = np.std(X[fit_pos], axis=0)
    keep = std > 1e-8
    if keep.all():
        return X, names, np.arange(X.shape[1]), None
    if int(keep.sum()) == 0:
        raise ValueError("모든 피처의 분산이 0입니다.")
    kept = [name for name, flag in zip(names, keep) if flag]
    note = f"분산이 거의 0인 열 {int((~keep).sum())}개를 모델 입력에서 뺐습니다."
    return X[:, keep], kept, np.flatnonzero(keep), note


def _take(fit_pos: np.ndarray, limit: int | None, seed: int = 42):
    if limit is None or len(fit_pos) <= limit:
        return fit_pos, False
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(fit_pos, size=int(limit), replace=False))
    return chosen, True


def _finite(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if np.isfinite(scores).all():
        return scores
    fill = np.nanmedian(scores) if np.isfinite(scores).any() else 0.0
    return np.where(np.isfinite(scores), scores, fill)


def _scale(X: np.ndarray, fit_idx: np.ndarray):
    scaler = StandardScaler()
    scaler.fit(X[fit_idx])
    return scaler, scaler.transform(X)


def _min_dist(X_all: np.ndarray, refs: np.ndarray) -> np.ndarray:
    if len(refs) > 3000:
        rng = np.random.default_rng(42)
        refs = refs[rng.choice(len(refs), 3000, replace=False)]
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(refs)
    dist, _ = nn.kneighbors(X_all)
    return dist.ravel()


def _rolling_scores(X: np.ndarray, times, window: int, robust: bool, reduce: str) -> np.ndarray:
    n = len(X)
    order = np.argsort(times) if times is not None else np.arange(n)
    frame = pd.DataFrame(X[order])
    min_periods = max(3, window // 5)
    if robust:
        center = frame.rolling(window, min_periods=min_periods).median()
        scale = (frame - center).abs().rolling(window, min_periods=min_periods).median() * 1.4826
    else:
        center = frame.rolling(window, min_periods=min_periods).mean()
        scale = frame.rolling(window, min_periods=min_periods).std()
    z = (frame - center) / scale.replace(0, np.nan)
    z = z.replace([np.inf, -np.inf], np.nan).fillna(0.0).abs()
    ordered = z.max(axis=1).to_numpy() if reduce == "최대" else z.mean(axis=1).to_numpy()
    scores = np.empty(n)
    scores[order] = ordered
    return scores


def _fit_model(key: str, params: dict, X_raw: np.ndarray, names: list[str], fit_idx: np.ndarray, times):
    note = ""
    spec = spec_by_key(key)
    used_idx, sampled = _take(fit_idx, spec.max_fit)
    if sampled:
        note = f"느려서 학습은 {len(used_idx):,}행만 사용하고, 점수는 전체 행에 매겼습니다."
    extras: dict = {"kind": key, "keep_names": names}
    used = dict(params)

    if key in {"rolling_z", "robust_z"}:
        reduce = params.get("reduce", "최대")
        if key == "rolling_z":
            scores = _rolling_scores(X_raw, times, int(params["window"]), bool(params.get("robust")), reduce)
            if times is None:
                note = (note + " " if note else "") + "시간 열이 없어 행 순서대로 창을 밀었습니다."
        else:
            med = np.median(X_raw[used_idx], axis=0)
            mad = np.median(np.abs(X_raw[used_idx] - med), axis=0)
            scale = 1.4826 * mad
            scale = np.where(scale < 1e-8, np.nan, scale)
            z = np.nan_to_num((X_raw - med) / scale, nan=0.0, posinf=0.0, neginf=0.0)
            scores = np.max(np.abs(z), axis=1) if reduce == "최대" else np.mean(np.abs(z), axis=1)
            extras.update({"center": med, "scale": np.where(np.isnan(scale), 1.0, scale)})
        return _finite(scores), extras, note, used, sampled, len(used_idx)

    scaler, Xs = _scale(X_raw, used_idx)
    extras["scaler"] = scaler
    X_fit = Xs[used_idx]

    if key == "isolation_forest":
        max_samples = min(int(params["max_samples"]), len(used_idx))
        max_samples = max(2, max_samples)
        cont = min(0.5, max(0.001, float(params["contamination"])))
        used["max_samples"] = max_samples
        used["contamination"] = cont
        model = IsolationForest(
            n_estimators=int(params["n_estimators"]),
            max_samples=max_samples,
            contamination=cont,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_fit)
        scores = -model.decision_function(Xs)
    elif key == "pca_recon":
        n_feat = Xs.shape[1]
        n_comp = int(params["n_components"])
        n_comp = max(1, min(n_comp, n_feat, len(used_idx) - 1))
        if n_feat > 1 and n_comp >= n_feat:
            n_comp = n_feat - 1
            note = (note + " " if note else "") + "재구성 오차가 남도록 성분 수를 한 개 줄였습니다."
        used["n_components"] = n_comp
        pca = PCA(n_components=n_comp, random_state=42)
        pca.fit(X_fit)
        recon = pca.inverse_transform(pca.transform(Xs))
        err = (Xs - recon) ** 2
        scores = err.mean(axis=1)
        extras.update({"model": pca, "explained": pca.explained_variance_ratio_.tolist(), "loadings": pca.components_.T})
    elif key == "kmeans_dist":
        k = int(params["n_clusters"])
        k = max(2, min(k, len(used_idx) - 1))
        used["n_clusters"] = k
        model = KMeans(n_clusters=k, n_init=5, random_state=42)
        model.fit(X_fit)
        dist = model.transform(Xs)
        scores = dist.min(axis=1)
        extras.update({"labels": dist.argmin(axis=1).astype(np.int16), "centers": scaler.inverse_transform(model.cluster_centers_)})
    elif key == "dbscan":
        eps = float(params["eps"])
        min_samples = max(2, min(int(params["min_samples"]), len(used_idx) - 1))
        used["min_samples"] = min_samples
        model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
        labels = model.fit_predict(X_fit)
        n_clusters = len(set(labels) - {-1})
        noise = float(np.mean(labels == -1))
        core = model.core_sample_indices_
        if len(core) == 0:
            refs = X_fit
            bit = "핵심 점이 없습니다. eps를 키우거나 최소 이웃을 줄이세요."
        else:
            refs = X_fit[core]
            bit = ""
        scores = _min_dist(Xs, refs)
        note = (note + " " if note else "") + f"학습 표본 군집 {n_clusters}개, 잡음 {noise:.1%}. {bit}".strip()
    elif key == "gmm":
        k = int(params["n_components"])
        k = max(1, min(k, max(1, len(used_idx) // 20), 8))
        used["n_components"] = k
        cov = params.get("covariance", "diag")
        model = GaussianMixture(n_components=k, covariance_type=cov, random_state=42, reg_covar=1e-6, n_init=1)
        model.fit(X_fit)
        scores = -model.score_samples(Xs)
    elif key == "lof":
        neighbors = int(params["n_neighbors"])
        neighbors = max(2, min(neighbors, len(used_idx) - 1))
        cont = min(0.5, max(0.001, float(params["contamination"])))
        used["n_neighbors"] = neighbors
        model = LocalOutlierFactor(n_neighbors=neighbors, novelty=True, contamination=cont, n_jobs=-1)
        model.fit(X_fit)
        scores = -model.decision_function(Xs)
    elif key == "ocsvm":
        kernel = params.get("kernel", "linear")
        nu = min(0.5, max(0.01, float(params["nu"])))
        fit_x = X_fit
        if kernel == "rbf" and len(fit_x) > 2500:
            rng = np.random.default_rng(42)
            fit_x = fit_x[rng.choice(len(fit_x), 2500, replace=False)]
            note = (note + " " if note else "") + "rbf 커널이라 학습 행을 2,500으로 더 줄였습니다."
        model = OneClassSVM(kernel=kernel, nu=nu, gamma="scale")
        model.fit(fit_x)
        scores = -model.decision_function(Xs)
    elif key == "elliptic":
        if len(used_idx) <= X_fit.shape[1] + 1:
            raise ValueError("Elliptic Envelope는 표본 수가 피처 수보다 충분히 커야 합니다.")
        cont = min(0.5, max(0.001, float(params["contamination"])))
        model = EllipticEnvelope(contamination=cont, random_state=42)
        model.fit(X_fit)
        scores = -model.decision_function(Xs)
    elif key == "mlp_ae":
        n_feat = X_fit.shape[1]
        bottleneck = max(1, min(int(params["bottleneck"]), max(1, n_feat - 1)))
        hidden = max(int(params["hidden"]), bottleneck)
        max_iter = int(params["max_iter"])
        used["bottleneck"] = bottleneck
        model = MLPRegressor(
            hidden_layer_sizes=(hidden, bottleneck, hidden),
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            early_stopping=len(used_idx) >= 150 and max_iter >= 30,
            random_state=42,
        )
        model.fit(X_fit, X_fit)
        recon = model.predict(Xs)
        scores = np.mean((Xs - recon) ** 2, axis=1)
        extras["model"] = model
        if getattr(model, "n_iter_", 0) >= max_iter:
            note = (note + " " if note else "") + "반복 한도에 도달했습니다."
    else:
        raise ValueError(f"알 수 없는 모델: {key}")

    return _finite(scores), extras, note.strip(), used, sampled, len(used_idx)


def split_positions(n: int, y_bin: np.ndarray | None, times, test_size: float, fit_on_normal: bool, groups=None):
    warnings = []
    time_cut = None
    if groups is not None and len(pd.unique(np.asarray(groups))) >= 2:
        from sklearn.model_selection import GroupShuffleSplit

        fit_pos, eval_pos = next(
            GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42).split(
                np.arange(n), y_bin, np.asarray(groups)
            )
        )
        protocol = f"그룹 단위 {test_size:.0%} 평가 (같은 그룹은 한쪽에만)"
    elif times is not None:
        order = np.argsort(np.asarray(times))
        cut = int(round(n * (1.0 - test_size)))
        cut = min(max(cut, 1), n - 1)
        fit_pos = order[:cut]
        eval_pos = order[cut:]
        time_cut = pd.Timestamp(pd.to_datetime(times[order[cut]]))
        protocol = f"시간 순 뒤 {test_size:.0%} 평가"
    elif y_bin is not None and len(np.unique(y_bin)) > 1 and np.min(np.bincount(y_bin.astype(int))) >= 2:
        from sklearn.model_selection import train_test_split

        idx = np.arange(n)
        fit_pos, eval_pos = train_test_split(idx, test_size=test_size, random_state=42, stratify=y_bin)
        protocol = f"계층 추출 {test_size:.0%} 평가"
    else:
        fit_pos = np.arange(n)
        eval_pos = np.arange(n)
        protocol = "전체 재대입"
        if times is None and y_bin is None:
            warnings.append("시간 열과 라벨이 없어 전체 구간에 학습하고 점수를 다시 매깁니다.")
    if fit_on_normal and y_bin is not None:
        normal = fit_pos[y_bin[fit_pos] == 0]
        if len(normal) >= 30:
            fit_pos = normal
            protocol += ", 정상만 학습"
        else:
            warnings.append("정상 행이 부족해 라벨과 관계없이 학습 구간을 썼습니다.")
    return np.asarray(fit_pos), np.asarray(eval_pos), time_cut, protocol, warnings


def rescore(batch: AnomalyBatch, rate: float) -> AnomalyBatch:
    batch.rate = float(rate)
    for result in batch.results:
        if result.error or result.scores is None:
            continue
        result.threshold = score_threshold(result.scores, batch.fit_pos, rate)
        if batch.y_bin is None:
            flagged = result.scores[batch.eval_pos] >= result.threshold
            result.metrics = {
                "accuracy": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "f1": float("nan"),
                "roc_auc": float("nan"),
                "pr_auc": float("nan"),
                "confusion": None,
                "positive_rate": float(np.mean(flagged)) if len(flagged) else float("nan"),
                "classes": [],
                "per_class_f1": {},
            }
        else:
            result.metrics = binary_metrics(batch.y_bin[batch.eval_pos], result.scores[batch.eval_pos], result.threshold)
    return batch


def run_anomaly_models(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_keys: list[str],
    params_by_model: dict,
    *,
    time_col: str | None,
    label_col: str | None,
    test_size: float = 0.3,
    fit_on_normal: bool = True,
    rate: float = 0.02,
    group_col: str | None = None,
    data_key=(),
    on_progress=None,
) -> AnomalyBatch:
    cols = [c for c in feature_cols if c in df.columns]
    if len(cols) < 1:
        raise ValueError("수치 피처가 없습니다.")
    keep = np.ones(len(df), dtype=bool)
    if label_col and label_col in df.columns:
        keep &= df[label_col].notna().to_numpy()
    if time_col and time_col in df.columns:
        keep &= pd.to_datetime(df[time_col], errors="coerce").notna().to_numpy()
    if group_col and group_col in df.columns:
        keep &= df[group_col].notna().to_numpy()
    row_pos = np.flatnonzero(keep)
    if len(row_pos) < 10:
        raise ValueError("학습할 행이 10개 미만입니다.")
    frame = df.iloc[row_pos]
    X = _matrix(frame, cols)
    times = None
    if time_col and time_col in frame.columns:
        times = pd.to_datetime(frame[time_col], errors="coerce").to_numpy()
    y_bin = None
    if label_col and label_col in frame.columns:
        y_bin = anomaly_mask(frame[label_col]).astype(int)
    groups = frame[group_col].astype(str).to_numpy() if group_col and group_col in frame.columns else None
    fit_pos, eval_pos, time_cut, protocol, warnings = split_positions(
        len(frame), y_bin, times, test_size, fit_on_normal and y_bin is not None, groups=groups
    )
    if len(frame) < 40:
        warnings.append("행이 40개 미만이라 지표가 불안정할 수 있습니다.")
    X, kept_names, keep_idx, drop_note = _drop_constant(X, cols, fit_pos)
    if drop_note:
        warnings.append(drop_note)
    mu = X[fit_pos].mean(axis=0)
    sd = X[fit_pos].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    batch = AnomalyBatch(
        data_key=data_key,
        feature_names=kept_names,
        row_pos=row_pos,
        fit_pos=fit_pos,
        eval_pos=eval_pos,
        y_bin=y_bin,
        label_name=label_col,
        time_col=time_col,
        time_cut=time_cut,
        results=[],
        warnings=warnings,
        baseline_mean=mu,
        baseline_std=sd,
        protocol=protocol,
        rate=rate,
    )
    # 상수 열을 빼서 행 순서는 그대로다. keep_idx는 원래 선택 대비 위치가 아니라
    # 이미 줄어든 행렬 기준이므로 설명에서는 feature_names를 그대로 쓴다.
    total = len(model_keys)
    for i, key in enumerate(model_keys):
        spec = spec_by_key(key)
        if on_progress:
            on_progress(i, total, spec.name)
        started = time.perf_counter()
        params = dict(params_by_model.get(key) or {})
        try:
            scores, extras, note, used, sampled, n_fit = _fit_model(key, params, X, kept_names, fit_pos, times)
            extras["keep_idx"] = np.arange(len(kept_names))
            result = AnomalyResult(
                key=key,
                name=spec.name,
                params=used,
                seconds=time.perf_counter() - started,
                sampled=sampled,
                n_fit=n_fit,
                n_rows=len(frame),
                scores=scores,
                threshold=0.0,
                metrics={},
                curves=None,
                extras=extras,
                note=note,
                feature_names=kept_names,
            )
            if y_bin is not None:
                result.curves = binary_curves(y_bin[eval_pos], scores[eval_pos])
        except Exception as exc:
            result = AnomalyResult(
                key=key,
                name=spec.name,
                params=params,
                seconds=time.perf_counter() - started,
                sampled=False,
                n_fit=0,
                n_rows=len(frame),
                scores=None,
                threshold=0.0,
                metrics={},
                curves=None,
                extras={},
                error=f"{type(exc).__name__}: {exc}",
                feature_names=kept_names,
            )
        batch.results.append(result)
        if on_progress:
            on_progress(i + 1, total, spec.name)
    return rescore(batch, rate)


def batch_matrix(df: pd.DataFrame, batch: AnomalyBatch) -> np.ndarray:
    frame = df.iloc[batch.row_pos]
    return _matrix(frame, batch.feature_names)


def display_pca(X: np.ndarray, fit_pos: np.ndarray):
    if X.shape[1] < 2 or len(fit_pos) < 3:
        return None
    scaler = StandardScaler().fit(X[fit_pos])
    transformed = scaler.transform(X)
    pca = PCA(n_components=2, random_state=42)
    pca.fit(transformed[fit_pos])
    return {
        "coords": pca.transform(transformed),
        "loadings": pca.components_.T,
        "explained": pca.explained_variance_ratio_,
    }


def reconstruction_contrib(result: AnomalyResult, X_kept: np.ndarray, row_idx: np.ndarray) -> np.ndarray | None:
    if result.extras.get("kind") not in {"pca_recon", "mlp_ae"}:
        return None
    model = result.extras.get("model")
    scaler = result.extras.get("scaler")
    if model is None or scaler is None or len(row_idx) == 0:
        return None
    scaled = scaler.transform(X_kept[row_idx])
    if result.extras["kind"] == "pca_recon":
        recon = model.inverse_transform(model.transform(scaled))
    else:
        recon = model.predict(scaled)
    return np.mean((scaled - recon) ** 2, axis=0)
