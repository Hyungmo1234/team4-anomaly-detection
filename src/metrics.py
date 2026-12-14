"""분류·회귀 지표, 이상 점수 임계값, MetroPT 선행시간.

점수가 클수록 이상(또는 양성)이라는 약속으로 맞춘다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def _nan_class_metrics() -> dict:
    return {
        "accuracy": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "confusion": [[0, 0], [0, 0]],
        "positive_rate": float("nan"),
        "classes": ["음성", "양성"],
        "per_class_f1": {},
    }


def anomaly_mask(y) -> np.ndarray:
    """0, normal, none 등은 정상. 없으면 최빈값을 정상으로 본다."""
    series = pd.Series(y)
    text = series.astype(str).str.strip().str.lower()
    known_normal = {"0", "0.0", "false", "normal", "none", "no", "ok"}
    if set(text.dropna().unique()) & known_normal:
        return (~text.isin(known_normal)).to_numpy()
    if series.dropna().empty:
        return np.zeros(len(series), dtype=bool)
    majority = series.mode(dropna=True).iloc[0]
    return (series != majority).to_numpy()


def first_persistent_true(mask: np.ndarray, persist: int) -> int | None:
    """True가 persist개 연속된 첫 시작 위치. 없으면 None."""
    flags = np.asarray(mask, dtype=bool)
    if persist <= 1:
        hits = np.flatnonzero(flags)
        return int(hits[0]) if len(hits) else None
    if len(flags) < persist:
        return None
    window = np.convolve(flags.astype(np.int16), np.ones(persist, dtype=np.int16), mode="valid")
    hits = np.flatnonzero(window >= persist)
    if len(hits) == 0:
        return None
    return int(hits[0])


def binary_metrics(y_true, scores, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    score = np.asarray(scores, dtype=float)
    out = _nan_class_metrics()
    if len(y) == 0:
        return out
    pred = (score >= threshold).astype(int)
    out["positive_rate"] = float(np.mean(pred))
    out["accuracy"] = float(accuracy_score(y, pred))
    out["precision"] = float(precision_score(y, pred, zero_division=0))
    out["recall"] = float(recall_score(y, pred, zero_division=0))
    out["f1"] = float(f1_score(y, pred, zero_division=0))
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    out["confusion"] = matrix.astype(int).tolist()
    if len(np.unique(y)) > 1 and np.isfinite(score).all():
        try:
            out["roc_auc"] = float(roc_auc_score(y, score))
        except ValueError:
            pass
        try:
            out["pr_auc"] = float(average_precision_score(y, score))
        except ValueError:
            pass
    return out


def _downsample_curve(x, y, max_points: int) -> tuple[list[float], list[float]]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) <= max_points:
        return x.tolist(), y.tolist()
    idx = np.linspace(0, len(x) - 1, max_points).astype(int)
    return x[idx].tolist(), y[idx].tolist()


def binary_curves(y_true, scores, max_points: int = 80) -> dict | None:
    y = np.asarray(y_true).astype(int)
    score = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, score)
    precision, recall, _ = precision_recall_curve(y, score)
    fpr_d, tpr_d = _downsample_curve(fpr, tpr, max_points)
    prec_d, rec_d = _downsample_curve(precision, recall, max_points)
    return {"fpr": fpr_d, "tpr": tpr_d, "precision": prec_d, "recall": rec_d}


def multiclass_metrics(y_true, y_pred, y_proba=None, classes=None) -> dict:
    y = np.asarray(y_true)
    pred = np.asarray(y_pred)
    labels = list(classes) if classes is not None else list(pd.unique(np.concatenate([y, pred])))
    matrix = confusion_matrix(y, pred, labels=labels)
    f1_each = f1_score(y, pred, average=None, labels=labels, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, average="macro", zero_division=0, labels=labels)),
        "recall": float(recall_score(y, pred, average="macro", zero_division=0, labels=labels)),
        "f1": float(f1_score(y, pred, average="macro", zero_division=0, labels=labels)),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "confusion": matrix.astype(int).tolist(),
        "positive_rate": float("nan"),
        "classes": [str(c) for c in labels],
        "per_class_f1": {str(c): float(v) for c, v in zip(labels, f1_each)},
    }
    if y_proba is not None and len(labels) > 1 and len(labels) <= 8:
        try:
            out["roc_auc"] = float(
                roc_auc_score(y, y_proba, multi_class="ovr", average="weighted", labels=labels)
            )
        except ValueError:
            pass
        aps = []
        for i, label in enumerate(labels):
            try:
                aps.append(average_precision_score((y == label).astype(int), y_proba[:, i]))
            except ValueError:
                continue
        if aps:
            out["pr_auc"] = float(np.mean(aps))
    return out


def regression_metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    out = _nan_class_metrics()
    out["confusion"] = None
    out["classes"] = []
    out["mae"] = float("nan")
    out["rmse"] = float("nan")
    out["r2"] = float("nan")
    if len(y) == 0:
        return out
    out["mae"] = float(mean_absolute_error(y, pred))
    out["rmse"] = float(np.sqrt(mean_squared_error(y, pred)))
    out["r2"] = float(r2_score(y, pred)) if len(y) > 1 else float("nan")
    return out


def score_threshold(scores: np.ndarray, fit_pos: np.ndarray, rate: float) -> float:
    """학습에 쓴 행의 상위 rate 지점을 임계값으로 쓴다."""
    base = np.asarray(scores, dtype=float)[fit_pos]
    base = base[np.isfinite(base)]
    if len(base) == 0:
        return 0.0
    rate = min(max(float(rate), 1e-4), 0.5)
    return float(np.quantile(base, 1.0 - rate))


def lead_times(times, scores, threshold: float, windows, lookback_hours: float = 48, persist: int = 3) -> list[dict]:
    """각 고장 시작 전에 점수가 임계값을 연속으로 넘는 최초 시각의 선행시간(시간)."""
    clock = pd.to_datetime(pd.Series(times), errors="coerce").reset_index(drop=True)
    if getattr(clock.dt, "tz", None) is not None:
        clock = clock.dt.tz_localize(None)
    score = np.asarray(scores, dtype=float)
    order = np.argsort(clock.to_numpy())
    clock = clock.iloc[order].reset_index(drop=True)
    score = score[order]
    stamps = clock.to_numpy()
    rows = []
    for window in windows:
        start = pd.Timestamp(window.start)
        end = pd.Timestamp(window.end)
        look_start = start - pd.Timedelta(hours=float(lookback_hours))
        before = (stamps >= np.datetime64(look_start)) & (stamps < np.datetime64(start))
        during = (stamps >= np.datetime64(start)) & (stamps <= np.datetime64(end))
        row = {
            "name": window.name,
            "start": str(start),
            "end": str(end),
            "lead_hours": None,
            "crossed": False,
            "censored": False,
            "mean_before": float(np.nanmean(score[before])) if before.any() else float("nan"),
            "mean_during": float(np.nanmean(score[during])) if during.any() else float("nan"),
            "n_before": int(before.sum()),
            "note": "",
        }
        if not before.any():
            row["note"] = "조회 구간에 표본이 없습니다."
            rows.append(row)
            continue
        seg_score = score[before]
        seg_time = clock[before].reset_index(drop=True)
        above = np.isfinite(seg_score) & (seg_score >= threshold)
        idx = first_persistent_true(above, int(persist))
        if idx is None:
            row["note"] = "임계값을 연속으로 넘지 않았습니다."
        else:
            row["lead_hours"] = float((start - seg_time.iloc[idx]).total_seconds() / 3600.0)
            row["crossed"] = True
            row["censored"] = idx == 0
            if row["censored"]:
                row["note"] = "조회 시작부터 이미 넘어서, 선행시간은 하한입니다."
            else:
                row["note"] = "연속으로 넘은 첫 시각 기준입니다."
        rows.append(row)
    return rows
