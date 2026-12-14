"""점수에서 한국어 해석 문장을 만든다.

센서 이름은 학습 결과의 평균 차이로만 고른다. 문헌에 적힌 센서명을 넣지 않는다.
"""

from __future__ import annotations

import numpy as np


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _join(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]}와 {names[1]}"
    return ", ".join(names[:-1]) + "와 " + names[-1]


def signed_shift(batch, scores: np.ndarray, threshold: float, X: np.ndarray, row_idx: np.ndarray | None = None) -> np.ndarray | None:
    """선택 행의 평균이 학습 평균에서 몇 표준편차 벗어났는지."""
    if row_idx is None:
        flagged = np.asarray(scores) >= threshold
        row_idx = np.flatnonzero(flagged)
    row_idx = np.asarray(row_idx, dtype=int)
    if len(row_idx) == 0 or X.size == 0:
        return None
    mu = np.asarray(batch.baseline_mean, dtype=float)
    sd = np.asarray(batch.baseline_std, dtype=float)
    if mu.shape[0] != X.shape[1]:
        return None
    return (X[row_idx].mean(axis=0) - mu) / sd


def interpret_anomaly(batch, result, X: np.ndarray, leads: list[dict] | None = None, lookback_hours: float = 48) -> str:
    if result is None or result.error or result.scores is None:
        return "표시할 이상 점수가 없습니다."
    shift = signed_shift(batch, result.scores, result.threshold, X)
    parts = []
    if shift is not None:
        order = np.argsort(shift)
        low = [(batch.feature_names[i], shift[i]) for i in order[:3] if shift[i] < -0.3]
        high = [(batch.feature_names[i], shift[i]) for i in order[::-1][:3] if shift[i] > 0.3]
        bits = []
        if high:
            bits.append(f"{_join([name for name, _ in high])}가 학습 평균보다 높")
        if low:
            bits.append(f"{_join([name for name, _ in low])}가 학습 평균보다 낮")
        if bits:
            parts.append("고".join(bits) + "을 때 이상 점수가 커지는 경향이 있습니다.")
        else:
            parts.append("임계값을 넘긴 행과 학습 평균의 차이가 크지 않습니다.")
    else:
        parts.append("임계값을 넘긴 행이 없어 센서 방향을 계산하지 못했습니다.")
    metrics = result.metrics or {}
    pr = _finite(metrics.get("pr_auc"))
    f1 = _finite(metrics.get("f1"))
    if pr is not None and f1 is not None:
        parts.append(
            f"평가 구간에서 {result.name}의 PR-AUC는 {pr:.3f}, F1은 {f1:.3f}입니다. "
            "점 단위 F1은 공식 고장 구간만 양성으로 보아, 고장 전 점수 상승은 거짓 양성으로 잡힐 수 있습니다."
        )
    elif batch.y_bin is None:
        parts.append("라벨이 없어 정밀도·재현율은 계산하지 않았습니다. 점수가 큰 행을 시간 축에서 확인하세요.")
    if leads:
        parts.append(lead_sentences(leads, lookback_hours))
    return " ".join(parts)


def lead_sentences(leads: list[dict], lookback_hours: float) -> str:
    bits = []
    for row in leads:
        name = row["name"]
        hours = row.get("lead_hours")
        if row.get("n_before", 0) == 0:
            bits.append(f"{name}은 조회 구간에 표본이 없습니다.")
        elif not row.get("crossed"):
            bits.append(f"{name}은 시작 전 {lookback_hours:g}시간 안에 임계값을 연속으로 넘지 않았습니다.")
        elif row.get("censored"):
            bits.append(f"{name}은 조회 시작부터 이미 임계값을 넘어, 선행시간은 {hours:.1f}시간 이상입니다.")
        else:
            bits.append(f"{name}은 시작 {hours:.1f}시간 전부터 점수가 임계값을 넘었습니다.")
    return " ".join(bits)


def top_features(result, k: int = 3) -> list[str]:
    values = getattr(result, "shap_mean", None)
    if values is None:
        values = result.importance
    if values is None:
        return []
    arr = np.asarray(values, dtype=float)
    if arr.shape[0] != len(result.feature_names):
        return []
    order = np.argsort(np.abs(arr))[::-1]
    names = []
    for idx in order:
        if not np.isfinite(arr[idx]) or abs(arr[idx]) <= 0:
            continue
        names.append(result.feature_names[idx])
        if len(names) >= k:
            break
    return names


def interpret_supervised(batch) -> str:
    ok = [r for r in batch.results if not r.error and r.metrics]
    if not ok:
        return "학습에 성공한 모델이 없습니다."
    if batch.task == "regression":
        def reg_key(result):
            r2 = _finite(result.metrics.get("r2"))
            rmse = _finite(result.metrics.get("rmse"))
            return (r2 if r2 is not None else -1e9, -(rmse if rmse is not None else 1e18))

        best = max(ok, key=reg_key)
        r2 = _finite(best.metrics.get("r2"))
        rmse = _finite(best.metrics.get("rmse"))
        mae = _finite(best.metrics.get("mae"))
        names = top_features(best)
        feat = _join(names) if names else "계산된 중요 피처 없음"

        def num(value):
            return "-" if value is None else f"{value:.3f}"

        return (
            f"회귀에서는 {best.name}이 가장 낫습니다. "
            f"R² {num(r2)}, RMSE {num(rmse)}, MAE {num(mae)}. "
            f"영향이 큰 피처는 {feat}입니다."
        )
    def cls_key(result):
        f1 = _finite(result.metrics.get("f1"))
        pr = _finite(result.metrics.get("pr_auc"))
        return (f1 if f1 is not None else -1, pr if pr is not None else -1)

    best = max(ok, key=cls_key)
    dummy = next((r for r in ok if r.key == "dummy"), None)
    f1 = _finite(best.metrics.get("f1"))
    pr = _finite(best.metrics.get("pr_auc"))
    names = top_features(best)
    feat = _join(names) if names else "계산된 중요 피처 없음"
    f1_text = "-" if f1 is None else f"{f1:.3f}"
    sentence = f"분류에서는 {best.name}의 F1이 {f1_text}"
    if pr is not None:
        sentence += f", PR-AUC가 {pr:.3f}"
    sentence += f"입니다. 상위 피처는 {feat}입니다."
    if dummy is not None and best.key != "dummy":
        dummy_f1 = _finite(dummy.metrics.get("f1"))
        dummy_pr = _finite(dummy.metrics.get("pr_auc"))
        if dummy_f1 is not None and f1 is not None and f1 <= dummy_f1 + 1e-6:
            sentence += " 다만 더미 기준선보다 낫다고 보기 어렵습니다."
        elif dummy_pr is not None and pr is not None and pr < dummy_pr + 0.05:
            sentence += " F1은 더미보다 높지만 PR-AUC가 더미와 비슷해, 평가 구간에서 뚜렷한 개선으로 보기는 어렵습니다."
        elif dummy_f1 is not None:
            sentence += f" 더미 기준선의 F1 {dummy_f1:.3f}보다 높습니다."
    if best.multiclass:
        sentence += " 클래스가 여러 개라 F1은 매크로 평균입니다."
    return sentence
