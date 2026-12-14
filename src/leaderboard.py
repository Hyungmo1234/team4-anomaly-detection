"""세션 리더보드 한 줄 만들기와 최고 모델 표시.

임계값만 바뀌면 같은 run_id 줄을 갈아끼운다.
"""

from __future__ import annotations

import json

import numpy as np

FAMILY_KO = {"anomaly": "비지도", "classification": "분류", "regression": "회귀"}

SHOW_COLUMNS = [
    "데이터",
    "구분",
    "모델",
    "최고",
    "F1",
    "정밀도",
    "재현율",
    "PR-AUC",
    "ROC-AUC",
    "정확도",
    "MAE",
    "RMSE",
    "R2",
    "학습시간(초)",
    "학습행",
    "임계값",
    "상위비율%",
    "평가",
    "파라미터",
    "표본",
]


def _num(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _params_text(params: dict) -> str:
    if not params:
        return ""
    text = json.dumps(params, ensure_ascii=False, default=str, sort_keys=True)
    return text if len(text) <= 80 else text[:77] + "..."


def make_row(
    *,
    dataset: str,
    family: str,
    name: str,
    metrics: dict,
    seconds: float,
    n_fit: int,
    threshold,
    rate,
    protocol: str,
    params: dict,
    sampled: bool,
    run_id: str,
    curves: dict | None = None,
) -> dict:
    metrics = metrics or {}
    row = {
        "데이터": dataset,
        "구분": FAMILY_KO.get(family, family),
        "모델": name,
        "최고": "",
        "F1": _num(metrics.get("f1")),
        "정밀도": _num(metrics.get("precision")),
        "재현율": _num(metrics.get("recall")),
        "PR-AUC": _num(metrics.get("pr_auc")),
        "ROC-AUC": _num(metrics.get("roc_auc")),
        "정확도": _num(metrics.get("accuracy")),
        "MAE": _num(metrics.get("mae")),
        "RMSE": _num(metrics.get("rmse")),
        "R2": _num(metrics.get("r2")),
        "학습시간(초)": round(float(seconds), 2) if seconds is not None else None,
        "학습행": int(n_fit),
        "임계값": _num(threshold),
        "상위비율%": None if rate is None else round(float(rate) * 100, 2),
        "평가": protocol,
        "파라미터": _params_text(params),
        "표본": "표본 학습" if sampled else "학습 구간 전체",
        "_family": family,
        "_run_id": run_id,
        "_best": False,
        "_fpr": (curves or {}).get("fpr"),
        "_tpr": (curves or {}).get("tpr"),
        "_precision": (curves or {}).get("precision"),
        "_recall": (curves or {}).get("recall"),
    }
    return row


def upsert(rows: list[dict], row: dict, limit: int = 40) -> list[dict]:
    kept = [item for item in rows if item.get("_run_id") != row.get("_run_id")]
    kept.append(row)
    if len(kept) > limit:
        kept = kept[-limit:]
    return mark_best(kept)


def mark_best(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["_best"] = False
        row["최고"] = ""
    groups: dict[str, list] = {}
    for row in rows:
        groups.setdefault(row.get("구분"), []).append(row)
    for family, group in groups.items():
        if family == "회귀":
            scored = [row for row in group if _num(row.get("R2")) is not None]
            if not scored:
                continue
            best = max(scored, key=lambda row: (_num(row["R2"]), -(_num(row.get("RMSE")) or 1e18)))
        elif family == "비지도":
            scored = [row for row in group if _num(row.get("PR-AUC")) is not None]
            if not scored:
                continue
            best = max(scored, key=lambda row: (_num(row["PR-AUC"]), _num(row.get("F1")) or -1))
        else:
            scored = [row for row in group if _num(row.get("F1")) is not None]
            if not scored:
                continue
            best = max(scored, key=lambda row: (_num(row["F1"]), _num(row.get("PR-AUC")) or -1))
        best["_best"] = True
        best["최고"] = "●"
    return rows
