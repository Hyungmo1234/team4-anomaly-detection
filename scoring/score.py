"""디스크 한 대의 일별 기록에 점수를 매긴다. 종류에 맞는 점수 하나만 고른다 (평균 내지 않는다)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from scoring.features import build_features, flatten_attributes
from scoring.health import SECTOR_ATTRS, health_score
from scoring.registry import HEALTH_GROUP, Registry, is_ssd, maker_of

KIND_MODEL, KIND_HEALTH = "model", "health"


@dataclass(frozen=True)
class Score:
    kind: str           # model | health
    group: str          # 대시보드 묶음: 제조사 이름(학습 4사 HDD) 또는 HEALTH_GROUP(SSD·그 밖의 디스크)
    maker: str | None
    risk_score: float
    tier1: float
    tier2: float
    reason: str
    note: str


def flat_record(item: dict) -> dict:
    """보고 한 건을 평평한 dict로. attributes(목록)를 smart_*_normalized/raw 열로 펴서 합친다."""
    out = {k: v for k, v in item.items() if k != "attributes"}
    for key, value in flatten_attributes(item.get("attributes")).items():
        out.setdefault(key, value)
        if out[key] is None:
            out[key] = value
    return out


def daily_frame(history: list[dict]) -> pd.DataFrame:
    """일별 기록(오래된 것부터). 같은 날이 여러 번이면 마지막 보고를 쓴다."""
    df = pd.DataFrame([flat_record(item) for item in history])
    if "day" in df.columns:
        df = df.drop_duplicates("day", keep="last").sort_values("day", kind="stable")
    return df.reset_index(drop=True)


def _model_reason(df: pd.DataFrame) -> str:
    last = df.iloc[-1]
    parts = []
    for attr_id, label in SECTOR_ATTRS.items():
        col = f"smart_{attr_id}_raw"
        if col not in df.columns or pd.isna(last[col]) or last[col] <= 0:
            continue
        week = df[col].iloc[-8] if len(df) >= 8 else None   # 7일 전 기록이 있을 때만 변화량을 적는다
        delta = last[col] - week if week is not None and pd.notna(week) else 0
        parts.append(f"{label} {last[col]:.0f}" + (f" (7일 +{delta:.0f})" if delta > 0 else ""))
    return " · ".join(parts[:2]) if parts else "SMART 패턴(단일 원인 없음)"


def score_history(history: list[dict], registry: Registry) -> Score:
    if not history:
        raise ValueError("기록이 비어 있습니다")
    df = daily_frame(history)
    latest = df.iloc[-1].to_dict()
    maker = maker_of(latest.get("model"))
    if not is_ssd(latest) and maker in registry.models:
        spec = registry.models[maker]
        risk = spec.predict(build_features(df, spec.features))
        return Score(KIND_MODEL, maker, maker, round(risk, 6), spec.tier1, spec.tier2,
                     _model_reason(df), f"{maker} 학습 모델 · {spec.name}")
    if is_ssd(latest):
        note = "SSD/NVMe · 모델 대상 아님(HDD 학습 모델) · 규칙 기반 점수"
    elif maker in registry.pending:
        note = f"{maker} HDD · 모델 파일 없음({registry.pending[maker]}) · 규칙 기반 점수"
    else:
        note = "학습 제조사 밖 HDD · 규칙 기반 점수"
    health = health_score(latest)
    # 모델 파일을 기다리는 제조사 HDD는 화면에서 제조사별로 보이게 그 이름으로 묶는다 (점수·임계값은 규칙 점수)
    group = maker if not is_ssd(latest) and maker in registry.pending else HEALTH_GROUP
    return Score(KIND_HEALTH, group, maker, health.score, registry.health_tier1, registry.health_tier2,
                 health.reason, note)
