"""학습 코드(experiments/undersampling_hgst/common.py)와 같은 정의로 모델 입력을 만든다.

일별 행(오래된 것부터) 한 디스크 분량을 받는다. 파생 피처는 모두 과거 방향이다.
  _d7 / _d30 : 7행·30행 전 대비 변화량 (학습도 행 기준 shift)
  _max30     : 최근 30행 최대값
  _ever      : 처음부터 지금까지 한 번이라도 0보다 컸는가 (0/1)
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

SUFFIXES = ("_d7", "_d30", "_max30", "_ever")


def flatten_attributes(attributes: Iterable[dict] | dict | None) -> dict[str, float]:
    """parse_smart의 속성 목록을 Backblaze 열 이름(smart_{id}_normalized/raw)으로 편다."""
    rows = attributes.values() if isinstance(attributes, dict) else (attributes or [])
    out: dict[str, float] = {}
    for item in rows:
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        attr_id = int(item["id"])
        for kind in ("normalized", "raw"):
            value = item.get(kind)
            if value is not None:
                out[f"smart_{attr_id}_{kind}"] = value
    return out


def base_of(name: str) -> tuple[str, str | None]:
    for suffix in SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, None


def _derived(x: pd.Series, suffix: str) -> pd.Series:
    if suffix == "_d7":
        return x - x.shift(7)
    if suffix == "_d30":
        return x - x.shift(30)
    if suffix == "_max30":
        return x.rolling(30, min_periods=1).max()
    return (x.fillna(0) > 0).astype("int8").cummax()


def build_features(daily: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """names 순서대로 float32 피처 표를 돌려준다. 없는 열은 결측(NaN), 없는 열의 _ever는 학습과 같게 0."""
    cols: dict[str, pd.Series] = {}
    empty = pd.Series(np.nan, index=daily.index, dtype="float64")
    for name in names:
        base, suffix = base_of(name)
        x = pd.to_numeric(daily[base], errors="coerce").astype("float64") if base in daily.columns else empty
        cols[name] = x if suffix is None else _derived(x, suffix)
    return pd.DataFrame(cols, index=daily.index).astype("float32")
