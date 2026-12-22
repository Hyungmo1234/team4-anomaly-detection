"""전체 디스크 현황(OPS-02) 계산: 디스크별 현재 상태, 미니 추이, 개별/묶음 타일 배치.

상태는 고위험·주의·정상 + 미수신 네 가지다.
미수신 = 최근 MISSING_LOOKBACK_DAYS일 안에 데이터가 있었는데 기준일에는 없는 디스크 (가동 중단·교체 의심).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dashboard import limits as LM
from dashboard.data import ALL, TIER_LABEL

STATE_HIGH, STATE_WATCH, STATE_NORMAL, STATE_MISSING = "고위험", "주의", "정상", "미수신"
STATE_ORDER = [STATE_HIGH, STATE_WATCH, STATE_MISSING, STATE_NORMAL]
ALL_STATES = "전체"

MISSING_LOOKBACK_DAYS = 7
SPARK_DAYS = 14
INDIVIDUAL_LIMIT = 200  # 모니터링 대수가 이 이하면 모든 디스크를 개별 타일로, 넘으면 정상은 모델별로 묶는다

SORT_STATE, SORT_SCORE, SORT_SERIAL = "상태 → 위험 점수", "위험 점수 높은 순", "시리얼 순"
SORTS = [SORT_STATE, SORT_SCORE, SORT_SERIAL]


def disk_states(tiered: pd.DataFrame, ref_date, maker: str = ALL,
                lookback_days: int = MISSING_LOOKBACK_DAYS) -> pd.DataFrame:
    """기준일 시점의 디스크별 상태. 기준일 행이 있으면 그날 등급, 없으면 최근 행 기준으로 미수신."""
    ref = pd.Timestamp(ref_date)
    window = tiered[(tiered["date"] <= ref) & (tiered["date"] >= ref - pd.Timedelta(days=lookback_days))]
    if maker != ALL:
        window = window[window["manufacturer"] == maker]
    last = window.sort_values("date", kind="stable").groupby("drive_key", sort=False).tail(1).copy()

    on_ref = last["date"] == ref
    last["state"] = np.where(on_ref, last["tier"].map(TIER_LABEL), STATE_MISSING)
    last["days_missing"] = np.where(on_ref, 0, (ref - last["date"]).dt.days).astype(int)
    last["streak"] = np.where(on_ref, last["streak"], 0).astype(int)
    hours = last["smart_9_raw"] if "smart_9_raw" in last.columns else pd.Series(np.nan, index=last.index)
    last["power_on_hours"] = hours.astype(float)
    last = LM.add_limits(last)
    cols = ["drive_key", "manufacturer", "serial_number", "model", "state", "risk_score", "streak",
            "days_missing", "power_on_hours", "date", "tier1_thr", "tier2_thr", *LM.COLUMNS]
    return sort_states(last[cols].rename(columns={"date": "last_date"}), SORT_STATE)


def sort_states(states: pd.DataFrame, how: str) -> pd.DataFrame:
    if how == SORT_SCORE:
        out = states.sort_values(["risk_score", "serial_number"], ascending=[False, True], kind="stable")
    elif how == SORT_SERIAL:
        out = states.sort_values("serial_number", kind="stable")
    else:
        rank = states["state"].map({s: i for i, s in enumerate(STATE_ORDER)})
        out = states.assign(_rank=rank).sort_values(["_rank", "risk_score", "serial_number"],
                                                    ascending=[True, False, True], kind="stable")
        out = out.drop(columns="_rank")
    return out.reset_index(drop=True)


def filter_states(states: pd.DataFrame, state: str, query: str) -> pd.DataFrame:
    out = states if state == ALL_STATES else states[states["state"] == state]
    q = query.strip().lower()
    if q:
        hit = out["serial_number"].str.lower().str.contains(q, regex=False) | \
            out["model"].str.lower().str.contains(q, regex=False)
        out = out[hit]
    return out.reset_index(drop=True)


def state_counts(states: pd.DataFrame) -> dict[str, int]:
    counts = states["state"].value_counts()
    return {s: int(counts.get(s, 0)) for s in STATE_ORDER}


def sparklines(tiered: pd.DataFrame, keys, ref_date, days: int = SPARK_DAYS) -> pd.DataFrame:
    """디스크(행) × 날짜(열) 위험 점수. 데이터가 없는 날은 NaN."""
    end = pd.Timestamp(ref_date)
    dates = pd.date_range(end=end, periods=days)
    sub = tiered[tiered["drive_key"].isin(list(keys)) & (tiered["date"] >= dates[0]) & (tiered["date"] <= end)]
    pivot = sub.pivot_table(index="drive_key", columns="date", values="risk_score", aggfunc="last")
    return pivot.reindex(index=list(keys), columns=dates)


def normal_groups(fleet: pd.DataFrame, states: pd.DataFrame, ref_date, makers: list[str]) -> pd.DataFrame:
    """정상 디스크의 모델별 대수 = 기준일 모니터링 대수 - 그 모델의 경보 디스크 수."""
    ref = pd.Timestamp(ref_date)
    sub = fleet[fleet["manufacturer"].isin(makers) & (fleet["date"] <= ref)]
    cols = ["manufacturer", "model", "n_normal"]
    if sub.empty:
        return pd.DataFrame(columns=cols)
    latest = sub.groupby("manufacturer")["date"].transform("max")
    counts = sub[sub["date"] == latest].groupby(["manufacturer", "model"])["n_drives"].sum()
    alerts = states[states["state"].isin([STATE_HIGH, STATE_WATCH])].groupby(["manufacturer", "model"]).size()
    n_normal = (counts - alerts.reindex(counts.index, fill_value=0)).clip(lower=0)
    out = n_normal.rename("n_normal").reset_index()
    return out[out["n_normal"] > 0].sort_values(["manufacturer", "n_normal"], ascending=[True, False],
                                                 ignore_index=True)[cols]


@dataclass(frozen=True)
class MapLayout:
    tiles: pd.DataFrame   # 개별 타일로 그릴 디스크
    groups: pd.DataFrame  # 모델별 정상 묶음 타일 (소규모면 비어 있음)
    hidden: int           # 개별 타일 상한을 넘어 그리지 못한 디스크 수


def needs_grouping(states: pd.DataFrame, fleet_n: int, limit: int = INDIVIDUAL_LIMIT) -> bool:
    """정상 디스크를 모델별로 묶어야 하나.

    대수가 상한을 넘거나, 서빙 파일에 기준일 행이 있는 디스크가 모니터링 대수보다 적을 때
    (경보 디스크만 남긴 실제 서빙 파일) 묶는다. 그래야 정상 대수가 KPI의 모니터링 대수와 맞는다.
    """
    on_ref = int((states["state"] != STATE_MISSING).sum())
    return fleet_n > limit or on_ref < fleet_n


def map_layout(states: pd.DataFrame, fleet_n: int, groups: pd.DataFrame | None,
               limit: int = INDIVIDUAL_LIMIT, grouped: bool | None = None) -> MapLayout:
    """소규모(fleet_n <= limit)면 모든 디스크를 개별 타일로, 대규모면 경보·미수신만 개별 + 정상은 묶음."""
    empty = pd.DataFrame(columns=["manufacturer", "model", "n_normal"])
    if grouped is None:
        grouped = fleet_n > limit
    if not grouped:
        tiles, grp = states, empty
    else:
        tiles = states[states["state"] != STATE_NORMAL]
        grp = groups if groups is not None else empty
    return MapLayout(tiles=tiles.head(limit).reset_index(drop=True), groups=grp,
                     hidden=max(len(tiles) - limit, 0))


def select_demo_drives(scores: pd.DataFrame, n: int, thresholds: dict[str, tuple[float, float]],
                       seed: int = 0) -> pd.DataFrame:
    """시연용으로 디스크 n대를 골라 그 일별 행을 모두 남긴다.

    경보가 난 적 있는 디스크를 최대 n/4대(마지막 날 점수 높은 순) 고르고, 나머지는 정상 디스크에서 무작위로 채운다.
    """
    key = scores["manufacturer"] + "|" + scores["serial_number"]
    t1 = scores["manufacturer"].map({m: t[0] for m, t in thresholds.items()})
    per_drive = pd.DataFrame({"key": key, "alert": scores["risk_score"] >= t1, "date": scores["date"],
                              "score": scores["risk_score"]})
    ever = per_drive.groupby("key")["alert"].any()
    last_score = per_drive.sort_values("date").groupby("key")["score"].last()
    alerting = last_score[ever].sort_values(ascending=False).index.tolist()
    calm = sorted(ever[~ever].index)
    n_alert = min(len(alerting), max(1, n // 4))
    rng = np.random.default_rng(seed)
    n_calm = max(min(len(calm), n - n_alert), 0)
    picked = alerting[:n_alert]
    if n_calm:
        picked += list(rng.choice(calm, n_calm, replace=False))
    return scores[key.isin(picked)].reset_index(drop=True)



def relative_score(score: float, tier1: float, tier2: float) -> float:
    """위험 점수를 임계값 기준 높이로 바꾼다 (1티어 → 0.6, 2티어 → 0.8, 1 → 1).

    제조사마다 임계값 위치가 크게 달라서(HGST 0.98대, Toshiba 0.33) 원래 점수로 그리면 추이를 비교할 수 없다.
    """
    if score >= tier2:
        return 0.8 + 0.2 * (score - tier2) / max(1 - tier2, 1e-9)
    if score >= tier1:
        return 0.6 + 0.2 * (score - tier1) / max(tier2 - tier1, 1e-9)
    return 0.6 * score / max(tier1, 1e-9)
