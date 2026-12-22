"""실시간 모드의 1분 단위 그래프 데이터.

수집 서버의 15초 기록(readings)을 1분씩 묶는다 (그 분의 마지막 보고).
일별 기록(daily)은 그대로 두고, 화면의 추이·분포 그래프만 1분 단위로 그린다.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from dashboard import data as D
from dashboard import live as L

WINDOW = pd.Timedelta(hours=1)     # 1분 그래프가 보여 주는 기간
SPARK_MINUTES = 15                 # 디스크 지도 타일 안의 작은 선 (1분 단위로 그릴 때)
RECENT_MINUTES = 10                # 칸 안의 실시간 추이선: 최근 10분 15초 기록 그대로 (40점)
RECENT_CACHE_SECONDS = 4.0
_recent_cache: dict = {"key": None, "at": 0.0, "df": None}
REPORT_SECONDS = 15
REMOTE_WORKERS = 8
MINUTE_COLS = ["date", "risk_score", *D.SMART_COLS]
CACHE_SECONDS = 10.0               # 원격: 화면을 다시 그릴 때마다 디스크 수만큼 부르지 않게
_cache: dict = {"key": None, "at": 0.0, "df": None}


def is_live(ctx) -> bool:
    return ctx.meta.get("source") == "live"


def now_kst() -> pd.Timestamp:
    return pd.Timestamp.now(tz=L.KST).tz_localize(None).floor("min")


def to_minutes(readings: pd.DataFrame) -> pd.DataFrame:
    """15초 기록 → 1분 행 (그 분의 마지막 보고). date = 분 시각."""
    if readings.empty:
        return pd.DataFrame(columns=["device_id", *MINUTE_COLS])
    df = readings.assign(date=readings["time"].dt.floor("min"))
    if "device_id" not in df.columns:
        df = df.assign(device_id="")
    cols = [c for c in ["device_id", *MINUTE_COLS] if c in df.columns]
    out = df[cols].groupby(["device_id", "date"], as_index=False).last()
    out["risk_score"] = out["risk_score"].astype(float)
    return out


def add_tiers(minutes: pd.DataFrame, tier1: float | pd.Series, tier2: float | pd.Series) -> pd.DataFrame:
    score = minutes["risk_score"].to_numpy(dtype=float)
    t1 = np.asarray(tier1, dtype=float)
    t2 = np.asarray(tier2, dtype=float)
    tier = np.where(score >= t2, D.TIER_HIGH, np.where(score >= t1, D.TIER_WATCH, D.TIER_NONE))
    return minutes.assign(tier=tier.astype("int8"), tier1_thr=t1, tier2_thr=t2)


# ---------------------------------------------------------------- 읽기

def _device_ids(ctx) -> pd.DataFrame:
    """디스크마다 마지막 device_id와 묶음·임계값."""
    t = ctx.tiered
    if "device_id" not in t.columns:
        return pd.DataFrame(columns=["drive_key", "device_id", "manufacturer", "tier1_thr", "tier2_thr"])
    last = t.dropna(subset=["device_id"]).sort_values("date").groupby("drive_key").tail(1)
    return last[["drive_key", "device_id", "manufacturer", "tier1_thr", "tier2_thr"]].reset_index(drop=True)


def _remote_one(url: str, device_id: str, since: pd.Timestamp, limit: int) -> pd.DataFrame:
    df = L.fetch_remote_readings(url, device_id, since, limit)
    return df.assign(device_id=device_id)


def read_window(ctx, device_ids: list[str], since: pd.Timestamp) -> pd.DataFrame:
    """since(한국 시각) 뒤 15초 기록. 원격이면 디스크마다 병렬로 받는다."""
    if not device_ids:
        return L._readings_frame(pd.DataFrame())
    if not ctx.meta.get("remote"):
        return L.read_fleet_readings(L.db_path(), device_ids, since)
    url = ctx.meta["db"]
    key = (url, tuple(device_ids), since)
    if _cache["key"] == key and time.monotonic() - _cache["at"] < CACHE_SECONDS:
        return _cache["df"]
    hours = max((now_kst() - since) / pd.Timedelta(hours=1), 1 / 60)
    df = L.fetch_remote_minutes(url, hours)
    if df is None:   # 예전 서버: 디스크마다 받는다
        df = _remote_each(url, device_ids, since)
    else:
        df = df[df["device_id"].isin(device_ids)] if "device_id" in df.columns else df
    if df.empty and _cache["df"] is not None and _cache["key"] and _cache["key"][0] == url:
        return _cache["df"]   # 서버가 잠깐 응답하지 않으면 마지막으로 받은 그래프를 그대로 둔다
    _cache.update(key=key, at=time.monotonic(), df=df)
    return df


def _remote_each(url: str, device_ids: list[str], since: pd.Timestamp) -> pd.DataFrame:
    limit = int((now_kst() - since) / pd.Timedelta(seconds=REPORT_SECONDS)) + 60
    limit = min(max(limit, 60), L.REMOTE_READINGS_MAX)
    with ThreadPoolExecutor(max_workers=REMOTE_WORKERS) as pool:
        parts = list(pool.map(lambda d: _remote_one(url, d, since, limit), device_ids))
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts, ignore_index=True) if parts else L._readings_frame(pd.DataFrame())


def fleet_minutes(ctx, window: pd.Timedelta = WINDOW) -> pd.DataFrame:
    """모든 디스크의 1분 행: drive_key·manufacturer·date·risk_score·tier·SMART."""
    ids = _device_ids(ctx)
    since = now_kst() - window
    minutes = to_minutes(read_window(ctx, ids["device_id"].tolist(), since))
    if minutes.empty:
        return pd.DataFrame(columns=["drive_key", "manufacturer", *MINUTE_COLS, "tier"])
    merged = minutes.merge(ids, on="device_id", how="inner")
    return add_tiers(merged, merged["tier1_thr"], merged["tier2_thr"])


def drive_minutes(fleet: pd.DataFrame, drive_key: str) -> pd.DataFrame:
    return fleet[fleet["drive_key"] == drive_key].sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- 그래프용 집계

def alert_counts(fleet: pd.DataFrame, maker: str = D.ALL, tier_filter: str = D.ALL,
                 window: pd.Timedelta = WINDOW) -> pd.DataFrame:
    """분마다 티어별 경보 대수. 경보가 없는 분도 0으로 채운다."""
    end = now_kst()
    sub = fleet if maker == D.ALL else fleet[fleet["manufacturer"] == maker]
    tiers = list(D.TIER_FILTERS[tier_filter])
    hits = sub[sub["tier"].isin(tiers)]
    counts = hits.groupby(["date", "tier"]).size().rename("count")
    full = pd.MultiIndex.from_product([pd.date_range(end - window, end, freq="min"), tiers], names=["date", "tier"])
    return counts.reindex(full, fill_value=0).reset_index()


def sparklines(fleet: pd.DataFrame, keys, minutes: int = SPARK_MINUTES) -> pd.DataFrame:
    """디스크(행) × 분(열) 위험 점수. 보고가 없는 분은 NaN."""
    cols = pd.date_range(end=now_kst(), periods=minutes, freq="min")
    sub = fleet[fleet["drive_key"].isin(list(keys)) & (fleet["date"] >= cols[0])]
    pivot = sub.pivot_table(index="drive_key", columns="date", values="risk_score", aggfunc="last")
    return pivot.reindex(index=list(keys), columns=cols)


# ---------------------------------------------------------------- 칸 안의 실시간 추이선 (15초 기록 그대로)

def now_slot() -> pd.Timestamp:
    return pd.Timestamp.now(tz=L.KST).tz_localize(None).floor(f"{REPORT_SECONDS}s")


def recent_readings(ctx, minutes: float = RECENT_MINUTES) -> pd.DataFrame | None:
    """모든 디스크의 최근 15초 기록 (device_id 포함). 원격 서버가 예전 버전이면 None."""
    since = pd.Timestamp.now(tz=L.KST).tz_localize(None) - pd.Timedelta(minutes=minutes)
    if not ctx.meta.get("remote"):
        ids = _device_ids(ctx)["device_id"].tolist()
        return L.read_fleet_readings(L.db_path(), ids, since)
    url = ctx.meta["db"]
    c = _recent_cache
    if c["key"] == (url, minutes) and time.monotonic() - c["at"] < RECENT_CACHE_SECONDS:
        return c["df"]
    df = L.fetch_remote_recent(url, minutes)
    if df is not None and df.empty and c["df"] is not None and c["key"] == (url, minutes):
        return c["df"]   # 서버가 잠깐 응답하지 않으면 마지막 선을 그대로
    c.update(key=(url, minutes), at=time.monotonic(), df=df)
    return df


def live_sparklines(ctx, recent: pd.DataFrame, keys, minutes: float = RECENT_MINUTES) -> pd.DataFrame:
    """디스크(행) × 15초 칸(열) 위험 점수. 보고가 없는 칸은 NaN. 마지막 칸 = 지금."""
    n = int(minutes * 60 / REPORT_SECONDS)
    cols = pd.date_range(end=now_slot(), periods=n, freq=f"{REPORT_SECONDS}s")
    keys = list(keys)
    if recent is None or recent.empty or "device_id" not in recent.columns:
        return pd.DataFrame(index=keys, columns=cols, dtype=float)
    ids = _device_ids(ctx)[["device_id", "drive_key"]]
    df = recent.merge(ids, on="device_id", how="inner")
    df = df.assign(slot=df["time"].dt.floor(f"{REPORT_SECONDS}s"))
    df = df[df["slot"] >= cols[0]]
    pivot = df.pivot_table(index="drive_key", columns="slot", values="risk_score", aggfunc="last")
    return pivot.reindex(index=keys, columns=cols)
