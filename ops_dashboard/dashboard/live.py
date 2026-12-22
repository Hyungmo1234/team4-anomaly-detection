"""실시간 모드: 수집 서버 DB(scores 테이블)를 화면 데이터 형식(scores·fleet·config)으로 바꾼다.

- 점수는 수집 서버가 보고마다 계산해 넣는다. 여기서는 읽기만 한다.
- 묶음(manufacturer 칸) = 모델 점수는 제조사 이름, 모델 대상이 아니면 '건강 점수'. 묶음마다 임계값이 따로다.
- 재생(Backblaze) 디스크는 기록 날짜(sim_date)가 과거라서, 재생 중인 마지막 날이 오늘이 되도록 날짜를 옮겨 보여 준다.
  DB의 원래 날짜는 그대로 두고, 화면의 note에 원래 날짜를 남긴다.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO / "data" / "fleet.sqlite"
KST = timezone(timedelta(hours=9))
LIVE_FLAG = "--live"


def live_requested(argv: list[str] | None = None) -> bool:
    argv = sys.argv if argv is None else argv
    return LIVE_FLAG in argv or os.environ.get("OPS_SOURCE", "").lower() == "live"


def db_path() -> Path:
    return Path(os.environ.get("FLEET_DB", str(DEFAULT_DB)))


def today_kst() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(KST).date())


def read_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        try:
            return pd.read_sql_query("SELECT * FROM scores", conn)
        except pd.errors.DatabaseError:   # 수집 서버가 아직 점수 테이블을 만들기 전
            return pd.DataFrame()


def to_frames(raw: pd.DataFrame, today: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DB 행 → (scores, fleet). scores는 data.REQUIRED_SCORE_COLS를 모두 갖는다."""
    if raw.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["date", "manufacturer", "model", "n_drives"])
    df = raw.copy()
    df["date"] = pd.to_datetime(df["day"], errors="coerce")
    df = df[df["date"].notna()]   # 날짜가 깨진 행 하나 때문에 화면 전체가 멈추지 않게
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["date", "manufacturer", "model", "n_drives"])
    replay = df["source"] == "replay"
    if replay.any():
        shift = today - df.loc[replay, "date"].max()
        df.loc[replay, "note"] = df.loc[replay, "note"] + " · 재생 기록일 " + df.loc[replay, "day"]
        df.loc[replay, "date"] = df.loc[replay, "date"] + shift
    df["manufacturer"] = df["grp"].astype(str)
    df["serial_number"] = df["serial"].where(df["serial"].fillna("").str.len() > 0, df["device_id"]).astype(str)
    df["model"] = df["model"].fillna("").replace("", "(모델명 없음)")
    df["smart_9_raw"] = df["smart_9_raw"].fillna(df["nvme_power_on_hours"])
    df["top_reason"] = df["reason"]
    df["risk_score"] = df["risk_score"].astype(float)
    keep = ["date", "manufacturer", "serial_number", "model", "risk_score", "smart_5_raw", "smart_187_raw",
            "smart_197_raw", "smart_198_raw", "smart_9_raw", "top_reason", "note", "kind", "source",
            "hostname", "received_at", "tier1", "tier2"]
    scores = df[keep].reset_index(drop=True)
    fleet = (scores.groupby(["date", "manufacturer", "model"])["serial_number"].nunique()
             .rename("n_drives").reset_index())
    return scores, fleet


def _registry_config() -> dict:
    with open(REPO / "scoring" / "models.json", encoding="utf-8") as f:
        return json.load(f)


def live_config(scores: pd.DataFrame, today: pd.Timestamp) -> dict:
    """화면 설정. 묶음별 임계값은 DB에 점수와 함께 저장된 값(가장 최근)을 쓴다."""
    reg = _registry_config()
    makers: dict[str, dict] = {}
    if not scores.empty:
        latest = scores.sort_values("received_at").groupby("manufacturer").tail(1)
        for row in latest.itertuples():
            cfg = reg["makers"].get(row.manufacturer, {})
            name = cfg.get("name") or "규칙 기반 건강 점수 (모델 아님)"
            makers[row.manufacturer] = {"status": "ready", "model_name": name, "tier1": float(row.tier1),
                                        "tier2": float(row.tier2), "metrics": cfg.get("metrics", {})}
    for maker, cfg in reg["makers"].items():
        if maker not in makers and cfg.get("status") != "ready":
            makers[maker] = {"status": "pending", "note": f"{cfg.get('note', '모델 준비 중')} → 규칙 건강 점수로 표시"}
    periods = sorted({c.get("test_period") for c in reg["makers"].values() if c.get("test_period")})
    return {"as_of": today.date().isoformat(), "test_period": " · ".join(periods) or "—", "manufacturers": makers}


def live_meta(scores: pd.DataFrame, path: Path) -> dict:
    meta = {"source": "live", "db": str(path), "n_real": 0, "n_replay": 0, "last_received": None}
    if scores.empty:
        return meta
    drives = scores.drop_duplicates(["manufacturer", "serial_number"])
    meta["n_real"] = int((drives["source"] == "real").sum())
    meta["n_replay"] = int((drives["source"] == "replay").sum())
    last = pd.to_datetime(scores["received_at"], utc=True).max()
    meta["last_received"] = last.tz_convert(KST).strftime("%m-%d %H:%M:%S")
    return meta
