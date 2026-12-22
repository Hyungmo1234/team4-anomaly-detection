"""실시간 모드: 수집 서버 DB(scores 테이블)를 화면 데이터 형식(scores·fleet·config)으로 바꾼다.

- 점수는 수집 서버가 보고마다 계산해 넣는다. 여기서는 읽기만 한다.
- 묶음(manufacturer 칸) = 모델 점수는 제조사 이름, 모델 대상이 아니면 '기타'. 묶음마다 임계값이 따로다.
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
OLD_GROUP_NAMES = {"건강 점수": "기타"}   # 예전 수집 서버가 저장한 묶음 이름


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


READING_COLS = ("received_at", "collected_at", "day", "risk_score", "tier1", "tier2", "level", "reason", "temperature",
                "smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw")


def _readings_frame(df: pd.DataFrame) -> pd.DataFrame:
    """15초 기록 행 → 화면용 (time = 한국 시각, 받은 순서)."""
    if df.empty:
        return pd.DataFrame(columns=[*READING_COLS, "time"])
    df = df.copy()
    measured = df["collected_at"] if "collected_at" in df.columns else df["received_at"]
    measured = measured.where(measured.fillna("").astype(str).str.len() > 0, df["received_at"])   # 측정 시각, 없으면 받은 시각
    df["time"] = pd.to_datetime(measured, utc=True, errors="coerce").dt.tz_convert(KST).dt.tz_localize(None)
    return df[df["time"].notna()].drop(columns="id", errors="ignore").reset_index(drop=True)


def _since_utc(since: pd.Timestamp) -> str:
    return since.tz_localize(KST).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def read_readings(path: Path, device_id: str, since: pd.Timestamp | None = None, limit: int = 20_000) -> pd.DataFrame:
    """한 디스크의 15초 기록 (오래된 것부터). since(한국 시각)가 있으면 그 뒤만. 표가 없으면 빈 표."""
    if not path.exists():
        return _readings_frame(pd.DataFrame())
    sql = f"SELECT id, {', '.join(READING_COLS)} FROM readings WHERE device_id = ?"
    args: list = [device_id]
    if since is not None:
        sql += " AND COALESCE(NULLIF(collected_at, ''), received_at) >= ?"
        args.append(_since_utc(since))
    sql = f"SELECT * FROM ({sql} ORDER BY id DESC LIMIT ?) ORDER BY id"   # 받은 순서 (같은 초 안에서도)
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        try:
            df = pd.read_sql_query(sql, conn, params=[*args, limit])
        except pd.errors.DatabaseError:   # 예전 수집 서버라 readings 표가 없음
            return _readings_frame(pd.DataFrame())
    return _readings_frame(df)


def read_fleet_readings(path: Path, device_ids: list[str], since: pd.Timestamp,
                        limit: int = 200_000) -> pd.DataFrame:
    """여러 디스크의 15초 기록을 한 번에 (device_id 칸 포함). since(한국 시각) 뒤만."""
    if not path.exists() or not device_ids:
        return _readings_frame(pd.DataFrame())
    marks = ", ".join("?" * len(device_ids))
    sql = (f"SELECT * FROM (SELECT id, device_id, {', '.join(READING_COLS)} FROM readings "
           f"WHERE device_id IN ({marks}) AND COALESCE(NULLIF(collected_at, ''), received_at) >= ? "
           "ORDER BY id DESC LIMIT ?) ORDER BY id")
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        try:
            df = pd.read_sql_query(sql, conn, params=[*device_ids, _since_utc(since), limit])
        except pd.errors.DatabaseError:
            return _readings_frame(pd.DataFrame())
    return _readings_frame(df)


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
    df["manufacturer"] = df["grp"].astype(str).replace(OLD_GROUP_NAMES)
    df["serial_number"] = df["serial"].where(df["serial"].fillna("").str.len() > 0, df["device_id"]).astype(str)
    df["model"] = df["model"].fillna("").replace("", "(모델명 없음)")
    df["smart_9_raw"] = df["smart_9_raw"].fillna(df["nvme_power_on_hours"])
    df["top_reason"] = df["reason"]
    df["risk_score"] = df["risk_score"].astype(float)
    keep = ["date", "manufacturer", "serial_number", "model", "risk_score", "smart_5_raw", "smart_187_raw",
            "smart_197_raw", "smart_198_raw", "smart_9_raw", "top_reason", "note", "kind", "source",
            "hostname", "received_at", "tier1", "tier2", "device_id"]
    keep += [c for c in ("outside_n", "outside_cols", "limits_json") if c in df.columns]   # 컬럼별 임계 이탈 (새 서버)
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
            name = cfg.get("name") or "규칙 기반 점수 (모델 아님)"
            makers[row.manufacturer] = {"status": "ready", "model_name": name, "tier1": float(row.tier1),
                                        "tier2": float(row.tier2), "metrics": cfg.get("metrics", {})}
    for maker, cfg in reg["makers"].items():
        if maker not in makers and cfg.get("status") != "ready":
            makers[maker] = {"status": "pending", "note": f"{cfg.get('note', '모델 준비 중')} → 규칙 기반 점수로 표시"}
    periods = sorted({c.get("test_period") for c in reg["makers"].values() if c.get("test_period")})
    return {"as_of": today.date().isoformat(), "test_period": " · ".join(periods) or "—", "manufacturers": makers}


def live_meta(scores: pd.DataFrame, path: Path) -> dict:
    meta = {"source": "live", "db": str(path), "n_real": 0, "n_replay": 0, "n_sim": 0,
            "last_received": None}
    if scores.empty:
        return meta
    drives = scores.drop_duplicates(["manufacturer", "serial_number"])
    meta["n_real"] = int((drives["source"] == "real").sum())
    meta["n_replay"] = int((drives["source"] == "replay").sum())
    meta["n_sim"] = int((drives["source"] == "sim").sum())
    last = pd.to_datetime(scores["received_at"], utc=True).max()
    meta["last_received"] = last.tz_convert(KST).strftime("%m-%d %H:%M:%S")
    return meta


# ---------------------------------------------------------------- 원격 수집 서버 (Render 등)
# COLLECTOR_URL(환경 변수 또는 Streamlit secrets)이 있으면 원격 수집 서버의 GET /scores 를 읽어
# Streamlit Cloud에서는 둘 다 없으면 아래 기본 주소(Render 수집 서버)를 쓴다. COLLECTOR_URL=off 로 끌 수 있다.
# 위 실시간 변환(to_frames·live_config·live_meta)을 그대로 쓴다.
# 설정이 없거나, 서버가 잠들어 있거나(무료 플랜 콜드스타트), 오류·빈 응답이면 None을 돌려주고
# 화면은 예외 없이 기존 파일(시연) 데이터로 돌아간다.

import time
import urllib.error
import urllib.request

REMOTE_TIMEOUT = 5.0          # 초. 콜드스타트(수십 초)를 기다리지 않고 시연 데이터로 넘어간다
REMOTE_RETRY_SECONDS = 60.0   # 실패한 뒤 이 시간 동안은 다시 부르지 않는다 (화면이 매번 타임아웃만큼 느려지지 않게)
_remote_cache: dict = {"url": None, "at": 0.0, "raw": None, "failed_at": None}


def _secret(name: str) -> str:
    try:
        import streamlit as st

        value = st.secrets.get(name, "")
    except Exception:   # secrets.toml 이 없거나 streamlit 밖에서 부를 때
        return ""
    return str(value).strip() if value else ""


# Streamlit Cloud 기본 원격 수집 서버 (Render, 비밀 값이 아니라서 코드에 둔다 → Secrets 설정 없이 연결)
DEFAULT_COLLECTOR_URL = "https://team4-smart-collector.onrender.com"
COLLECTOR_OFF = {"off", "0", "false", "no", "none"}   # COLLECTOR_URL=off 처럼 주면 원격 연결을 끈다


def _on_streamlit_cloud() -> bool:
    try:
        from dashboard import autocollect as AC   # 클라우드 판별은 자동 수집과 같은 기준을 쓴다

        return AC.on_streamlit_cloud()
    except Exception:
        return False


def collector_url(env: dict | None = None) -> str:
    """원격 수집 서버 주소.

    환경 변수 COLLECTOR_URL → st.secrets["COLLECTOR_URL"] → Streamlit Cloud면 DEFAULT_COLLECTOR_URL → ""(원격 사용 안 함).
    환경 변수나 secrets에 off/0/false/no/none을 주면 기본 주소도 쓰지 않는다. 로컬에서는 예전처럼 설정이 없으면 "".
    """
    env = os.environ if env is None else env
    from_env = str(env.get("COLLECTOR_URL", "") or "").strip()
    if from_env.lower() in COLLECTOR_OFF:
        return ""
    url = from_env or _secret("COLLECTOR_URL")
    if url.lower() in COLLECTOR_OFF:
        return ""
    if not url and _on_streamlit_cloud():
        url = DEFAULT_COLLECTOR_URL
    if not url.lower().startswith(("http://", "https://")):
        return ""
    return url.rstrip("/")


def fetch_remote_scores(url: str, timeout: float = REMOTE_TIMEOUT) -> pd.DataFrame | None:
    """GET {url}/scores → DataFrame. 실패하면 None, 보고가 없으면 빈 DataFrame."""
    try:
        req = urllib.request.Request(url.rstrip("/") + "/scores", headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("scores") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return None
        return pd.DataFrame(rows)
    except Exception:
        return None


def remote_scores(url: str, now: float | None = None) -> pd.DataFrame | None:
    """원격 점수. 성공하면 마지막 성공 결과를 기억하고, 실패하면 마지막 성공 결과(없으면 None)를 준다."""
    now = time.monotonic() if now is None else now
    c = _remote_cache
    if c["url"] != url:
        c.update(url=url, at=0.0, raw=None, failed_at=None)
    if c["failed_at"] is not None and now - c["failed_at"] < REMOTE_RETRY_SECONDS:
        return c["raw"]
    if c["raw"] is not None and now - c["at"] < 5.0:   # 같은 순간의 여러 호출은 한 번만
        return c["raw"]
    raw = fetch_remote_scores(url)
    if raw is None:
        c["failed_at"] = now
        return c["raw"]
    c.update(at=now, raw=raw, failed_at=None)
    return raw


def remote_frames(url: str, today: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict] | None:
    """원격 점수 → (tiered 전 scores, fleet, config, meta). 못 쓰거나 비었으면 None (→ 시연 데이터)."""
    try:
        raw = remote_scores(url)
        if raw is None or raw.empty:
            return None
        scores, fleet = to_frames(raw, today)
        if scores.empty:
            return None
        meta = live_meta(scores, Path(url))
        meta["db"] = url
        meta["remote"] = True
        return scores, fleet, live_config(scores, today), meta
    except Exception:
        return None


REMOTE_READINGS_MAX = 20_000


def fetch_remote_readings(url: str, device_id: str, since: pd.Timestamp | None = None,
                          limit: int = REMOTE_READINGS_MAX, timeout: float = REMOTE_TIMEOUT) -> pd.DataFrame:
    """원격 수집 서버의 GET /readings/{device_id}. 실패하거나 예전 서버(엔드포인트 없음)면 빈 표."""
    from urllib.parse import quote

    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/readings/{quote(device_id, safe='')}?limit={int(limit)}",
                                     headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            rows = json.loads(resp.read().decode("utf-8")).get("readings") or []
    except Exception:
        return _readings_frame(pd.DataFrame())
    df = pd.DataFrame(rows)
    if df.empty or "received_at" not in df.columns:
        return _readings_frame(pd.DataFrame())
    if since is not None:
        at = df["collected_at"] if "collected_at" in df.columns else df["received_at"]
        at = at.where(at.fillna("").astype(str).str.len() > 0, df["received_at"])
        df = df[at.astype(str) >= _since_utc(since)]
    return _readings_frame(df.sort_values("id") if "id" in df.columns else df)


def fetch_remote_minutes(url: str, hours: float, timeout: float = REMOTE_TIMEOUT) -> pd.DataFrame | None:
    """원격 수집 서버의 GET /minutes (모든 디스크 1분 단위 기록을 한 번에).
    예전 서버(엔드포인트 없음)면 None → 디스크마다 /readings 로 받는다. 그 밖의 실패는 빈 표."""
    return _fetch_all(f"{url.rstrip('/')}/minutes?hours={hours:g}", timeout)


def fetch_remote_recent(url: str, minutes: float, timeout: float = REMOTE_TIMEOUT) -> pd.DataFrame | None:
    """원격 수집 서버의 GET /recent (모든 디스크의 최근 15초 기록). 예전 서버면 None."""
    return _fetch_all(f"{url.rstrip('/')}/recent?minutes={minutes:g}", timeout)


def _fetch_all(full_url: str, timeout: float) -> pd.DataFrame | None:
    try:
        req = urllib.request.Request(full_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            rows = json.loads(resp.read().decode("utf-8")).get("readings")
    except urllib.error.HTTPError as exc:
        return None if exc.code == 404 else _empty_minutes()   # 404 = 예전 서버, 그 밖의 오류(502 등)는 부하를 더 주지 않게
    except Exception:
        return _empty_minutes()
    if rows is None:
        return None
    df = pd.DataFrame(rows)
    if df.empty or "received_at" not in df.columns:
        return _empty_minutes()
    df = df.sort_values("id") if "id" in df.columns else df
    return _readings_frame(df)


def _empty_minutes() -> pd.DataFrame:
    return _readings_frame(pd.DataFrame()).assign(device_id=pd.Series(dtype=str))
