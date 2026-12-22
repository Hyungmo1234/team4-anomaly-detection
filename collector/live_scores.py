"""보고가 들어올 때마다(에이전트 기본 15초) 위험 점수를 계산해 남긴다.

- readings: 보고 1건 = 1행. 15초 기록을 지우지 않고 모두 남긴다 (점수·등급·온도·SMART 요약 + 계산에 쓴 레코드).
- daily: 확정된 하루 기록. 그날의 마지막 보고가 날이 바뀐 뒤 올라간다 (다음 날 첫 보고 때, 서버 시작 때).
  모델 피처(_d7·_d30·_max30·_ever)는 학습 때처럼 일 단위라서 과거는 daily, 오늘은 방금 받은 보고로 계산한다.
- scores: 디스크·날짜당 가장 최근 점수 1건 (일 단위 화면용, 보고마다 덮어쓴다).
날짜는 재생 에이전트가 보낸 sim_date(Backblaze 기록 날짜)가 있으면 그것, 없으면 수집 시각의 한국 날짜.
"""

from __future__ import annotations

import json
from collections import OrderedDict
import sqlite3
from datetime import date, datetime, timedelta, timezone

from scoring import column_limits
from scoring.registry import Registry
from scoring.score import Score, score_history

KST = timezone(timedelta(hours=9))
MAX_FUTURE_DAYS = 1       # sim_date가 오늘+1일보다 뒤면 잘못된 값으로 보고 수집 날짜를 쓴다
SMART_KEEP = ("smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw", "smart_9_raw")
RECORD_KEYS = ("model", "serial", "protocol", "rotation_rate", "media_kind", "smart_status")

LEVEL_NORMAL, LEVEL_WATCH, LEVEL_HIGH = "정상", "주의", "위험"
LIMIT_COLUMNS = (("outside_n", "INTEGER"), ("outside_cols", "TEXT"), ("limits_json", "TEXT"))

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS daily (
        device_id TEXT NOT NULL, day TEXT NOT NULL, record_json TEXT NOT NULL, reading_id INTEGER,
        PRIMARY KEY (device_id, day))""",
    f"""CREATE TABLE IF NOT EXISTS readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT, device_id TEXT NOT NULL, day TEXT NOT NULL,
        received_at TEXT NOT NULL, collected_at TEXT, hostname TEXT, facility TEXT, source TEXT,
        grp TEXT, kind TEXT, risk_score REAL, tier1 REAL, tier2 REAL, level TEXT, reason TEXT,
        temperature REAL, {", ".join(f"{c} REAL" for c in SMART_KEEP)}, record_json TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS idx_readings_device ON readings(device_id, day, id)",
    "CREATE INDEX IF NOT EXISTS idx_readings_time ON readings(COALESCE(NULLIF(collected_at, ''), received_at))",
    f"""CREATE TABLE IF NOT EXISTS scores (
        device_id TEXT NOT NULL, day TEXT NOT NULL, received_at TEXT NOT NULL,
        hostname TEXT, facility TEXT, source TEXT, grp TEXT, maker TEXT, model TEXT, serial TEXT,
        kind TEXT, risk_score REAL, tier1 REAL, tier2 REAL, reason TEXT, note TEXT,
        nvme_power_on_hours REAL, {", ".join(f"{c} REAL" for c in SMART_KEEP)},
        outside_n INTEGER, outside_cols TEXT, limits_json TEXT,
        PRIMARY KEY (device_id, day))""",
]


def init_scores(conn: sqlite3.Connection) -> None:
    for sql in SCHEMA:
        conn.execute(sql)
    if "reading_id" not in {row[1] for row in conn.execute("PRAGMA table_info(daily)")}:   # 예전 DB
        conn.execute("ALTER TABLE daily ADD COLUMN reading_id INTEGER")
    have = {row[1] for row in conn.execute("PRAGMA table_info(scores)")}
    for col, kind in LIMIT_COLUMNS:   # 컬럼별 임계값 칸이 없던 예전 DB
        if col not in have:
            conn.execute(f"ALTER TABLE scores ADD COLUMN {col} {kind}")


def level_of(score: float, tier1: float, tier2: float) -> str:
    if score >= tier2:
        return LEVEL_HIGH
    return LEVEL_WATCH if score >= tier1 else LEVEL_NORMAL


def _valid_sim_date(sim_date: str) -> str | None:
    try:
        day = date.fromisoformat(sim_date.strip())
    except ValueError:
        return None
    limit = datetime.now(KST).date() + timedelta(days=MAX_FUTURE_DAYS)
    return day.isoformat() if day <= limit else None


def report_day(sim_date: str, collected_at: str) -> str:
    valid = _valid_sim_date(sim_date) if sim_date else None
    if valid:
        return valid
    try:
        moment = datetime.fromisoformat(collected_at.replace("Z", "+00:00"))
    except ValueError:
        moment = datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(KST).date().isoformat()


def compact_record(record: dict) -> dict:
    """점수 계산에 필요한 값만 남긴다 (raw_json 전체는 reports에 이미 있다)."""
    out = {k: record.get(k) for k in RECORD_KEYS}
    out.update({k: v for k, v in record.items() if k.startswith(("smart_", "nvme_")) and not isinstance(v, (list, dict))})
    out["attributes"] = [{"id": a["id"], "normalized": a.get("normalized"), "raw": a.get("raw")}
                         for a in (record.get("attributes") or {}).values()]
    return out


def finalize_days(conn: sqlite3.Connection, before_day: str, device_id: str | None = None) -> int:
    """before_day보다 앞선 날의 마지막 보고를 daily에 확정한다. 이미 같은 보고로 확정된 날은 건너뛴다.
    늦게 온 과거 날짜 보고가 있으면 그날을 다시 확정한다 (마지막 보고가 바뀌었으므로)."""
    where, args = ("AND device_id = ?", [before_day, device_id]) if device_id else ("", [before_day])
    rows = conn.execute(f"""
        SELECT r.device_id, r.day, r.id, r.record_json FROM readings r
        JOIN (SELECT device_id, day, MAX(id) AS id FROM readings WHERE day < ? {where}
              GROUP BY device_id, day) last ON r.id = last.id
        LEFT JOIN daily d ON d.device_id = r.device_id AND d.day = r.day
        WHERE d.reading_id IS NULL OR d.reading_id <> r.id""", args).fetchall()
    conn.executemany("INSERT OR REPLACE INTO daily (device_id, day, record_json, reading_id) VALUES (?, ?, ?, ?)",
                     [(row[0], row[1], row[3], row[2]) for row in rows])
    return len(rows)


def _history(conn: sqlite3.Connection, device_id: str, day: str) -> list[dict]:
    """그날 앞까지 확정된 일별 기록 전체 (_ever 피처는 첫 기록부터 봐야 해서 자르지 않는다. 하루 1행이라 가볍다)."""
    rows = conn.execute("SELECT day, record_json FROM daily WHERE device_id = ? AND day < ? ORDER BY day",
                        (device_id, day)).fetchall()
    return [{**json.loads(row[1]), "day": row[0]} for row in rows]


def _temperature(record: dict) -> float | None:
    value = record.get("nvme_temperature")
    return value if value is not None else record.get("smart_194_raw")


def store_and_score(conn: sqlite3.Connection, registry: Registry, *, device_id: str, day: str, record: dict,
                    hostname: str, facility: str, source: str, received_at: str, collected_at: str = "") -> Score:
    finalize_days(conn, day, device_id)
    compact = compact_record(record)
    history = _history(conn, device_id, day)
    score = _cached_score(registry, device_id, day, history, compact)
    common = {
        "device_id": device_id, "day": day, "received_at": received_at, "hostname": hostname,
        "facility": facility, "source": source, "grp": score.group, "kind": score.kind,
        "risk_score": score.risk_score, "tier1": score.tier1, "tier2": score.tier2, "reason": score.reason,
        **{c: record.get(c) for c in SMART_KEEP},
    }
    reading = {**common, "collected_at": collected_at, "temperature": _temperature(record),
               "level": level_of(score.risk_score, score.tier1, score.tier2),
               "record_json": json.dumps(compact, ensure_ascii=False)}
    daily_score = {**common, "maker": score.maker, "model": record.get("model") or "",
                   "serial": record.get("serial") or "", "note": score.note,
                   "nvme_power_on_hours": record.get("nvme_power_on_hours"),
                   **column_limits.summary(column_limits.check(compact, score.group))}
    _insert(conn, "INSERT INTO readings", reading)
    _insert(conn, "INSERT OR REPLACE INTO scores", daily_score)
    return score


SCORE_CACHE_SIZE = 4096
_score_cache: "OrderedDict[tuple, Score]" = OrderedDict()


def _cached_score(registry: Registry, device_id: str, day: str, history: list[dict], compact: dict) -> Score:
    """같은 디스크·같은 날·같은 이력·같은 레코드면 지난 점수를 그대로 쓴다.

    가상 HGST 장비처럼 15초마다 같은 값을 보내면 모델(피처 98개 + XGBoost)을 매번 다시 돌리지 않는다.
    무료 서버(CPU 0.1개)에서 보고가 밀려 502가 나던 원인.
    """
    last = json.dumps(history[-1], sort_keys=True, ensure_ascii=False, default=str) if history else ""
    key = (id(registry), device_id, day, len(history), last, json.dumps(compact, sort_keys=True, ensure_ascii=False, default=str))
    hit = _score_cache.get(key)
    if hit is not None:
        _score_cache.move_to_end(key)
        return hit
    score = score_history([*history, {**compact, "day": day}], registry)
    _score_cache[key] = score
    if len(_score_cache) > SCORE_CACHE_SIZE:
        _score_cache.popitem(last=False)
    return score


def _insert(conn: sqlite3.Connection, verb: str, values: dict) -> None:
    cols = list(values)
    conn.execute(f"{verb} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", [values[c] for c in cols])
