"""보고가 들어올 때마다 위험 점수를 계산해 scores 테이블에 넣는다.

- daily: 디스크·날짜당 마지막 보고 1건 (모델 피처가 일 단위라서)
- scores: 디스크·날짜당 점수 1건. 대시보드는 이 테이블만 읽는다.
날짜는 재생 에이전트가 보낸 sim_date(Backblaze 기록 날짜)가 있으면 그것, 없으면 수집 시각의 한국 날짜.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone

from scoring.registry import Registry
from scoring.score import Score, score_history

KST = timezone(timedelta(hours=9))
# 기록은 자르지 않는다: _ever(한 번이라도 0 초과) 피처는 학습처럼 첫 기록부터 봐야 한다. 하루 1행이라 가볍다.
MAX_FUTURE_DAYS = 1       # sim_date가 오늘+1일보다 뒤면 잘못된 값으로 보고 수집 날짜를 쓴다
SMART_KEEP = ("smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw", "smart_9_raw")
RECORD_KEYS = ("model", "serial", "protocol", "rotation_rate", "media_kind", "smart_status")

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS daily (
        device_id TEXT NOT NULL, day TEXT NOT NULL, record_json TEXT NOT NULL,
        PRIMARY KEY (device_id, day))""",
    f"""CREATE TABLE IF NOT EXISTS scores (
        device_id TEXT NOT NULL, day TEXT NOT NULL, received_at TEXT NOT NULL,
        hostname TEXT, facility TEXT, source TEXT, grp TEXT, maker TEXT, model TEXT, serial TEXT,
        kind TEXT, risk_score REAL, tier1 REAL, tier2 REAL, reason TEXT, note TEXT,
        nvme_power_on_hours REAL, {", ".join(f"{c} REAL" for c in SMART_KEEP)},
        PRIMARY KEY (device_id, day))""",
]


def init_scores(conn: sqlite3.Connection) -> None:
    for sql in SCHEMA:
        conn.execute(sql)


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


def _history(conn: sqlite3.Connection, device_id: str, day: str) -> list[dict]:
    """그날까지의 전체 일별 기록 (늦게 온 과거 날짜 보고도 미래 기록 없이 그날 기준으로 계산)."""
    rows = conn.execute("SELECT day, record_json FROM daily WHERE device_id = ? AND day <= ? ORDER BY day",
                        (device_id, day)).fetchall()
    return [{**json.loads(row[1]), "day": row[0]} for row in rows]


def store_and_score(conn: sqlite3.Connection, registry: Registry, *, device_id: str, day: str, record: dict,
                    hostname: str, facility: str, source: str, received_at: str) -> Score:
    conn.execute("INSERT OR REPLACE INTO daily (device_id, day, record_json) VALUES (?, ?, ?)",
                 (device_id, day, json.dumps(compact_record(record), ensure_ascii=False)))
    score = score_history(_history(conn, device_id, day), registry)
    values = {
        "device_id": device_id, "day": day, "received_at": received_at, "hostname": hostname,
        "facility": facility, "source": source, "grp": score.group, "maker": score.maker,
        "model": record.get("model") or "", "serial": record.get("serial") or "", "kind": score.kind,
        "risk_score": score.risk_score, "tier1": score.tier1, "tier2": score.tier2,
        "reason": score.reason, "note": score.note, "nvme_power_on_hours": record.get("nvme_power_on_hours"),
        **{c: record.get(c) for c in SMART_KEEP},
    }
    cols = list(values)
    conn.execute(f"INSERT OR REPLACE INTO scores ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                 [values[c] for c in cols])
    return score
