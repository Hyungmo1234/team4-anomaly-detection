"""SMART 보고를 SQLite에 쌓습니다. 0.0.0.0:8000 이 기본입니다."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT))
from parse_smart import RAW_IDS, normalize_smartctl  # noqa: E402

from collector.live_scores import KST, finalize_days, init_scores, report_day, store_and_score  # noqa: E402
from scoring.registry import Registry, load_registry  # noqa: E402

logger = logging.getLogger("collector")
READINGS_LIMIT = 240      # 15초 × 240 = 1시간
READINGS_MAX = 20_000
MINUTES_MAX_HOURS = 24
RECENT_MAX_MINUTES = 60
# 화면용 기록 칸 (계산에 쓴 레코드 record_json 같은 큰 칸은 빼고 읽는다)
READING_FIELDS = ("id", "device_id", "day", "received_at", "collected_at", "risk_score", "tier1", "tier2", "level",
                  "reason", "temperature", "smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw")

RAW_COLUMNS = [f"smart_{attr_id}_raw" for attr_id in RAW_IDS]
NVME_COLUMNS = [
    "nvme_available_spare",
    "nvme_available_spare_threshold",
    "nvme_percentage_used",
    "nvme_media_errors",
    "nvme_temperature",
    "nvme_power_on_hours",
    "nvme_unsafe_shutdowns",
    "nvme_critical_warning",
]
REAL_EXTRA = [
    "capacity_bytes",
    "rotation_rate",
    "error_log_count",
    "self_test_count",
    "host_uptime_sec",
    "nvme_warning_temp_time",
    "nvme_critical_comp_time",
    "nvme_data_units_read",
    "nvme_data_units_written",
    "nvme_data_read_tb",
    "nvme_data_written_tb",
    "nvme_host_reads",
    "nvme_host_writes",
    "nvme_controller_busy_time",
    "nvme_power_cycles",
]
TEXT_EXTRA = [
    "firmware",
    "interface",
    "form_factor",
    "media_kind",
    "smart_status",
    "smartctl_version",
    "attributes_json",
    "host_json",
    "nvme_temperature_sensors",
    "agent_version",
    "sim_date",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    columns = [
        "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "received_at TEXT NOT NULL",
        "collected_at TEXT",
        "hostname TEXT NOT NULL",
        "facility TEXT",
        "device_id TEXT NOT NULL",
        "device TEXT",
        "protocol TEXT",
        "model TEXT",
        "serial TEXT",
        *[f"{name} REAL" for name in RAW_COLUMNS + NVME_COLUMNS + REAL_EXTRA],
        *[f"{name} TEXT" for name in TEXT_EXTRA],
        "raw_json TEXT NOT NULL",
    ]
    conn.execute(f"CREATE TABLE IF NOT EXISTS reports ({', '.join(columns)})")
    have = {row[1] for row in conn.execute("PRAGMA table_info(reports)")}
    for name in REAL_EXTRA:
        if name not in have:
            conn.execute(f"ALTER TABLE reports ADD COLUMN {name} REAL")
    for name in TEXT_EXTRA:
        if name not in have:
            conn.execute(f"ALTER TABLE reports ADD COLUMN {name} TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_device ON reports(device_id, id)")
    init_scores(conn)
    conn.commit()


def device_identity(hostname: str, record: dict) -> str:
    serial = (record.get("serial") or "").strip()
    device = (record.get("device") or "").strip()
    key = serial or device or "unknown"
    return f"{hostname}|{key}"


def _loads(text: str | None, fallback):
    if not text:
        return fallback
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return fallback
    return parsed


def insert_report(conn: sqlite3.Connection, hostname: str, facility: str, collected_at: str, record: dict, raw: dict,
                  host: dict | None = None, sim_date: str = "") -> str:
    host = host or {}
    device_id = device_identity(hostname, record)
    attributes = list((record.get("attributes") or {}).values())
    values = {
        "received_at": utc_now(),
        "collected_at": collected_at,
        "hostname": hostname,
        "facility": facility,
        "device_id": device_id,
        "device": record.get("device") or "",
        "protocol": record.get("protocol") or "unknown",
        "model": record.get("model") or "",
        "serial": record.get("serial") or "",
        "raw_json": json.dumps(raw, ensure_ascii=False),
        "firmware": record.get("firmware") or "",
        "interface": record.get("interface") or "",
        "form_factor": record.get("form_factor") or "",
        "media_kind": record.get("media_kind") or "",
        "smart_status": record.get("smart_status") or "",
        "smartctl_version": record.get("smartctl_version") or "",
        "attributes_json": json.dumps(attributes, ensure_ascii=False),
        "host_json": json.dumps(host, ensure_ascii=False),
        "nvme_temperature_sensors": json.dumps(record.get("nvme_temperature_sensors") or [], ensure_ascii=False),
        "agent_version": str(host.get("agent_version") or ""),
        "capacity_bytes": record.get("capacity_bytes"),
        "rotation_rate": record.get("rotation_rate"),
        "error_log_count": record.get("error_log_count"),
        "self_test_count": record.get("self_test_count"),
        "host_uptime_sec": host.get("uptime_sec"),
        "sim_date": sim_date,
    }
    for name in RAW_COLUMNS + NVME_COLUMNS + [item for item in REAL_EXTRA if item not in values]:
        values[name] = record.get(name)
    columns = list(values)
    placeholders = ",".join("?" for _ in columns)
    conn.execute(
        f"INSERT INTO reports ({','.join(columns)}) VALUES ({placeholders})",
        [values[name] for name in columns],
    )
    return device_id


def public_row(row: sqlite3.Row, include_raw: bool = False) -> dict:
    item = {
        "device_id": row["device_id"],
        "hostname": row["hostname"],
        "facility": row["facility"],
        "device": row["device"],
        "protocol": row["protocol"],
        "model": row["model"],
        "serial": row["serial"],
        "collected_at": row["collected_at"],
        "received_at": row["received_at"],
    }
    for name in RAW_COLUMNS + NVME_COLUMNS + REAL_EXTRA + TEXT_EXTRA:
        if name in ("attributes_json", "host_json", "nvme_temperature_sensors"):
            continue
        item[name] = row[name]
    item["attributes"] = _loads(row["attributes_json"], [])
    item["host"] = _loads(row["host_json"], {})
    item["nvme_temperature_sensors"] = _loads(row["nvme_temperature_sensors"], [])
    if include_raw:
        item["raw_json"] = json.loads(row["raw_json"])
    return item


SIM_AGENT_PREFIX = "fake-"   # agent/fake_fleet.py (시연용 가상 장비)


def report_source(sim_date: str, host: dict) -> str:
    """replay = Backblaze 재생(sim_date), sim = 시연용 가상 장비, real = 실제 PC."""
    if sim_date:
        return "replay"
    return "sim" if str(host.get("agent_version") or "").startswith(SIM_AGENT_PREFIX) else "real"


def default_db_path() -> str:
    return os.environ.get("FLEET_DB", str(ROOT / "data" / "fleet.sqlite"))


def create_app(db_path: str | None = None, registry: Registry | None = None) -> FastAPI:
    path = db_path or default_db_path()
    app = FastAPI(title="HDD SMART collector")
    # 브라우저·다른 출처에서 조회(GET)할 수 있게 연다. 대시보드(Streamlit)는 서버에서 직접 부르므로 CORS와 무관하다.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
    app.state.db_path = path
    app.state.registry = registry

    def get_registry() -> Registry:
        if app.state.registry is None:
            app.state.registry = load_registry()
        return app.state.registry
    with connect(path) as conn:
        init_db(conn)
        finalize_days(conn, datetime.now(KST).date().isoformat())   # 서버가 꺼져 있는 동안 지난 날을 확정
        conn.commit()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "ok": True, "db_path": path}

    @app.post("/report")
    def report(body: dict) -> dict:
        hostname = str(body.get("hostname") or "").strip()
        if not hostname:
            raise HTTPException(status_code=400, detail="hostname이 필요합니다.")
        devices = body.get("devices")
        if not isinstance(devices, list):
            raise HTTPException(status_code=400, detail="devices 배열이 필요합니다.")
        facility = str(body.get("facility") or "")
        collected_at = str(body.get("collected_at") or utc_now())
        host = body.get("host") if isinstance(body.get("host"), dict) else {}
        if body.get("agent_version"):
            host = dict(host)
            host.setdefault("agent_version", str(body.get("agent_version")))
        day = report_day(str(body.get("sim_date") or ""), collected_at)
        sim_date = day if body.get("sim_date") and day == str(body.get("sim_date")).strip() else ""
        stored, scored, score_errors = [], [], []
        with connect(path) as conn:
            init_db(conn)
            parsed = []
            for device in devices:
                if not isinstance(device, dict):
                    continue
                try:
                    record = normalize_smartctl(device)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                parsed.append((record, device))
            if not parsed:
                heartbeat = {
                    "device": "",
                    "protocol": "agent",
                    "model": "",
                    "serial": "__agent__",
                    "attributes": {},
                }
                stored.append(insert_report(conn, hostname, facility, collected_at, heartbeat, {}, host))
            for record, device in parsed:
                device_id = insert_report(conn, hostname, facility, collected_at, record, device, host, sim_date)
                stored.append(device_id)
                try:
                    score = store_and_score(conn, get_registry(), device_id=device_id, day=day, record=record,
                                            hostname=hostname, facility=facility,
                                            source=report_source(sim_date, host), received_at=utc_now(),
                                            collected_at=collected_at)
                except Exception as exc:  # 점수 실패가 보고 저장을 막지 않게 한다. 원인은 로그와 응답에 남긴다.
                    logger.exception("점수 계산 실패: %s", device_id)
                    score_errors.append({"device_id": device_id, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                scored.append({"device_id": device_id, "day": day, "kind": score.kind, "group": score.group,
                               "risk_score": score.risk_score})
            conn.commit()
        return {"stored": len(stored), "device_ids": stored, "scores": scored, "score_errors": score_errors}

    @app.get("/scores")
    def scores() -> dict:
        with connect(path) as conn:
            init_db(conn)
            rows = conn.execute(
                """
                SELECT s.* FROM scores s
                JOIN (SELECT device_id, MAX(day) AS day FROM scores GROUP BY device_id) latest
                  ON s.device_id = latest.device_id AND s.day = latest.day
                ORDER BY s.grp, s.hostname, s.device_id
                """
            ).fetchall()
        return {"scores": [dict(row) for row in rows]}

    @app.get("/readings/{device_id:path}")
    def readings(device_id: str, limit: int = READINGS_LIMIT) -> dict:
        """15초 기록 (최근 limit건, 오래된 것부터). 계산에 쓴 레코드(record_json)는 빼고 돌려준다."""
        limit = max(1, min(limit, READINGS_MAX))
        with connect(path) as conn:
            init_db(conn)
            cols = ", ".join(READING_FIELDS)
            rows = conn.execute(
                f"SELECT * FROM (SELECT {cols} FROM readings WHERE device_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id",
                (device_id, limit),
            ).fetchall()
        return {"device_id": device_id, "readings": [dict(row) for row in rows]}

    @app.get("/minutes")
    def minutes(hours: float = 1.0) -> dict:
        """모든 디스크의 1분 단위 기록: 최근 hours시간, 디스크·분마다 그 분의 마지막 보고 한 건 (그래프용)."""
        hours = max(1 / 60, min(hours, MINUTES_MAX_HOURS))
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        cols = ", ".join(f"r.{c}" for c in READING_FIELDS)
        with connect(path) as conn:
            init_db(conn)
            rows = conn.execute(
                f"""
                SELECT {cols} FROM readings r
                JOIN (SELECT MAX(id) AS id FROM readings
                      WHERE COALESCE(NULLIF(collected_at, ''), received_at) >= ?
                      GROUP BY device_id, substr(COALESCE(NULLIF(collected_at, ''), received_at), 1, 16)) last
                  ON r.id = last.id
                ORDER BY r.id
                """,
                (since,),
            ).fetchall()
        return {"since": since, "readings": [dict(row) for row in rows]}

    @app.get("/recent")
    def recent(minutes: float = 10.0) -> dict:
        """모든 디스크의 최근 minutes분 15초 기록 그대로 (디스크 칸 안의 실시간 추이선용)."""
        minutes = max(1.0, min(minutes, RECENT_MAX_MINUTES))
        since = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with connect(path) as conn:
            init_db(conn)
            rows = conn.execute(
                f"SELECT {', '.join(READING_FIELDS)} FROM readings "
                "WHERE COALESCE(NULLIF(collected_at, ''), received_at) >= ? ORDER BY id",
                (since,),
            ).fetchall()
        return {"since": since, "readings": [dict(row) for row in rows]}

    @app.get("/devices")
    def devices() -> dict:
        with connect(path) as conn:
            init_db(conn)
            rows = conn.execute(
                """
                SELECT r.* FROM reports r
                JOIN (
                    SELECT device_id, MAX(id) AS id FROM reports GROUP BY device_id
                ) latest ON r.id = latest.id
                ORDER BY r.facility, r.hostname, r.device_id
                """
            ).fetchall()
        return {"devices": [public_row(row) for row in rows]}

    @app.get("/history/{device_id:path}")
    def history(device_id: str) -> dict:
        with connect(path) as conn:
            init_db(conn)
            rows = conn.execute(
                "SELECT * FROM reports WHERE device_id = ? ORDER BY id",
                (device_id,),
            ).fetchall()
        if not rows:
            raise HTTPException(status_code=404, detail="없는 장치입니다.")
        return {"device_id": device_id, "reports": [public_row(row, include_raw=True) for row in rows]}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="SMART 수집 서버")
    parser.add_argument("--host", default=os.environ.get("FLEET_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FLEET_PORT", "8000")))
    parser.add_argument("--db", default=default_db_path())
    args = parser.parse_args()
    registry = load_registry()
    for spec in registry.models.values():   # 첫 보고가 모델 로드(수 초)를 기다리지 않게 미리 읽는다
        spec._model = spec.loader()
    uvicorn.run(create_app(args.db, registry=registry), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
