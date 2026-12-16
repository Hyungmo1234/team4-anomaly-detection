"""SMART 보고를 SQLite에 쌓습니다. 0.0.0.0:8000 이 기본입니다."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from parse_smart import RAW_IDS, normalize_smartctl  # noqa: E402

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
        *[f"{name} REAL" for name in RAW_COLUMNS + NVME_COLUMNS],
        "raw_json TEXT NOT NULL",
    ]
    conn.execute(f"CREATE TABLE IF NOT EXISTS reports ({', '.join(columns)})")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_device ON reports(device_id, id)")
    conn.commit()


def device_identity(hostname: str, record: dict) -> str:
    serial = (record.get("serial") or "").strip()
    device = (record.get("device") or "").strip()
    key = serial or device or "unknown"
    return f"{hostname}|{key}"


def insert_report(conn: sqlite3.Connection, hostname: str, facility: str, collected_at: str, record: dict, raw: dict) -> str:
    device_id = device_identity(hostname, record)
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
    }
    for name in RAW_COLUMNS + NVME_COLUMNS:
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
    for name in RAW_COLUMNS + NVME_COLUMNS:
        item[name] = row[name]
    if include_raw:
        item["raw_json"] = json.loads(row["raw_json"])
    return item


def default_db_path() -> str:
    return os.environ.get("FLEET_DB", str(ROOT / "data" / "fleet.sqlite"))


def create_app(db_path: str | None = None) -> FastAPI:
    path = db_path or default_db_path()
    app = FastAPI(title="HDD SMART collector")
    app.state.db_path = path
    with connect(path) as conn:
        init_db(conn)

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "db_path": path}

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
        stored = []
        with connect(path) as conn:
            init_db(conn)
            for device in devices:
                if not isinstance(device, dict):
                    continue
                try:
                    record = normalize_smartctl(device)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                stored.append(insert_report(conn, hostname, facility, collected_at, record, device))
            conn.commit()
        return {"stored": len(stored), "device_ids": stored}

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
    uvicorn.run(create_app(args.db), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
