import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

from parse_smart import device_protocol, normalize_smartctl, parse_scan_line  # noqa: E402
from smart_agent import read_buffer, write_buffer  # noqa: E402

from src.fleet_model import facility_name, nvme_status, rows_for_facility, rule_flag  # noqa: E402

NVME = {
    "device": {"name": "/dev/nvme0", "type": "nvme", "protocol": "NVMe"},
    "model_name": "Imation M.2 PCIe 512GB",
    "serial_number": "IMA-TEST-512",
    "firmware_version": "1.0.0",
    "smartctl": {"version": [7, 3]},
    "smart_status": {"passed": True},
    "user_capacity": {"bytes": 512110190592},
    "form_factor": {"name": "M.2"},
    "nvme_version": {"string": "1.3"},
    "nvme_smart_health_information_log": {
        "critical_warning": 0,
        "temperature": 41,
        "available_spare": 100,
        "available_spare_threshold": 5,
        "percentage_used": 3,
        "power_on_hours": 586,
        "unsafe_shutdowns": 2,
        "media_errors": 0,
        "data_units_read": 1000,
        "data_units_written": 2000000,
        "host_reads": 10,
        "host_writes": 20,
        "controller_busy_time": 5,
        "power_cycles": 40,
        "num_err_log_entries": 1,
        "warning_temp_time": 0,
        "critical_comp_time": 0,
        "temperature_sensors": [41, 39],
    },
    "nvme_self_test_log": {"table": [{"result": "completed"}]},
}

SATA = {
    "device": {"name": "/dev/sda", "type": "sat", "protocol": "ATA"},
    "model_name": "TOSHIBA MG08ADA400E",
    "serial_number": "TOS-TEST-1",
    "firmware_version": "0103",
    "smartctl": {"version": [7, 2]},
    "smart_status": {"passed": True},
    "user_capacity": {"bytes": 4000787030016},
    "rotation_rate": 7200,
    "form_factor": {"name": "3.5 inches"},
    "sata_version": {"string": "SATA 3.2"},
    "ata_smart_error_log": {"summary": {"count": 2}},
    "ata_smart_self_test_log": {"standard": {"count": 1, "table": [{"status": "completed"}]}},
    "ata_smart_attributes": {
        "table": [
            {"id": 5, "name": "Reallocated_Sector_Ct", "value": 100, "worst": 100, "thresh": 10, "raw": {"value": 0, "string": "0"}, "flags": {"string": "PO--CK ", "prefailure": True}},
            {"id": 9, "name": "Power_On_Hours", "value": 98, "raw": {"value": 1200, "string": "1200"}},
            {"id": 187, "name": "Reported_Uncorrect", "value": 100, "raw": {"value": 1}},
            {"id": 194, "name": "Temperature_Celsius", "value": 100, "raw": {"value": 34, "string": "34"}},
            {"id": 197, "name": "Current_Pending_Sector", "value": 100, "raw": {"value": 2, "string": "2"}},
            {"id": 198, "name": "Offline_Uncorrectable", "value": 100, "raw": {"value": 0}},
        ]
    },
}


def test_scan_line_and_protocols():
    assert parse_scan_line("/dev/nvme0 -d nvme # /dev/nvme0, NVMe device") == ("/dev/nvme0", "nvme")
    assert parse_scan_line("/dev/sda -d sat # disk") == ("/dev/sda", "sat")
    assert parse_scan_line("# comment") is None
    assert device_protocol(NVME) == "nvme"
    assert device_protocol(SATA) == "sata"


def test_nvme_imation_sample_is_healthy_by_rule():
    record = normalize_smartctl(NVME)
    assert record["model"] == "Imation M.2 PCIe 512GB"
    assert record["nvme_available_spare"] == 100
    assert record["nvme_available_spare_threshold"] == 5
    assert record["nvme_percentage_used"] == 3
    assert record["nvme_temperature"] == 41
    assert record["nvme_power_on_hours"] == 586
    assert record["nvme_media_errors"] == 0
    assert record["protocol"] == "nvme"
    assert record["firmware"] == "1.0.0"
    assert record["form_factor"] == "M.2"
    assert record["media_kind"] == "SSD"
    assert record["smart_status"] == "PASSED"
    assert record["smartctl_version"] == "7.3"
    assert record["capacity_bytes"] == 512110190592
    assert record["interface"] == "NVMe / NVMe 1.3"
    assert record["nvme_data_units_written"] == 2000000
    assert record["nvme_data_written_tb"] == 1.024
    assert record["nvme_temperature_sensors"] == [41, 39]
    assert record["nvme_power_cycles"] == 40
    assert record["error_log_count"] == 1
    assert record["self_test_count"] == 1
    assert nvme_status(record)[0] == "정상"


def test_sata_raw_columns_and_sector_rule():
    record = normalize_smartctl(SATA)
    assert record["smart_5_raw"] == 0
    assert record["smart_9_raw"] == 1200
    assert record["smart_187_raw"] == 1
    assert record["smart_194_raw"] == 34
    assert record["smart_197_raw"] == 2
    assert record["attributes"][197]["normalized"] == 100
    assert record["attributes"][5]["flags"] == "PO--CK "
    assert record["attributes"][5]["prefailure"] is True
    assert record["firmware"] == "0103"
    assert record["rotation_rate"] == 7200
    assert record["media_kind"] == "HDD"
    assert record["form_factor"] == "3.5 inches"
    assert record["smart_status"] == "PASSED"
    assert record["smartctl_version"] == "7.2"
    assert record["error_log_count"] == 2
    assert record["self_test_count"] == 1
    assert "SATA 3.2" in record["interface"]
    frame = pd.DataFrame([{"smart_5_raw": 0, "smart_197_raw": 0, "smart_198_raw": 0, "smart_194_raw": 34}])
    assert not bool(rule_flag(frame).iloc[0])
    frame["smart_197_raw"] = 2
    assert bool(rule_flag(frame).iloc[0])


def test_nvme_spare_below_threshold_is_danger():
    record = normalize_smartctl(NVME)
    record["nvme_available_spare"] = 5
    record["nvme_available_spare_threshold"] = 10
    assert nvme_status(record)[0] == "위험"


def test_agent_buffer_roundtrip(tmp_path):
    path = tmp_path / "buffer.jsonl"
    write_buffer(path, [{"hostname": "pc", "devices": []}])
    assert read_buffer(path) == [{"hostname": "pc", "devices": []}]
    write_buffer(path, [])
    assert read_buffer(path) == []


def test_replay_examples_warn_before_the_rule():
    from src.fleet_model import find_early_examples, fit_fleet, load_monitor_frame

    model, scored = fit_fleet(load_monitor_frame())
    examples = find_early_examples(scored, model.suggested_warn, limit=2)
    assert len(examples) == 2
    assert examples[0]["serial"] == "57GGPD9BT"
    assert examples[0]["days_ahead"] == 3
    assert examples[0]["rule_ever_before"] is False
    assert examples[1]["serial"] == "X880A0D2F97G"
    assert examples[1]["days_ahead"] == 20
    assert examples[1]["rule_days_ahead"] == 5
    assert examples[1]["rule_ever_before"] is True


def test_facility_buckets_are_stable():
    assert facility_name("ABC") == facility_name("ABC")
    assert facility_name("ABC").startswith("설비 ")


def test_schema_migration_keeps_old_rows(tmp_path):
    import sqlite3

    from collector.server import connect, init_db

    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            received_at TEXT NOT NULL,
            collected_at TEXT,
            hostname TEXT NOT NULL,
            facility TEXT,
            device_id TEXT NOT NULL,
            device TEXT,
            protocol TEXT,
            model TEXT,
            serial TEXT,
            smart_5_raw REAL,
            nvme_temperature REAL,
            raw_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO reports (received_at, hostname, device_id, serial, protocol, raw_json) VALUES (?, ?, ?, ?, ?, ?)",
        ("2026-12-01T00:00:00Z", "LT013", "LT013|OLD", "OLD", "nvme", "{}"),
    )
    conn.commit()
    conn.close()
    with connect(str(db)) as migrated:
        init_db(migrated)
        columns = {row[1] for row in migrated.execute("PRAGMA table_info(reports)")}
        assert "firmware" in columns
        assert "nvme_data_written_tb" in columns
        assert "attributes_json" in columns
        kept = migrated.execute("SELECT serial, firmware FROM reports").fetchone()
        assert kept["serial"] == "OLD"
        assert kept["firmware"] is None


def test_agent_config_and_task_xml(tmp_path):
    sys.path.insert(0, str(ROOT / "agent"))
    from smart_agent import host_info, load_agent_config, resolve_setting, save_agent_config
    from task_setup import task_xml

    path = tmp_path / "agent_config.json"
    save_agent_config("형모PC", "http://192.168.50.162:8000", path)
    assert load_agent_config(path)["facility"] == "형모PC"
    assert resolve_setting(None, "FLEET_URL", "url", "fallback", load_agent_config(path)) == "http://192.168.50.162:8000"
    assert resolve_setting("http://other", "FLEET_URL", "url", "fallback", {}) == "http://other"
    xml = task_xml(r"C:\agent\run_agent_hidden.vbs")
    assert "PT5M" in xml
    assert "LogonTrigger" in xml
    assert "LeastPrivilege" in xml
    assert "InteractiveToken" in xml
    assert "run_agent_hidden.vbs" in xml
    assert "<Hidden>true</Hidden>" in xml
    info = host_info("LT013")
    assert info["hostname"] == "LT013"
    assert info["agent_version"] == "0.2.0"
    assert info["disks"]


def test_endurance_and_alerts():
    from src.fleet_detail import build_alerts, estimate_endurance

    reports = [
        {"received_at": "2026-12-15T00:00:00Z", "nvme_percentage_used": 1, "nvme_data_written_tb": 0.4, "nvme_media_errors": 0, "nvme_available_spare": 100, "protocol": "nvme", "hostname": "LT013", "serial": "A", "facility": "형모PC"},
        {"received_at": "2026-12-16T00:00:00Z", "nvme_percentage_used": 3, "nvme_data_written_tb": 1.024, "nvme_media_errors": 2, "nvme_available_spare": 90, "protocol": "nvme", "hostname": "LT013", "serial": "A", "facility": "형모PC", "device_id": "LT013|A"},
    ]
    estimate = estimate_endurance(reports)
    assert estimate["ok"] is True
    assert estimate["days_left"] > 0
    assert estimate["tbw_tb"] == 1.024 / 0.03
    devices = [
        {"hostname": "LT013", "facility": "형모PC", "device": "/dev/nvme0", "serial": "A", "device_id": "LT013|A", "protocol": "nvme", "received_at": "2026-12-16T00:00:00Z", "nvme_media_errors": 2, "nvme_available_spare": 90, "smart_status": "PASSED"},
        {"hostname": "LT013", "facility": "형모PC", "device": "/dev/nvme0", "serial": "B", "device_id": "LT013|B", "protocol": "nvme", "received_at": "2026-12-16T00:05:00Z", "smart_status": "PASSED"},
        {"hostname": "OLDPC", "facility": "형모PC", "device": "", "serial": "__agent__", "device_id": "OLDPC|__agent__", "protocol": "agent", "received_at": "2026-12-15T00:00:00Z"},
    ]
    alerts = build_alerts(devices, {"LT013|A": reports}, "2026-12-16T01:00:00Z")
    kinds = {item["종류"] for item in alerts}
    assert "미디어 오류" in kinds
    assert "예비 공간" in kinds
    assert "디스크 교체" in kinds
    assert "오프라인" in kinds


def test_db_path_follows_env(monkeypatch, tmp_path):
    from collector.server import default_db_path

    target = tmp_path / "env.sqlite"
    monkeypatch.setenv("FLEET_DB", str(target))
    assert default_db_path() == str(target)


def test_rows_for_facility_keeps_one_set():
    frame = pd.DataFrame({"facility": ["설비 A", "설비 B", "본사"], "serial": [1, 2, 3]})
    assert rows_for_facility(frame, "전체")["serial"].tolist() == [1, 2, 3]
    assert rows_for_facility(frame, None)["serial"].tolist() == [1, 2, 3]
    assert rows_for_facility(frame, "본사")["serial"].tolist() == [3]
    assert rows_for_facility(frame, "없는 설비").empty


def test_collector_report_devices_and_history(tmp_path):
    from fastapi.testclient import TestClient

    from collector.server import create_app

    client = TestClient(create_app(str(tmp_path / "fleet.sqlite")))
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["ok"] is True
    assert body["db_path"] == str(tmp_path / "fleet.sqlite")
    missing = client.post("/report", json={"devices": []})
    assert missing.status_code == 400
    body = {
        "hostname": "pc-1",
        "facility": "설비 A",
        "collected_at": "2026-12-16T00:00:00Z",
        "devices": [SATA, NVME],
    }
    stored = client.post("/report", json=body)
    assert stored.status_code == 200
    assert stored.json()["stored"] == 2
    other = {
        "hostname": "pc-2",
        "facility": "본사",
        "collected_at": "2026-12-16T00:00:00Z",
        "devices": [SATA],
    }
    assert client.post("/report", json=other).status_code == 200
    devices = client.get("/devices").json()["devices"]
    assert len(devices) == 3
    assert {item["facility"] for item in devices} == {"설비 A", "본사"}
    by_serial = {item["serial"]: item for item in devices}
    assert by_serial["TOS-TEST-1"]["smart_197_raw"] == 2
    assert by_serial["TOS-TEST-1"]["protocol"] == "sata"
    assert by_serial["IMA-TEST-512"]["nvme_temperature"] == 41
    assert by_serial["IMA-TEST-512"]["nvme_power_on_hours"] == 586
    assert by_serial["IMA-TEST-512"]["model"] == "Imation M.2 PCIe 512GB"
    assert by_serial["IMA-TEST-512"]["firmware"] == "1.0.0"
    assert by_serial["IMA-TEST-512"]["nvme_data_written_tb"] == 1.024
    assert by_serial["IMA-TEST-512"]["form_factor"] == "M.2"
    assert by_serial["TOS-TEST-1"]["attributes"][0]["id"] in (5, 9, 187, 194, 197, 198)
    again = dict(body)
    again["devices"] = [NVME]
    again["collected_at"] = "2026-12-16T01:00:00Z"
    assert client.post("/report", json=again).status_code == 200
    latest = {item["serial"]: item for item in client.get("/devices").json()["devices"]}
    assert latest["IMA-TEST-512"]["collected_at"] == "2026-12-16T01:00:00Z"
    history = client.get("/history/pc-1|IMA-TEST-512")
    assert history.status_code == 200
    reports = history.json()["reports"]
    assert len(reports) == 2
    assert reports[-1]["raw_json"]["model_name"] == "Imation M.2 PCIe 512GB"
    assert client.get("/history/missing").status_code == 404
    assert json.loads(json.dumps(reports[0]["raw_json"]))["serial_number"] == "IMA-TEST-512"
