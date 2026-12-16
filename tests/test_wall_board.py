"""관제 벽의 상태·심각도 집계."""

from src.wall_board import (
    ALARM_KEYS,
    SEVERITY_SCALE,
    age_label,
    build_wall,
    empty_board,
    kst_clock,
    prefer_tiles,
    short_model,
)

NOW = "2026-12-16T01:00:00Z"
WARN = 0.53
DANGER = 0.69


def _nvme(**extra):
    row = {
        "protocol": "nvme",
        "facility": "형모PC",
        "hostname": "LT013",
        "model": "Imation M.2 PCIe 512GB",
        "serial": "IMA",
        "device_id": "LT013|IMA",
        "received_at": "2026-12-16T00:50:00Z",
        "nvme_temperature": 41,
        "nvme_percentage_used": 3,
        "nvme_available_spare": 100,
        "nvme_available_spare_threshold": 5,
        "nvme_media_errors": 0,
        "nvme_critical_warning": 0,
        "smart_status": "PASSED",
    }
    row.update(extra)
    return row


def _sata(**extra):
    row = {
        "protocol": "sata",
        "facility": "형모PC",
        "hostname": "OLDPC",
        "model": "TOSHIBA MG08ADA400E",
        "serial": "TOS",
        "device_id": "OLDPC|TOS",
        "received_at": "2026-12-16T00:50:00Z",
        "smart_5_raw": 0,
        "smart_187_raw": 0,
        "smart_194_raw": 32,
        "smart_197_raw": 0,
        "smart_198_raw": 0,
        "smart_status": "PASSED",
    }
    row.update(extra)
    return row


def test_clock_and_labels():
    clock = kst_clock("2026-12-16T06:00:00Z")
    assert clock["digital"] == "2026-12-16 15:00:00 KST"
    assert clock["hour"] == 90
    assert clock["minute"] == 0
    assert age_label("2026-12-16T00:55:00Z", NOW) == "5분 전"
    assert age_label("2026-12-16T00:00:00Z", NOW) == "1시간 전"
    assert age_label("2026-12-13T00:00:00Z", NOW) == "3일 전"
    assert age_label(None, NOW) == "시각 없음"
    assert short_model("Imation M.2 PCIe 512GB") == "Imation M.2 PCIe 512GB"
    assert short_model("x" * 30).endswith("…")


def test_healthy_nvme_is_green_with_remaining_life():
    board = build_wall([_nvme()], NOW, WARN, DANGER)
    tile = board["tiles"][0]
    assert tile["status"] == "정상"
    assert tile["model_short"] == "Imation M.2 PCIe 512GB"
    assert tile["gauges"]["wear"]["value"] == 97
    assert tile["gauges"]["temp"]["value"] == 41
    assert tile["gauges"]["risk"]["label"] == "모델 대상 아님(NVMe)"
    assert tile["gauges"]["risk"]["value"] == 8
    assert board["counts"] == {"전체": 1, "정상": 1, "주의": 0, "위험": 0, "오프라인": 0}
    assert board["alarms"] == {key: 0 for key in ALARM_KEYS}
    assert board["severity"] == {key: 0 for key, _label, _color in SEVERITY_SCALE}


def test_severity_and_alarm_counts():
    rows = [
        _nvme(serial="HOT", device_id="LT013|HOT", nvme_temperature=75),
        _nvme(serial="MEDIA", device_id="LT013|MEDIA", nvme_media_errors=2, nvme_critical_warning=1),
        _sata(smart_5_raw=4, smart_197_raw=1, prob=0.8, ml="위험"),
        _nvme(serial="OLD", device_id="LT013|OLD", hostname="STALE", received_at="2026-12-15T00:00:00Z"),
        _sata(serial="LOG", device_id="OLDPC|LOG", error_log_count=3, prob=0.2, ml="정상"),
        {"protocol": "unknown", "facility": "형모PC", "hostname": "LT013", "received_at": NOW, "device_id": "LT013|UNK", "serial": "UNK"},
        {"protocol": "agent", "hostname": "LT013", "received_at": NOW, "device_id": "LT013|__agent__"},
    ]
    board = build_wall(rows, NOW, WARN, DANGER)
    by_serial = {tile["serial"]: tile for tile in board["tiles"]}
    assert "agent" not in {tile["protocol"] for tile in board["tiles"]}
    assert by_serial["HOT"]["status"] == "주의"
    assert by_serial["MEDIA"]["status"] == "위험"
    assert by_serial["TOS"]["status"] == "위험"
    assert by_serial["OLD"]["status"] == "오프라인"
    assert by_serial["UNK"]["status"] == "정상"
    assert board["counts"]["전체"] == 6
    assert board["counts"]["주의"] == 1
    assert board["counts"]["위험"] == 2
    assert board["counts"]["오프라인"] == 1
    assert board["counts"]["정상"] == 2
    assert board["alarms"]["온도 경고"] == 1
    assert board["alarms"]["미디어 오류"] == 1
    assert board["alarms"]["섹터 재할당"] == 1
    assert board["alarms"]["오프라인"] == 1
    assert board["alarms"]["예측 위험"] == 1
    assert board["severity"]["disaster"] >= 2
    assert board["severity"]["high"] >= 2
    assert board["severity"]["average"] == 1
    assert board["severity"]["warning"] >= 1
    assert board["severity"]["information"] == 1
    assert board["severity"]["not_classified"] == 1
    kinds = {item["kind"] for item in by_serial["TOS"]["problems"]}
    assert "섹터 재할당" in kinds
    assert "예측 위험" in kinds
    assert sum(1 for item in by_serial["TOS"]["problems"] if item["alarm"] == "섹터 재할당") == 1


def test_offline_still_keeps_media_alarm_and_empty_board():
    board = build_wall([_nvme(received_at="2026-12-15T00:00:00Z", nvme_media_errors=4)], NOW, WARN, DANGER)
    assert board["counts"]["오프라인"] == 1
    assert board["counts"]["위험"] == 0
    assert board["alarms"]["오프라인"] == 1
    assert board["alarms"]["미디어 오류"] == 1
    assert board["severity"]["average"] == 1
    assert board["severity"]["high"] == 1
    assert empty_board()["counts"]["전체"] == 0
    assert build_wall([], NOW)["alarms"]["온도 경고"] == 0


def test_prefer_tiles_keeps_worst_first():
    rows = [
        _nvme(serial="OK", device_id="A"),
        _nvme(serial="BAD", device_id="B", nvme_media_errors=1),
        _nvme(serial="LATE", device_id="C", received_at="2026-12-15T00:00:00Z"),
    ]
    board = build_wall(rows, NOW, WARN, DANGER)
    shown = prefer_tiles(board["tiles"], 2)
    assert [tile["status"] for tile in shown] == ["위험", "오프라인"]
    assert len(board["tiles"]) == 3
