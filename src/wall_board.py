"""관제 화면의 상태, 경보, 심각도 집계. Streamlit 없이 계산합니다."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from src.fleet_detail import OFFLINE_MINUTES, age_minutes, is_online, temperature_of
from src.fleet_model import ml_level, nvme_status, rule_reason

KST = ZoneInfo("Asia/Seoul")
STATUS_ORDER = ("위험", "오프라인", "주의", "정상")
ALARM_KEYS = ("온도 경고", "미디어 오류", "섹터 재할당", "오프라인", "예측 위험")
# Zabbix 문제 심각도 색에 맞춘 순서입니다.
SEVERITY_SCALE = (
    ("disaster", "Disaster 심각", "#E45959"),
    ("high", "High 높음", "#E97659"),
    ("average", "Average 보통", "#FFA059"),
    ("warning", "Warning 경고", "#FFC859"),
    ("information", "Info 정보", "#7499FF"),
    ("not_classified", "Not classified 미분류", "#97AAB3"),
)
KNOWN_PROTOCOLS = {"nvme", "sata", "ata", "scsi"}
SECTOR_COLUMNS = (("smart_5_raw", "재할당"), ("smart_197_raw", "보류"), ("smart_198_raw", "보정불가"))


def _num(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def short_model(name: str, limit: int = 22) -> str:
    text = " ".join(str(name or "디스크").split())
    if len(text) <= limit:
        return text or "디스크"
    return text[: limit - 1] + "…"


def age_label(value, now) -> str:
    minutes = age_minutes(value, now)
    if minutes is None:
        return "시각 없음"
    if minutes < 1:
        return "방금"
    if minutes < 60:
        return f"{int(minutes)}분 전"
    hours = minutes / 60.0
    if hours < 48:
        return f"{int(hours)}시간 전"
    return f"{int(hours / 24)}일 전"


def kst_clock(now=None) -> dict:
    """아날로그 바늘 각도와 KST 디지털 시각. 0도는 12시 방향입니다."""
    current = now or datetime.now(timezone.utc)
    if isinstance(current, str):
        parsed = datetime.fromisoformat(current.replace("Z", "+00:00"))
        current = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    local = current.astimezone(KST)
    second = local.second + local.microsecond / 1_000_000
    minute = local.minute + second / 60.0
    hour = (local.hour % 12) + minute / 60.0
    return {
        "hour": hour * 30.0,
        "minute": minute * 6.0,
        "second": second * 6.0,
        "digital": local.strftime("%Y-%m-%d %H:%M:%S KST"),
    }


def _worst(levels: list[str]) -> str:
    rank = {"정상": 0, "주의": 1, "위험": 2}
    if not levels:
        return "정상"
    return max(levels, key=lambda item: rank.get(item, 0))


def _rule_level(row: dict) -> str:
    if (row.get("smart_status") or "") == "FAILED":
        return "위험"
    reason = row.get("reason")
    if reason is None:
        reason = rule_reason(pd.Series(row))
    stated = row.get("rule")
    if stated in ("주의", "위험"):
        return stated
    if reason:
        return "주의"
    return "정상"


def _prediction(row: dict, warn: float, danger: float) -> tuple[str | None, str | None]:
    """HDD 점수. NVMe는 모델 대상이 아니라 여기서 다루지 않습니다."""
    if (row.get("protocol") or "") == "nvme" or row.get("ml") == "모델 대상 아님(NVMe)":
        return None, None
    ml = row.get("ml")
    prob = _num(row.get("prob") if row.get("prob") is not None else row.get("ml_prob"))
    if ml not in ("정상", "주의", "위험") and prob is not None:
        ml = ml_level(prob, warn, danger)
    anomaly = _num(row.get("anomaly") if row.get("anomaly") is not None else row.get("anomaly_score"))
    cut = _num(row.get("anomaly_cut"))
    anomaly_high = anomaly is not None and cut is not None and anomaly >= cut
    if ml == "위험":
        return "위험", "disaster"
    if ml == "주의":
        return "주의", "warning"
    if anomaly_high:
        return "주의", "average"
    return None, None


def gauge_specs(row: dict, status: str, warn: float, danger: float) -> dict:
    """반원 게이지 값. 수명과 위험은 높을수록 나쁜 NVMe 사용률을 남은 비율로 뒤집습니다."""
    temp, limit = temperature_of(row)
    temp_max = 100.0
    if (row.get("protocol") or "") == "nvme":
        bands = [(0, 60, "#2e7d32"), (60, limit, "#f0b429"), (limit, temp_max, "#c62828")]
    else:
        bands = [(0, limit, "#2e7d32"), (limit, limit + 10, "#f0b429"), (limit + 10, temp_max, "#c62828")]
    used = _num(row.get("nvme_percentage_used"))
    if used is not None:
        wear_value = max(0.0, 100.0 - used)
        wear_label = "남은 수명"
    else:
        wear_value = None
        wear_label = "수명 추정 없음"
    wear = {
        "label": wear_label,
        "value": wear_value,
        "unit": "%" if wear_value is not None else "",
        "min": 0,
        "max": 100,
        "bands": [(0, 20, "#c62828"), (20, 50, "#f0b429"), (50, 100, "#2e7d32")],
    }
    protocol = row.get("protocol") or ""
    if protocol == "nvme":
        score = {"정상": 8.0, "주의": 55.0, "위험": 90.0}.get(status if status != "오프라인" else _worst([_nvme_level(row)]), 8.0)
        if status == "오프라인":
            score = {"정상": 8.0, "주의": 55.0, "위험": 90.0}.get(_nvme_level(row), 8.0)
        risk = {
            "label": "모델 대상 아님(NVMe)",
            "value": score,
            "unit": "점",
            "min": 0,
            "max": 100,
            "bands": [(0, 40, "#2e7d32"), (40, 70, "#f0b429"), (70, 100, "#c62828")],
        }
    else:
        prob = _num(row.get("prob") if row.get("prob") is not None else row.get("ml_prob"))
        if prob is not None:
            risk = {
                "label": "7일 확률",
                "value": prob * 100.0,
                "unit": "%",
                "min": 0,
                "max": 100,
                "bands": [(0, warn * 100.0, "#2e7d32"), (warn * 100.0, danger * 100.0, "#f0b429"), (danger * 100.0, 100, "#c62828")],
            }
        else:
            anomaly = _num(row.get("anomaly") if row.get("anomaly") is not None else row.get("anomaly_score"))
            cut = _num(row.get("anomaly_cut")) or 0.6
            top = max(1.0, cut * 1.5, anomaly or 0.0)
            risk = {
                "label": "이상 점수",
                "value": anomaly,
                "unit": "",
                "min": 0,
                "max": top,
                "bands": [(0, cut * 0.8, "#2e7d32"), (cut * 0.8, cut, "#f0b429"), (cut, top, "#c62828")],
            }
    return {
        "temp": {"label": "온도", "value": temp, "unit": "°C", "min": 0, "max": temp_max, "bands": bands},
        "wear": wear,
        "risk": risk,
    }


def _nvme_level(row: dict) -> str:
    level, _reason = nvme_status(row)
    if (row.get("smart_status") or "") == "FAILED":
        return "위험"
    return level


def classify_disk(row: dict, now, warn: float = 0.53, danger: float = 0.69) -> dict:
    """디스크 하나. 타일 색은 정상/주의/위험/오프라인, 문제는 Zabbix식 심각도입니다."""
    protocol = (row.get("protocol") or "").lower()
    sample = bool(row.get("sample"))
    seen = row.get("received_at") or row.get("collected_at")
    online = True if sample else is_online(seen, now)
    levels = []
    if protocol == "nvme":
        levels.append(_nvme_level(row))
    else:
        levels.append(_rule_level(row))
        predicted, pred_severity = _prediction(row, warn, danger)
        if predicted:
            levels.append(predicted)
    health = _worst([level for level in levels if level])
    if not sample and not online:
        status = "오프라인"
    else:
        status = health
    problems = []
    disk_id = str(row.get("device_id") or row.get("serial") or row.get("device") or id(row))

    def add(severity: str, kind: str, alarm: str | None = None) -> None:
        problems.append({"disk_id": disk_id, "severity": severity, "kind": kind, "alarm": alarm})

    if not sample and not online:
        add("average", "오프라인", "오프라인")
    warning = _num(row.get("nvme_critical_warning"))
    if warning and warning > 0:
        add("disaster", "critical warning")
    if (row.get("smart_status") or "") == "FAILED":
        add("disaster", "SMART FAILED")
    media = _num(row.get("nvme_media_errors"))
    if media and media > 0:
        add("high", "미디어 오류", "미디어 오류")
    spare, thresh = _num(row.get("nvme_available_spare")), _num(row.get("nvme_available_spare_threshold"))
    if spare is not None and thresh is not None and spare <= thresh:
        add("high", "예비 공간")
    sector_bits = []
    for column, label in SECTOR_COLUMNS:
        value = _num(row.get(column))
        if value and value > 0:
            sector_bits.append(f"{label} {value:g}")
    if sector_bits:
        add("high", "섹터 재할당", "섹터 재할당")
    reported = _num(row.get("smart_187_raw"))
    if reported and reported > 0:
        add("high", "보고된 오류")
    temp, limit = temperature_of(row)
    hot = temp is not None and ((protocol == "nvme" and temp >= limit) or (protocol != "nvme" and temp > limit))
    if hot:
        add("warning", "온도", "온도 경고")
    elif warning and int(warning) & 0b10:
        add("warning", "온도", "온도 경고")
    used = _num(row.get("nvme_percentage_used"))
    if used is not None and used >= 80:
        add("warning", "사용률")
    if protocol != "nvme":
        _level, pred_severity = _prediction(row, warn, danger)
        if pred_severity:
            add(pred_severity, "예측 위험", "예측 위험")
    errors = _num(row.get("error_log_count"))
    if errors and errors > 0 and not (media and media > 0):
        add("information", "오류 로그")
    if online and protocol not in KNOWN_PROTOCOLS:
        add("not_classified", "미분류")
    return {
        "id": disk_id,
        "facility": row.get("facility") or "미지정",
        "hostname": row.get("hostname") or "PC 없음",
        "model": row.get("model") or "",
        "model_short": short_model(row.get("model") or row.get("serial") or "디스크"),
        "serial": row.get("serial") or "",
        "protocol": protocol or "unknown",
        "status": status,
        "age": age_label(seen, now) if not sample else str(row.get("collected_at") or row.get("date") or "샘플"),
        "gauges": gauge_specs(row, status, warn, danger),
        "problems": problems,
    }


def empty_board() -> dict:
    return {
        "tiles": [],
        "counts": {"전체": 0, "정상": 0, "주의": 0, "위험": 0, "오프라인": 0},
        "severity": {key: 0 for key, _label, _color in SEVERITY_SCALE},
        "alarms": {key: 0 for key in ALARM_KEYS},
    }


def build_wall(rows: list[dict], now, warn: float = 0.53, danger: float = 0.69) -> dict:
    tiles = []
    severity = {key: 0 for key, _label, _color in SEVERITY_SCALE}
    alarms = {key: 0 for key in ALARM_KEYS}
    counts = {"전체": 0, "정상": 0, "주의": 0, "위험": 0, "오프라인": 0}
    for row in rows:
        if (row.get("protocol") or "") == "agent":
            continue
        tile = classify_disk(row, now, warn, danger)
        tiles.append(tile)
        counts["전체"] += 1
        counts[tile["status"]] += 1
        seen_alarms = set()
        for problem in tile["problems"]:
            severity[problem["severity"]] += 1
            alarm = problem.get("alarm")
            if alarm and alarm not in seen_alarms:
                seen_alarms.add(alarm)
                alarms[alarm] += 1
    rank = {name: index for index, name in enumerate(STATUS_ORDER)}
    tiles.sort(key=lambda item: (item["facility"], item["hostname"], rank.get(item["status"], 9), item["model_short"]))
    return {"tiles": tiles, "counts": counts, "severity": severity, "alarms": alarms}


def group_tiles(tiles: list[dict]) -> list[tuple[str, str, list[dict]]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for tile in tiles:
        groups.setdefault((tile["facility"], tile["hostname"]), []).append(tile)
    return [(facility, host, items) for (facility, host), items in groups.items()]


def prefer_tiles(tiles: list[dict], limit: int) -> list[dict]:
    """벽에 다 안 들어가면 위험, 오프라인, 주의를 먼저 남깁니다. 집계는 전체를 씁니다."""
    rank = {name: index for index, name in enumerate(STATUS_ORDER)}
    ordered = sorted(tiles, key=lambda item: (rank.get(item["status"], 9), item["facility"], item["hostname"]))
    if limit <= 0 or len(ordered) <= limit:
        return ordered
    return ordered[:limit]
