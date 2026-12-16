"""smartctl JSON을 평평한 레코드로 바꿉니다. 표준 라이브러리만 씁니다."""

from __future__ import annotations

import json
import math
from typing import Any

# Backblaze 열 이름과 같게 둔다. 187은 Toshiba 표에는 없어도 실제 PC에서는 온다.
RAW_IDS = (4, 5, 9, 12, 187, 188, 192, 193, 194, 197, 198, 199)

# 예전 필드. 수집 서버 열 이름 nvme_* 와 그대로 맞춘다.
NVME_FIELDS = (
    "available_spare",
    "available_spare_threshold",
    "percentage_used",
    "media_errors",
    "temperature",
    "power_on_hours",
    "unsafe_shutdowns",
)
# NVMe 사양: data unit 1개 = 512_000바이트.
NVME_DATA_UNIT_BYTES = 512_000
NVME_EXTRA_FIELDS = (
    "warning_temp_time",
    "critical_comp_time",
    "data_units_read",
    "data_units_written",
    "host_reads",
    "host_writes",
    "controller_busy_time",
    "power_cycles",
)


def parse_scan_line(line: str) -> tuple[str, str | None] | None:
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    if "#" in text:
        text = text.split("#", 1)[0].strip()
    parts = text.split()
    if not parts:
        return None
    device = parts[0]
    dtype = None
    if "-d" in parts:
        idx = parts.index("-d")
        if idx + 1 < len(parts):
            dtype = parts[idx + 1]
    return device, dtype


def parse_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, dict):
        if "value" in value:
            return parse_number(value.get("value"))
        if "string" in value:
            return parse_number(value.get("string"))
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    token = text.split()[0]
    try:
        return float(token)
    except ValueError:
        return None


def _attributes(table: list[dict]) -> dict[int, dict]:
    found: dict[int, dict] = {}
    for row in table or []:
        if not isinstance(row, dict) or "id" not in row:
            continue
        try:
            attr_id = int(row["id"])
        except (TypeError, ValueError):
            continue
        flags = row.get("flags") if isinstance(row.get("flags"), dict) else {}
        found[attr_id] = {
            "id": attr_id,
            "name": str(row.get("name") or ""),
            "normalized": parse_number(row.get("value")),
            "worst": parse_number(row.get("worst")),
            "thresh": parse_number(row.get("thresh")),
            "raw": parse_number(row.get("raw")),
            "flags": str(flags.get("string") or ""),
            "prefailure": bool(flags.get("prefailure")) if flags else False,
        }
    return found


def _tb(units: float | None) -> float | None:
    if units is None:
        return None
    return units * NVME_DATA_UNIT_BYTES / 1_000_000_000_000


def _nvme_block(payload: dict) -> dict | None:
    block = payload.get("nvme_smart_health_information_log")
    if not isinstance(block, dict):
        return None
    out = {name: parse_number(block.get(name)) for name in NVME_FIELDS + NVME_EXTRA_FIELDS}
    warning = block.get("critical_warning")
    if isinstance(warning, dict):
        out["critical_warning"] = parse_number(warning.get("value"))
    else:
        out["critical_warning"] = parse_number(warning)
    sensors = block.get("temperature_sensors")
    if isinstance(sensors, list):
        out["temperature_sensors"] = [parse_number(item) for item in sensors]
    else:
        out["temperature_sensors"] = []
    out["data_read_tb"] = _tb(out.get("data_units_read"))
    out["data_written_tb"] = _tb(out.get("data_units_written"))
    return out


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return str(value.get("name") or value.get("string") or "")
    return str(value)


def _smart_status(payload: dict) -> str:
    status = payload.get("smart_status")
    if not isinstance(status, dict) or "passed" not in status:
        return ""
    if status.get("passed") is True:
        return "PASSED"
    if status.get("passed") is False:
        return "FAILED"
    return ""


def _smartctl_version(payload: dict) -> str:
    smartctl = payload.get("smartctl") if isinstance(payload.get("smartctl"), dict) else {}
    version = smartctl.get("version")
    if isinstance(version, list) and version:
        return ".".join(str(int(part)) if isinstance(part, (int, float)) and float(part).is_integer() else str(part) for part in version)
    return str(version or "")


def _capacity_bytes(payload: dict) -> float | None:
    user = payload.get("user_capacity")
    if isinstance(user, dict) and user.get("bytes") is not None:
        return parse_number(user.get("bytes"))
    return parse_number(payload.get("nvme_total_capacity"))


def _rotation(payload: dict, protocol: str) -> tuple[float | None, str]:
    raw = payload.get("rotation_rate")
    if isinstance(raw, str) and "solid" in raw.lower():
        return 0.0, "SSD"
    number = parse_number(raw)
    if protocol == "nvme" or number == 0:
        return 0.0 if protocol == "nvme" or number == 0 else number, "SSD"
    if number:
        return number, "HDD"
    return None, ""


def _error_log_count(payload: dict, nvme: dict | None) -> float | None:
    if nvme is not None:
        block = payload.get("nvme_smart_health_information_log")
        if isinstance(block, dict):
            return parse_number(block.get("num_err_log_entries"))
    log = payload.get("ata_smart_error_log")
    if isinstance(log, dict):
        summary = log.get("summary") if isinstance(log.get("summary"), dict) else {}
        count = parse_number(summary.get("count"))
        if count is not None:
            return count
    return None


def _self_test_count(payload: dict) -> float | None:
    nvme = payload.get("nvme_self_test_log")
    if isinstance(nvme, dict):
        table = nvme.get("table")
        if isinstance(table, list):
            return float(len(table))
        count = parse_number(nvme.get("count"))
        if count is not None:
            return count
    ata = payload.get("ata_smart_self_test_log")
    if isinstance(ata, dict):
        standard = ata.get("standard") if isinstance(ata.get("standard"), dict) else ata
        if isinstance(standard, dict):
            count = parse_number(standard.get("count"))
            if count is not None:
                return count
            table = standard.get("table")
            if isinstance(table, list):
                return float(len(table))
    return None


def _interface(payload: dict, device: dict) -> str:
    parts = []
    protocol = _text(device.get("protocol") or device.get("type"))
    if protocol:
        parts.append(protocol)
    sata = _text(payload.get("sata_version"))
    if sata:
        parts.append(sata)
    nvme = payload.get("nvme_version")
    nvme_text = _text(nvme)
    if nvme_text:
        parts.append(f"NVMe {nvme_text}" if not nvme_text.lower().startswith("nvme") else nvme_text)
    return " / ".join(parts)


def device_protocol(payload: dict) -> str:
    if _nvme_block(payload) is not None:
        return "nvme"
    device = payload.get("device") if isinstance(payload.get("device"), dict) else {}
    protocol = str(device.get("protocol") or device.get("type") or "").lower()
    if "nvme" in protocol:
        return "nvme"
    if payload.get("ata_smart_attributes") or payload.get("ata_smart_data"):
        return "sata"
    if "ata" in protocol or "sat" in protocol or "scsi" in protocol:
        return "sata"
    return "unknown"


def normalize_smartctl(payload: dict) -> dict:
    """smartctl -a --json 한 대 분량을 수집 서버 행으로 만든다."""
    if not isinstance(payload, dict):
        raise TypeError("smartctl JSON 객체가 아닙니다.")
    device = payload.get("device") if isinstance(payload.get("device"), dict) else {}
    ata = payload.get("ata_smart_attributes") if isinstance(payload.get("ata_smart_attributes"), dict) else {}
    attrs = _attributes(ata.get("table") or [])
    nvme = _nvme_block(payload)
    protocol = device_protocol(payload)
    model = str(payload.get("model_name") or payload.get("model") or "")
    rotation, media_kind = _rotation(payload, protocol)
    form = _text(payload.get("form_factor"))
    if not form and "m.2" in model.lower():
        form = "M.2"
    record = {
        "device": str(device.get("name") or device.get("info_name") or ""),
        "protocol": protocol,
        "model": model,
        "serial": str(payload.get("serial_number") or payload.get("serial") or ""),
        "firmware": str(payload.get("firmware_version") or payload.get("firmware") or ""),
        "capacity_bytes": _capacity_bytes(payload),
        "interface": _interface(payload, device),
        "form_factor": form,
        "rotation_rate": rotation,
        "media_kind": media_kind,
        "smart_status": _smart_status(payload),
        "smartctl_version": _smartctl_version(payload),
        "error_log_count": _error_log_count(payload, nvme),
        "self_test_count": _self_test_count(payload),
        "attributes": attrs,
        "nvme": nvme,
    }
    for attr_id in RAW_IDS:
        raw = attrs.get(attr_id, {}).get("raw")
        record[f"smart_{attr_id}_raw"] = raw
    names = ("critical_warning", *NVME_EXTRA_FIELDS, "data_read_tb", "data_written_tb")
    if nvme:
        for name in NVME_FIELDS:
            record[f"nvme_{name}"] = nvme.get(name)
        for name in names:
            record[f"nvme_{name}"] = nvme.get(name)
        record["nvme_temperature_sensors"] = nvme.get("temperature_sensors") or []
    else:
        for name in NVME_FIELDS:
            record[f"nvme_{name}"] = None
        for name in names:
            record[f"nvme_{name}"] = None
        record["nvme_temperature_sensors"] = []
    return record


def loads_smartctl(text: str) -> dict:
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError("smartctl JSON 객체가 아닙니다.")
    return normalize_smartctl(payload)
