"""smartctl JSON을 평평한 레코드로 바꿉니다. 표준 라이브러리만 씁니다."""

from __future__ import annotations

import json
import math
from typing import Any

# Backblaze 열 이름과 같게 둔다. 187은 Toshiba 표에는 없어도 실제 PC에서는 온다.
RAW_IDS = (4, 5, 9, 12, 187, 188, 192, 193, 194, 197, 198, 199)

NVME_FIELDS = (
    "available_spare",
    "available_spare_threshold",
    "percentage_used",
    "media_errors",
    "temperature",
    "power_on_hours",
    "unsafe_shutdowns",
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
        found[attr_id] = {
            "id": attr_id,
            "name": str(row.get("name") or ""),
            "normalized": parse_number(row.get("value")),
            "worst": parse_number(row.get("worst")),
            "thresh": parse_number(row.get("thresh")),
            "raw": parse_number(row.get("raw")),
        }
    return found


def _nvme_block(payload: dict) -> dict | None:
    block = payload.get("nvme_smart_health_information_log")
    if not isinstance(block, dict):
        return None
    out = {name: parse_number(block.get(name)) for name in NVME_FIELDS}
    warning = block.get("critical_warning")
    if isinstance(warning, dict):
        out["critical_warning"] = parse_number(warning.get("value"))
    else:
        out["critical_warning"] = parse_number(warning)
    return out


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
    record = {
        "device": str(device.get("name") or device.get("info_name") or ""),
        "protocol": protocol,
        "model": str(payload.get("model_name") or payload.get("model") or ""),
        "serial": str(payload.get("serial_number") or payload.get("serial") or ""),
        "attributes": attrs,
        "nvme": nvme,
    }
    for attr_id in RAW_IDS:
        raw = attrs.get(attr_id, {}).get("raw")
        record[f"smart_{attr_id}_raw"] = raw
    if nvme:
        for name in NVME_FIELDS:
            record[f"nvme_{name}"] = nvme.get(name)
        record["nvme_critical_warning"] = nvme.get("critical_warning")
    else:
        for name in NVME_FIELDS:
            record[f"nvme_{name}"] = None
        record["nvme_critical_warning"] = None
    return record


def loads_smartctl(text: str) -> dict:
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError("smartctl JSON 객체가 아닙니다.")
    return normalize_smartctl(payload)
