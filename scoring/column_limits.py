"""SMART 컬럼별 임계값 검사: 어느 컬럼이 범위를 벗어났는지 (점수와 별개로 화면에 '몇 개 이탈'로 보여 준다).

경계는 column_limits.json:
- HGST: IQR 경계 14개 (HGST_B2_IQR_STATUS.ipynb에서 구한 값, Q1-1.5×IQR ~ Q3+1.5×IQR). IQR이 0인 항목은 작은 변화도 이탈.
- 그 밖의 HDD: 공통 운영 기준 (섹터·CRC 오류 0 초과, 온도 55°C 이상).
- NVMe: 경고 플래그·미디어 오류·온도·수명 사용률.
값이 없는(미수집) 컬럼은 이탈로 세지 않는다.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

LIMITS_PATH = Path(__file__).with_name("column_limits.json")

LABELS = {
    "smart_1_raw": "읽기 오류(1)", "smart_3_raw": "회전 시작 시간(3)", "smart_5_raw": "재할당 섹터(5)",
    "smart_7_raw": "탐색 오류(7)", "smart_9_raw": "가동 시간(9)", "smart_10_raw": "회전 재시도(10)",
    "smart_12_raw": "전원 횟수(12)", "smart_187_raw": "정정 불가 오류(187)", "smart_193_raw": "로딩 사이클(193)",
    "smart_194_raw": "온도(194)", "smart_197_raw": "대기 섹터(197)", "smart_198_raw": "오프라인 정정 불가(198)",
    "smart_199_raw": "CRC 오류(199)", "smart_241_raw": "누적 쓰기(241)", "smart_242_raw": "누적 읽기(242)",
    "nvme_critical_warning": "경고 플래그", "nvme_media_errors": "미디어 오류", "nvme_temperature": "온도",
    "nvme_percentage_used": "수명 사용률",
}
OVER, UNDER, INSIDE = "상한 초과", "하한 미달", "범위 내"


@dataclass(frozen=True)
class ColumnCheck:
    column: str
    label: str
    value: float | None
    low: float | None
    high: float | None
    status: str          # 상한 초과 / 하한 미달 / 범위 내 / 미수집

    @property
    def outside(self) -> bool:
        return self.status in (OVER, UNDER)


@lru_cache(maxsize=1)
def load_limits(path: Path = LIMITS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def limits_for(group: str, nvme: bool, config: dict | None = None) -> tuple[dict, str]:
    """(컬럼 → [low, high], 기준 설명). 묶음(제조사)에 IQR 경계가 있으면 그것, 없으면 공통 기준."""
    cfg = config or load_limits()
    if nvme:
        block = cfg["default_nvme"]
    else:
        block = cfg.get("groups", {}).get(group) or cfg["default_hdd"]
    return block["limits"], block.get("source", "")


def _value(record: dict, column: str) -> float | None:
    """record의 값. smart_N_raw가 없으면 attributes(전체 SMART 표)에서 찾는다."""
    raw = record.get(column)
    if raw is None and column.startswith("smart_") and column.endswith("_raw"):
        attr_id = int(column.split("_")[1])
        attrs = record.get("attributes") or []
        items = attrs.values() if isinstance(attrs, dict) else attrs
        raw = next((a.get("raw") for a in items if isinstance(a, dict) and a.get("id") == attr_id), None)
    if raw is None or isinstance(raw, bool):
        return None
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def check(record: dict, group: str, config: dict | None = None) -> list[ColumnCheck]:
    nvme = record.get("protocol") == "nvme"
    limits, _ = limits_for(group, nvme, config)
    out = []
    for column, (low, high) in limits.items():
        value = _value(record, column)
        if value is None:
            status = "미수집"
        elif high is not None and value > high:
            status = OVER
        elif low is not None and value < low:
            status = UNDER
        else:
            status = INSIDE
        out.append(ColumnCheck(column, LABELS.get(column, column), value, low, high, status))
    return out


def summary(checks: list[ColumnCheck]) -> dict:
    """DB·화면용: 이탈 수, 이탈 컬럼 이름, 전체 검사 결과(JSON)."""
    outside = [c for c in checks if c.outside]
    return {
        "outside_n": len(outside),
        "outside_cols": " · ".join(c.label for c in outside),
        "limits_json": json.dumps([asdict(c) for c in checks], ensure_ascii=False),
    }
