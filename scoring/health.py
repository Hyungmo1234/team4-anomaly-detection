"""모델 대상이 아닌 디스크(SSD/NVMe, 모델 없는 제조사 HDD)의 규칙 기반 점수 (0~1).

모델이 낸 확률이 아니다. 각 규칙이 0~1 점수를 내고, 가장 큰 값을 쓴다.
기준값은 NVMe 사양(critical_warning, available_spare_threshold)과 흔한 운영 기준(SMART 5/187/197/198 > 0)을 따랐다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

NVME_TEMP_WARN, NVME_TEMP_HIGH = 65, 75     # °C
HDD_TEMP_WARN = 55                          # °C
HEAT_FROM = 30                              # °C, 이 온도부터 온도 부담이 0보다 커진다
HEAT_BELOW_WARN = 0.3                       # 경고 온도 밑에서 온도만으로 낼 수 있는 최대 점수
HEAT_BONUS = 0.05                           # 섹터 이상 + 고온일 때 더하는 최대 점수
SECTOR_GROWTH, SECTOR_FULL_LOG10 = 0.3, 2.5 # 섹터 수 10^2.5(약 316)개에서 기본값 + 0.3
SATA_CAP = 0.99                             # 자가진단 실패(1.0)가 아니면 이보다 높게 주지 않는다
SPARE_MARGIN = 10                           # 예비 공간이 임계값 + 10%p 안으로 들어오면 주의
SECTOR_ATTRS = {197: "대기 섹터(197)", 198: "오프라인 정정 불가(198)", 5: "재할당 섹터(5)", 187: "정정 불가 오류(187)"}
SECTOR_PREFIXES = {label.split(" ")[0] for label in SECTOR_ATTRS.values()}
REASON_FLOOR = 0.2                          # 이 점수 이상인 규칙만 원인으로 적는다
OK_REASON = "이상 없음"


@dataclass(frozen=True)
class Health:
    score: float
    reason: str


def _num(record: dict, key: str) -> float | None:
    value = record.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _nvme_rules(r: dict) -> list[tuple[float, str]]:
    hits: list[tuple[float, str]] = []
    warning = _num(r, "nvme_critical_warning")
    if warning:
        hits.append((1.0, f"컨트롤러 경고 플래그({int(warning)})"))
    spare, spare_thr = _num(r, "nvme_available_spare"), _num(r, "nvme_available_spare_threshold")
    if spare is not None and spare_thr is not None:
        if spare <= spare_thr:
            hits.append((1.0, f"예비 공간 {spare:.0f}% ≤ 임계 {spare_thr:.0f}%"))
        elif spare <= spare_thr + SPARE_MARGIN:
            hits.append((0.6, f"예비 공간 {spare:.0f}% (임계 {spare_thr:.0f}%)"))
    errors = _num(r, "nvme_media_errors")
    if errors:
        hits.append((min(1.0, 0.8 + errors / 500), f"미디어 오류 {errors:.0f}건"))
    used = _num(r, "nvme_percentage_used")
    if used is not None:
        hits.append((min(1.0, used / 100 * 0.8 + (0.1 if used >= 100 else 0)), f"수명 사용률 {used:.0f}%"))
    temp = _num(r, "nvme_temperature")
    if temp is not None and temp >= NVME_TEMP_WARN:
        hits.append((0.6 if temp >= NVME_TEMP_HIGH else 0.3, f"온도 {temp:.0f}°C"))
    return hits


def _heat(temp: float | None) -> float:
    """온도 부담 0~1 (30°C → 0, 55°C 이상 → 1)."""
    return 0.0 if temp is None else min(1.0, max(0.0, (temp - HEAT_FROM) / (HDD_TEMP_WARN - HEAT_FROM)))


def _sata_rules(r: dict) -> list[tuple[float, str]]:
    """규칙마다 연속 점수. 섹터 수가 늘면 점수도 서서히 오른다 (1개 → 기본값, 약 300개 → +0.3)."""
    hits: list[tuple[float, str]] = []
    if str(r.get("smart_status") or "").upper() == "FAILED":
        hits.append((1.0, "SMART 자가진단 실패"))
    for attr_id, label in SECTOR_ATTRS.items():
        raw = _num(r, f"smart_{attr_id}_raw")
        if raw and raw > 0:
            base = 0.6 if attr_id in (197, 198) else 0.5
            grow = SECTOR_GROWTH * min(1.0, math.log10(max(raw, 1.0)) / SECTOR_FULL_LOG10)
            hits.append((min(1.0, base + grow), f"{label} {raw:.0f}"))
    temp = _num(r, "smart_194_raw")
    if temp is not None:
        if temp >= HDD_TEMP_WARN:
            hits.append((min(0.55, 0.4 + 0.01 * (temp - HDD_TEMP_WARN)), f"온도 {temp:.0f}°C"))
        else:
            hits.append((HEAT_BELOW_WARN * _heat(temp), f"온도 {temp:.0f}°C"))
    return hits


def _sata_score(r: dict, hits: list[tuple[float, str]]) -> float:
    """가장 큰 규칙 점수 + 섹터 이상이 있으면 온도 부담을 조금 더한다 (열이 섹터 손상을 키운다)."""
    top = max(v for v, _ in hits)
    if top >= 1.0:
        return 1.0
    sector = any(text.split(" ")[0] in SECTOR_PREFIXES for _, text in hits)
    extra = HEAT_BONUS * _heat(_num(r, "smart_194_raw")) if sector else 0.0
    return min(SATA_CAP, top + extra)


def health_score(record: dict) -> Health:
    nvme = record.get("protocol") == "nvme"
    rules = _nvme_rules(record) if nvme else _sata_rules(record)
    if not rules:
        return Health(0.0, OK_REASON)
    rules.sort(key=lambda hit: -hit[0])
    score = round(rules[0][0] if nvme else _sata_score(record, rules), 4)
    reasons = [text for value, text in rules if value >= REASON_FLOOR][:2]
    return Health(score, " · ".join(reasons) if reasons else OK_REASON)
