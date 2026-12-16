"""수집된 디스크의 수명 추정, 구간 쓰기, 경보. 화면과 분리합니다."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

OFFLINE_MINUTES = 15
NVME_TEMP_LIMIT = 70.0
SATA_TEMP_LIMIT = 50.0
CRITICAL_BITS = ("예비 공간", "온도", "신뢰성", "읽기 전용", "백업 실패")


def parse_time(value) -> pd.Timestamp | None:
    if value is None or value == "":
        return None
    if isinstance(value, pd.Timestamp):
        stamp = value
    else:
        stamp = pd.to_datetime(value, utc=True, errors="coerce")
    if stamp is pd.NaT or pd.isna(stamp):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp


def age_minutes(value, now) -> float | None:
    seen = parse_time(value)
    current = parse_time(now)
    if seen is None or current is None:
        return None
    return (current - seen).total_seconds() / 60.0


def is_online(value, now, limit: float = OFFLINE_MINUTES) -> bool:
    age = age_minutes(value, now)
    return age is not None and age <= limit


def utc_now_text() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_disk(row: dict) -> bool:
    return (row.get("protocol") or "") != "agent"


def format_bytes(value) -> str:
    if value is None:
        return ""
    number = float(value)
    if number >= 1_000_000_000_000:
        return f"{number / 1_000_000_000_000:.2f} TB"
    if number >= 1_000_000_000:
        return f"{number / 1_000_000_000:.1f} GB"
    if number >= 1_000_000:
        return f"{number / 1_000_000:.1f} MB"
    return f"{number:.0f} B"


def critical_warning_text(value) -> str:
    if value is None:
        return ""
    bits = int(value)
    if bits == 0:
        return "없음"
    names = [name for index, name in enumerate(CRITICAL_BITS) if bits & (1 << index)]
    return ", ".join(names) if names else str(bits)


def _num(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def temperature_of(row: dict) -> tuple[float | None, float]:
    if (row.get("protocol") or "") == "nvme":
        return _num(row.get("nvme_temperature")), NVME_TEMP_LIMIT
    return _num(row.get("smart_194_raw")), SATA_TEMP_LIMIT


def health_rows(row: dict) -> list[dict]:
    """선택 디스크의 속성 표. 주의가 참이면 화면에서 칠합니다."""
    protocol = row.get("protocol") or ""
    if protocol == "nvme":
        spare = _num(row.get("nvme_available_spare"))
        thresh = _num(row.get("nvme_available_spare_threshold"))
        used = _num(row.get("nvme_percentage_used"))
        media = _num(row.get("nvme_media_errors"))
        temp, limit = temperature_of(row)
        warning = _num(row.get("nvme_critical_warning"))
        rows = [
            ("SMART", row.get("smart_status") or "", "PASSED", (row.get("smart_status") or "") == "FAILED"),
            ("임계 경고", critical_warning_text(warning), "없음", bool(warning)),
            ("가용 예비 %", spare, thresh, spare is not None and thresh is not None and spare <= thresh),
            ("사용률 %", used, 80, used is not None and used >= 80),
            ("온도 °C", temp, limit, temp is not None and temp >= limit),
            ("경고 온도 시간", _num(row.get("nvme_warning_temp_time")), 0, (_num(row.get("nvme_warning_temp_time")) or 0) > 0),
            ("위험 온도 시간", _num(row.get("nvme_critical_comp_time")), 0, (_num(row.get("nvme_critical_comp_time")) or 0) > 0),
            ("미디어 오류", media, 0, (media or 0) > 0),
            ("오류 로그", _num(row.get("error_log_count")), 0, (_num(row.get("error_log_count")) or 0) > 0),
            ("읽기 TB", _num(row.get("nvme_data_read_tb")), "", False),
            ("쓰기 TB", _num(row.get("nvme_data_written_tb")), "", False),
            ("호스트 읽기 명령", _num(row.get("nvme_host_reads")), "", False),
            ("호스트 쓰기 명령", _num(row.get("nvme_host_writes")), "", False),
            ("컨트롤러 바쁨", _num(row.get("nvme_controller_busy_time")), "", False),
            ("전원 사이클", _num(row.get("nvme_power_cycles")), "", False),
            ("가동 시간", _num(row.get("nvme_power_on_hours")), "", False),
            ("비정상 종료", _num(row.get("nvme_unsafe_shutdowns")), "", False),
            ("셀프 테스트", _num(row.get("self_test_count")), "", False),
            ("센서 온도", ", ".join(str(item) for item in (row.get("nvme_temperature_sensors") or []) if item is not None), "", False),
        ]
        return [{"항목": name, "값": value, "기준": limit, "주의": flag} for name, value, limit, flag in rows]
    table = []
    for attr in row.get("attributes") or []:
        normalized = _num(attr.get("normalized"))
        thresh = _num(attr.get("thresh"))
        raw = _num(attr.get("raw"))
        attr_id = attr.get("id")
        low = normalized is not None and thresh is not None and thresh > 0 and normalized <= thresh
        sector = attr_id in (5, 187, 197, 198) and raw is not None and raw > 0
        table.append(
            {
                "ID": attr_id,
                "이름": attr.get("name") or "",
                "정규화": normalized,
                "최악": _num(attr.get("worst")),
                "임계": thresh,
                "raw": raw,
                "플래그": attr.get("flags") or "",
                "주의": low or sector,
            }
        )
    return table


def estimate_endurance(reports: list[dict]) -> dict:
    """percentage_used 기울기로 남은 수명을 추정합니다. 추정치입니다."""
    points = []
    for row in reports:
        used = _num(row.get("nvme_percentage_used"))
        written = _num(row.get("nvme_data_written_tb"))
        when = parse_time(row.get("received_at") or row.get("collected_at"))
        if used is None or written is None or when is None:
            continue
        points.append((when, used, written))
    if not points:
        return {"ok": False, "reason": "사용률과 쓰기량 이력이 없습니다."}
    latest_used = points[-1][1]
    latest_written = points[-1][2]
    if len(points) < 2:
        return {"ok": False, "reason": "사용률 이력이 두 시점 미만입니다.", "percentage_used": latest_used, "written_tb": latest_written}
    start, end = points[0], points[-1]
    hours = (end[0] - start[0]).total_seconds() / 3600.0
    if hours <= 0:
        return {"ok": False, "reason": "두 시점의 시간이 같습니다.", "percentage_used": latest_used, "written_tb": latest_written}
    delta = end[1] - start[1]
    if delta <= 0:
        return {"ok": False, "reason": "사용률이 늘지 않아 기울기가 없습니다.", "percentage_used": latest_used, "written_tb": latest_written}
    rate = delta / hours
    remaining_pct = max(0.0, 100.0 - end[1])
    hours_left = remaining_pct / rate
    tbw = end[2] / (end[1] / 100.0) if end[1] > 0 else None
    remaining_tb = tbw * remaining_pct / 100.0 if tbw is not None else None
    return {
        "ok": True,
        "percentage_used": end[1],
        "written_tb": end[2],
        "percent_per_day": rate * 24.0,
        "days_left": hours_left / 24.0,
        "tbw_tb": tbw,
        "remaining_tb": remaining_tb,
    }


def write_intervals(reports: list[dict]) -> list[dict]:
    """이웃한 보고 사이의 읽기/쓰기 증가량. 카운터가 줄면 비웁니다."""
    rows = []
    previous = None
    for row in reports:
        when = parse_time(row.get("received_at") or row.get("collected_at"))
        written = _num(row.get("nvme_data_written_tb"))
        read = _num(row.get("nvme_data_read_tb"))
        if previous and when is not None:
            delta_w = None if written is None or previous["written"] is None else written - previous["written"]
            delta_r = None if read is None or previous["read"] is None else read - previous["read"]
            if delta_w is not None and delta_w < 0:
                delta_w = None
            if delta_r is not None and delta_r < 0:
                delta_r = None
            rows.append(
                {
                    "시각": when,
                    "날짜": when.strftime("%Y-%m-%d"),
                    "쓰기_TB": delta_w,
                    "읽기_TB": delta_r,
                    "누적쓰기_TB": written,
                    "누적읽기_TB": read,
                }
            )
        if when is not None:
            previous = {"when": when, "written": written, "read": read}
    return rows


def daily_writes(intervals: list[dict]) -> list[dict]:
    frame = pd.DataFrame(intervals)
    if frame.empty:
        return []
    grouped = frame.groupby("날짜", as_index=False)[["쓰기_TB", "읽기_TB"]].sum(min_count=1)
    return grouped.to_dict(orient="records")


def _event(when, row: dict, kind: str, detail: str) -> dict:
    return {
        "시각": when,
        "설비": row.get("facility") or "",
        "PC": row.get("hostname") or "",
        "장치": row.get("serial") or row.get("device_id") or row.get("device") or "",
        "종류": kind,
        "내용": detail,
    }


def _transitions(reports: list[dict]) -> list[dict]:
    events = []
    previous = None
    for row in reports:
        if previous is not None:
            when = row.get("received_at") or row.get("collected_at")
            media_now, media_prev = _num(row.get("nvme_media_errors")), _num(previous.get("nvme_media_errors"))
            if media_now is not None and media_prev is not None and media_now > media_prev:
                events.append(_event(when, row, "미디어 오류", f"{media_prev:g} -> {media_now:g}"))
            err_now, err_prev = _num(row.get("error_log_count")), _num(previous.get("error_log_count"))
            if err_now is not None and err_prev is not None and err_now > err_prev:
                events.append(_event(when, row, "오류 로그", f"{err_prev:g} -> {err_now:g}"))
            spare_now, spare_prev = _num(row.get("nvme_available_spare")), _num(previous.get("nvme_available_spare"))
            if spare_now is not None and spare_prev is not None and spare_now < spare_prev:
                events.append(_event(when, row, "예비 공간", f"{spare_prev:g}% -> {spare_now:g}%"))
            status_now, status_prev = row.get("smart_status") or "", previous.get("smart_status") or ""
            if status_now and status_prev and status_now != status_prev:
                events.append(_event(when, row, "SMART 상태", f"{status_prev} -> {status_now}"))
            temp_now, limit = temperature_of(row)
            temp_prev, _limit = temperature_of(previous)
            if temp_now is not None and temp_now >= limit and (temp_prev is None or temp_prev < limit):
                events.append(_event(when, row, "온도", f"{temp_now:g}°C, 기준 {limit:g}°C"))
            warn_now = _num(row.get("nvme_warning_temp_time"))
            warn_prev = _num(previous.get("nvme_warning_temp_time"))
            if warn_now is not None and warn_prev is not None and warn_now > warn_prev:
                events.append(_event(when, row, "온도", f"경고 온도 시간 {warn_prev:g} -> {warn_now:g}"))
        previous = row
    return events


def _current_alerts(row: dict) -> list[dict]:
    if not is_disk(row):
        return []
    when = row.get("received_at") or row.get("collected_at")
    events = []
    if (row.get("smart_status") or "") == "FAILED":
        events.append(_event(when, row, "SMART 상태", "현재 SMART FAILED"))
    warning = _num(row.get("nvme_critical_warning"))
    if warning and warning > 0:
        events.append(_event(when, row, "임계 경고", critical_warning_text(warning)))
    spare, thresh = _num(row.get("nvme_available_spare")), _num(row.get("nvme_available_spare_threshold"))
    if spare is not None and thresh is not None and spare <= thresh:
        events.append(_event(when, row, "예비 공간", f"현재 {spare:g}% <= 임계 {thresh:g}%"))
    media = _num(row.get("nvme_media_errors"))
    if media and media > 0:
        events.append(_event(when, row, "미디어 오류", f"현재 {media:g}"))
    for column, label in (("smart_5_raw", "재할당"), ("smart_197_raw", "보류 섹터"), ("smart_198_raw", "보정 불가"), ("smart_187_raw", "보고된 오류")):
        value = _num(row.get(column))
        if value and value > 0:
            events.append(_event(when, row, "SATA 속성", f"{label} {value:g}"))
    temp, limit = temperature_of(row)
    if temp is not None and ((row.get("protocol") == "nvme" and temp >= limit) or (row.get("protocol") != "nvme" and temp > limit)):
        events.append(_event(when, row, "온도", f"현재 {temp:g}°C, 기준 {limit:g}°C"))
    return events


def build_alerts(devices: list[dict], histories: dict[str, list[dict]], now) -> list[dict]:
    events = []
    by_host: dict[str, list[dict]] = {}
    for row in devices:
        by_host.setdefault(row.get("hostname") or "", []).append(row)
    for hostname, rows in by_host.items():
        newest = max(rows, key=lambda item: item.get("received_at") or "")
        if not is_online(newest.get("received_at"), now):
            events.append(_event(newest.get("received_at"), newest, "오프라인", f"{hostname} 마지막 수신이 {OFFLINE_MINUTES}분을 넘었습니다."))
    groups: dict[tuple, list[dict]] = {}
    for row in devices:
        if not is_disk(row) or not row.get("device"):
            continue
        groups.setdefault((row.get("hostname") or "", row.get("device")), []).append(row)
    for (hostname, path), rows in groups.items():
        serials = sorted({row.get("serial") or "" for row in rows if row.get("serial")})
        if len(serials) > 1:
            newest = max(rows, key=lambda item: item.get("received_at") or "")
            events.append(_event(newest.get("received_at"), newest, "디스크 교체", f"{hostname} {path} 시리얼 {', '.join(serials)}"))
    for row in devices:
        events.extend(_current_alerts(row))
        events.extend(_transitions(histories.get(row.get("device_id") or "", [])))
    events.sort(key=lambda item: str(item.get("시각") or ""), reverse=True)
    return events
