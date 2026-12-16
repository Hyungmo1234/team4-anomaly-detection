"""실제 수집 설비. 샘플 재생과 섞지 않습니다."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.fleet_detail import (
    OFFLINE_MINUTES,
    build_alerts,
    critical_warning_text,
    daily_writes,
    estimate_endurance,
    format_bytes,
    health_rows,
    is_disk,
    is_online,
    temperature_of,
    utc_now_text,
    write_intervals,
)
from src.fleet_model import TEMP_LIMIT_C, fit_fleet, load_monitor_frame, ml_level, nvme_status, rule_reason
from src.ui_shell import kpi_row, plot_fig

DB_REL = "data/fleet.sqlite"
SAMPLE_SET = "샘플 설비(Backblaze 재생)"


@st.cache_resource(show_spinner=False)
def _fitted():
    return fit_fleet(load_monitor_frame())


def _get_json(url: str, timeout: float = 4.0):
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None
    if isinstance(payload, dict):
        return payload
    return None


def _guide(title: str, db_path: str | None = None) -> None:
    where = db_path or f"저장소의 {DB_REL}"
    st.warning(title)
    st.markdown(
        f"""
수집 기록은 SQLite `{where}` 입니다. `set FLEET_DB=D:\\fleet\\fleet.sqlite` 또는 `--db` 로 바꿉니다.

중앙 PC에서 `py -3 collector\\server.py --host 0.0.0.0 --port 8000` 을 실행합니다.
시설 PC에서는 `agent\\install_agent_task.bat` 을 더블클릭하면 창 없이 5분마다 보냅니다. 한 번은 `agent\\run_agent.bat` 입니다.

샘플 설비는 위의 **{SAMPLE_SET}** 에서 따로 엽니다.
"""
    )


def _annotate(devices: list[dict], warn: float, danger: float, model) -> list[dict]:
    disks = [device for device in devices if is_disk(device)]
    sata = [device for device in disks if (device.get("protocol") or "") != "nvme"]
    scores: dict[str, tuple[float, float]] = {}
    if sata and model is not None:
        frame = pd.DataFrame(sata)
        frame["serial_number"] = frame.get("serial", pd.Series(dtype=str)).fillna("").astype(str)
        frame["date"] = pd.Timestamp("1970-01-01")
        scored = model.score_frame(frame)
        for device, score in zip(sata, scored.itertuples(index=False)):
            scores[str(device.get("device_id"))] = (float(score.ml_prob), float(score.anomaly_score))
    rows = []
    for device in disks:
        protocol = device.get("protocol") or "unknown"
        if protocol == "nvme":
            level, reason = nvme_status(device)
            ml, prob, anomaly, rule = "모델 대상 아님(NVMe)", None, None, level
        else:
            found = scores.get(str(device.get("device_id")))
            prob = None if found is None else found[0]
            anomaly = None if found is None else found[1]
            ml = ml_level(prob, warn, danger) if prob is not None else ""
            reason = rule_reason(pd.Series(device), TEMP_LIMIT_C)
            rule = "주의" if reason else "정상"
        rows.append({**device, "ml": ml, "prob": prob, "anomaly": anomaly, "rule": rule, "reason": reason})
    return rows


def _histories(url: str, device_ids: list[str]) -> dict[str, list[dict]]:
    def one(device_id: str):
        payload = _get_json(url.rstrip("/") + "/history/" + urllib.request.quote(device_id, safe=""))
        reports = (payload or {}).get("reports") or []
        return device_id, reports

    if not device_ids:
        return {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(one, device_ids))


def _gauge(value: float | None, title: str, upper: float, threshold: float | None) -> None:
    if value is None:
        st.caption(f"{title}: 값 없음")
        return
    gauge = {"axis": {"range": [0, upper]}, "bar": {"color": "#1f6f8b"}}
    if threshold is not None:
        gauge["threshold"] = {"line": {"color": "#b42318", "width": 3}, "thickness": 0.8, "value": threshold}
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title}, gauge=gauge))
    fig.update_layout(height=210, margin=dict(l=16, r=16, t=48, b=8), template="plotly_white")
    plot_fig(fig)


def _paint(frame: pd.DataFrame):
    if frame.empty or "주의" not in frame.columns:
        return frame

    def paint_row(row: pd.Series) -> list[str]:
        color = "background-color: #fde8e6" if bool(row["주의"]) else ""
        return [color] * len(row)

    return frame.style.apply(paint_row, axis=1)


def _line(frame: pd.DataFrame, columns: tuple[str, ...], title: str) -> None:
    present = [column for column in columns if column in frame.columns and frame[column].notna().any()]
    if not present or "받은 시각" not in frame.columns:
        return
    long = frame.melt(id_vars=["받은 시각"], value_vars=present, var_name="항목", value_name="값").dropna(subset=["값"])
    if long.empty:
        return
    fig = px.line(long, x="받은 시각", y="값", color="항목")
    fig.update_layout(title=title, height=320, template="plotly_white")
    plot_fig(fig)


def render_collected(url: str, warn: float, danger: float) -> None:
    health = _get_json(url.rstrip("/") + "/health")
    if not health or not health.get("ok"):
        _guide(f"수집 서버에 연결하지 못했습니다 ({url}). 이 화면에는 샘플 디스크를 넣지 않습니다.")
        return
    db_path = str(health.get("db_path") or f"저장소의 {DB_REL}")
    st.caption(f"이 서버의 SQLite: {db_path}. 15분 넘게 보고가 없으면 오프라인입니다.")
    payload = _get_json(url.rstrip("/") + "/devices")
    if payload is None:
        _guide(f"장치 목록을 받지 못했습니다 ({url}). 이 화면에는 샘플 디스크를 넣지 않습니다.", db_path)
        return
    devices = payload.get("devices") or []
    if not devices:
        _guide("수집 서버는 응답했지만 아직 보고가 없습니다.", db_path)
        return
    now = utc_now_text()
    needs_model = any(is_disk(device) and (device.get("protocol") or "") != "nvme" for device in devices)
    model = None
    if needs_model:
        with st.spinner("7일 고장 모델과 고립 숲을 준비합니다."):
            model, _scored = _fitted()
    annotated = _annotate(devices, warn, danger, model)
    names = sorted({(device.get("facility") or "미지정") for device in annotated})
    options = ["전체", *names]
    if st.session_state.get("fleet_live_facility") not in options:
        st.session_state["fleet_live_facility"] = "전체"
    facility = st.selectbox("설비", options, key="fleet_live_facility")
    chosen = annotated if facility == "전체" else [device for device in annotated if (device.get("facility") or "미지정") == facility]
    host_rows = [
        device
        for device in devices
        if facility == "전체" or (device.get("facility") or "미지정") == facility
    ]
    online_hosts = set()
    offline_hosts = set()
    for hostname in {row.get("hostname") or "" for row in host_rows}:
        latest = max((row.get("received_at") or "" for row in host_rows if (row.get("hostname") or "") == hostname), default="")
        (online_hosts if is_online(latest, now) else offline_hosts).add(hostname)
    warnings = 0
    for device in chosen:
        if device.get("rule") in ("주의", "위험") or device.get("ml") in ("주의", "위험") or device.get("smart_status") == "FAILED":
            warnings += 1
    kpi_row(
        [
            ("PC", f"{len(online_hosts) + len(offline_hosts):,}"),
            ("디스크", f"{len(chosen):,}"),
            ("온라인", f"{len(online_hosts):,}"),
            ("오프라인", f"{len(offline_hosts):,}"),
            ("경고", f"{warnings:,}"),
        ]
    )
    st.caption("NVMe는 HDD 모델 대상이 아닙니다. 등급은 예비 공간, 사용률, 미디어 오류, 온도 규칙만 봅니다. SATA는 그 옆에 7일 확률을 둡니다.")
    histories = _histories(url, [str(device.get("device_id")) for device in chosen if device.get("device_id")])
    alerts = build_alerts(host_rows, histories, now)
    _pc_cards(chosen, host_rows, now)
    _comparison(chosen)
    st.subheader("경보")
    if alerts:
        st.dataframe(pd.DataFrame(alerts), hide_index=True, width="stretch")
    else:
        st.caption("새 미디어 오류, 온도 초과, SMART 상태 변화, 예비 공간 하락, 디스크 교체, 오프라인이 없습니다.")
    if not chosen:
        st.info("이 설비에 디스크 보고가 없습니다. 에이전트만 살아 있을 수 있습니다.")
        return
    labels = [f"{device.get('hostname')} · {device.get('model') or device.get('serial')}" for device in chosen]
    if st.session_state.get("fleet_live_pick") not in labels:
        st.session_state["fleet_live_pick"] = labels[0]
    label = st.selectbox("디스크", labels, key="fleet_live_pick")
    device = chosen[labels.index(label)]
    _disk_detail(device, histories.get(str(device.get("device_id")), []), model)


def _pc_cards(disks: list[dict], host_rows: list[dict], now: str) -> None:
    st.subheader("PC")
    by_host: dict[str, list[dict]] = {}
    for row in host_rows:
        by_host.setdefault(row.get("hostname") or "", []).append(row)
    for hostname, rows in sorted(by_host.items()):
        latest = max(rows, key=lambda item: item.get("received_at") or "")
        host = latest.get("host") or {}
        state = "온라인" if is_online(latest.get("received_at"), now) else f"오프라인 ({OFFLINE_MINUTES}분+)"
        with st.container(border=True):
            st.markdown(f"**{hostname or '이름 없음'}** · {latest.get('facility') or '미지정'} · {state}")
            bits = [host.get("os") or "", f"Python {host.get('python')}" if host.get("python") else "", f"에이전트 {host.get('agent_version')}" if host.get("agent_version") else ""]
            uptime = host.get("uptime_sec")
            if isinstance(uptime, (int, float)):
                bits.append(f"가동 {uptime / 3600:.1f}시간")
            st.caption(" · ".join(bit for bit in bits if bit) or "호스트 정보는 에이전트 0.2.0부터 함께 옵니다.")
            usage = host.get("disks") or []
            if usage:
                cols = st.columns(min(4, len(usage)))
                for index, item in enumerate(usage[:4]):
                    total = item.get("total") or 0
                    used = item.get("used") or 0
                    pct = (used / total * 100) if total else 0
                    cols[index].metric(str(item.get("path") or "디스크"), f"{pct:.0f}%", format_bytes(item.get("free")) + " 남음")
            own = [disk for disk in disks if (disk.get("hostname") or "") == hostname]
            if not own:
                st.caption("이 PC의 디스크 보고가 없습니다.")
                continue
            for disk in own:
                spare = disk.get("nvme_available_spare")
                used = disk.get("nvme_percentage_used")
                temp, _limit = temperature_of(disk)
                life = None if used is None else max(0.0, 100.0 - float(used))
                st.write(
                    f"{disk.get('model') or disk.get('protocol')} · {disk.get('serial') or ''} · "
                    f"{disk.get('smart_status') or '상태 없음'} · 규칙 {disk.get('rule')} · ML {disk.get('ml')}"
                )
                left, mid, right = st.columns(3)
                with left:
                    _gauge(life, "남은 수명 %", 100, 20)
                with mid:
                    _gauge(None if spare is None else float(spare), "예비 공간 %", 100, None if disk.get("nvme_available_spare_threshold") is None else float(disk["nvme_available_spare_threshold"]))
                with right:
                    _gauge(temp, "온도 °C", 100, _limit)


def _comparison(disks: list[dict]) -> None:
    st.subheader("디스크 비교")
    rows = []
    for disk in disks:
        temp, _limit = temperature_of(disk)
        rows.append(
            {
                "설비": disk.get("facility") or "",
                "PC": disk.get("hostname") or "",
                "모델": disk.get("model") or "",
                "시리얼": disk.get("serial") or "",
                "종류": disk.get("protocol") or "",
                "용량": format_bytes(disk.get("capacity_bytes")),
                "인터페이스": disk.get("interface") or "",
                "형태": disk.get("form_factor") or disk.get("media_kind") or "",
                "SMART": disk.get("smart_status") or "",
                "온도": temp,
                "예비 %": disk.get("nvme_available_spare"),
                "사용률 %": disk.get("nvme_percentage_used"),
                "쓰기 TB": disk.get("nvme_data_written_tb"),
                "미디어 오류": disk.get("nvme_media_errors"),
                "가동 시간": disk.get("nvme_power_on_hours") or disk.get("smart_9_raw"),
                "ML": disk.get("ml"),
                "ML 확률": None if disk.get("prob") is None else round(float(disk["prob"]), 3),
                "규칙": disk.get("rule"),
                "수신": disk.get("received_at") or "",
            }
        )
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button(
        "비교표 CSV",
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="fleet_disks.csv",
        mime="text/csv",
    )


def _disk_detail(device: dict, reports: list[dict], model) -> None:
    st.subheader(f"{device.get('model') or '디스크'} · {device.get('serial') or ''}")
    identity = [
        ("펌웨어", device.get("firmware")),
        ("용량", format_bytes(device.get("capacity_bytes"))),
        ("인터페이스", device.get("interface")),
        ("형태", device.get("form_factor") or device.get("media_kind")),
        ("회전", device.get("rotation_rate")),
        ("smartctl", device.get("smartctl_version")),
        ("셀프 테스트", device.get("self_test_count")),
        ("오류 로그", device.get("error_log_count")),
        ("임계 경고", critical_warning_text(device.get("nvme_critical_warning"))),
    ]
    st.caption(" · ".join(f"{name} {value}" for name, value in identity if value not in (None, "")))
    if device.get("protocol") == "nvme":
        st.info("모델 대상 아님(NVMe). 7일 고장 모델은 쓰지 않고 규칙만 봅니다. 규칙 " + str(device.get("rule")) + (f" · {device.get('reason')}" if device.get("reason") else ""))
    else:
        prob = device.get("prob")
        st.write(
            f"ML {device.get('ml')}"
            + (f" (확률 {prob:.2f})" if prob is not None else "")
            + (f", 이상 점수 {float(device['anomaly']):.3f}" if device.get("anomaly") is not None else "")
            + f", 규칙 {device.get('rule')}"
            + (f" · {device.get('reason')}" if device.get("reason") else "")
        )
        if model is not None:
            st.caption(f"이상 점수 참고 기준 {model.anomaly_cut:.3f}. 실시간 한 점은 7일 차분이 없어 0으로 둡니다.")
    table = pd.DataFrame(health_rows(device))
    st.markdown("**SMART**")
    if table.empty:
        st.caption("속성 표가 없습니다. 에이전트를 다시 받으면 채워집니다.")
    else:
        st.dataframe(_paint(table), hide_index=True, width="stretch")
    if not reports:
        st.caption("이력이 없습니다.")
        return
    hist = pd.DataFrame(reports)
    hist["받은 시각"] = pd.to_datetime(hist["received_at"], utc=True, errors="coerce")
    _line(hist, ("nvme_temperature", "smart_194_raw"), "온도")
    _line(hist, ("nvme_data_read_tb", "nvme_data_written_tb"), "누적 읽기/쓰기 TB")
    _line(hist, ("nvme_power_on_hours", "smart_9_raw"), "가동 시간")
    _line(hist, ("nvme_unsafe_shutdowns", "nvme_media_errors", "error_log_count"), "비정상 종료·오류")
    intervals = write_intervals(reports)
    daily = daily_writes(intervals)
    if daily:
        daily_frame = pd.DataFrame(daily)
        st.markdown("**구간 쓰기 (추정)**")
        st.caption("이웃한 보고의 누적 쓰기 차이입니다. 카운터가 줄면 그 구간은 비웁니다.")
        fig = px.bar(daily_frame, x="날짜", y="쓰기_TB", labels={"쓰기_TB": "쓰기 TB"})
        fig.update_layout(title="하루 쓰기", height=280, template="plotly_white")
        plot_fig(fig)
        st.dataframe(daily_frame, hide_index=True, width="stretch")
    estimate = estimate_endurance(reports)
    if device.get("protocol") == "nvme":
        st.markdown("**남은 수명 추정**")
        if estimate.get("ok"):
            st.info(
                f"추정입니다. 사용률 {estimate['percentage_used']:.1f}%, 누적 쓰기 {estimate['written_tb']:.3f} TB. "
                f"하루 약 {estimate['percent_per_day']:.3f}%p 증가하면 100%까지 약 {estimate['days_left']:.0f}일. "
                f"이 기울기로 본 총 쓰기 한도는 약 {estimate['tbw_tb']:.2f} TB, 남은 쓰기는 약 {estimate['remaining_tb']:.2f} TB."
            )
        else:
            st.caption("추정하지 못했습니다. " + str(estimate.get("reason") or ""))
    st.download_button(
        "이 디스크 이력 CSV",
        data=pd.DataFrame(reports).drop(columns=["raw_json"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{device.get('serial') or 'disk'}.csv",
        mime="text/csv",
        key=f"csv-{device.get('device_id')}",
    )
    raw = reports[-1].get("raw_json")
    with st.expander("원본 JSON"):
        st.json(raw if isinstance(raw, (dict, list)) else {"raw": raw})
