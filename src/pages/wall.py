"""실제 수집 설비의 관제 벽. 상세 페이지는 건드리지 않습니다."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from datetime import timedelta
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.fleet_detail import is_disk, utc_now_text
from src.fleet_model import fit_fleet, load_monitor_frame, ml_level
from src.ui_shell import plot_fig
from src.wall_board import (
    ALARM_KEYS,
    SEVERITY_SCALE,
    build_wall,
    empty_board,
    group_tiles,
    kst_clock,
    prefer_tiles,
)

REAL_SET = "실제 수집 설비"
SAMPLE_SET = "샘플 설비(Backblaze 재생)"
TILE_LIMIT = 48
GAUGE_LIMIT = 9
STATUS_CLASS = {"정상": "ok", "주의": "warn", "위험": "bad", "오프라인": "off"}


@st.cache_resource(show_spinner="7일 모델을 준비합니다.")
def _fitted():
    return fit_fleet(load_monitor_frame())


def _get_json(url: str, timeout: float = 3.0):
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _css() -> None:
    st.markdown(
        """
        <style>
        header[data-testid="stHeader"] { height: 0; visibility: hidden; }
        footer { display: none; }
        [data-testid="stMain"] .block-container { padding-top: 0.6rem; max-width: 100%; }
        [data-testid="stAppViewContainer"] { background: #0b1220; }
        [data-testid="stMain"] { background: #0b1220; color: #e7eef8; }
        [data-testid="stMain"] p,
        [data-testid="stMain"] label,
        [data-testid="stMain"] .stCaption,
        [data-testid="stMain"] [data-testid="stCaptionContainer"] { color: #d5e2f2; }
        section[data-testid="stSidebar"] { background: #f8fafc !important; }
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] a { color: #1c2833 !important; }
        .wall-title { font-size: 1.6rem; font-weight: 700; letter-spacing: 0.04em; color: #f4f8fd; }
        .wall-banner { background: #8f1d1d; color: #fff; padding: 0.7rem 1rem; border-radius: 10px; font-weight: 700; margin: 0.4rem 0 0.8rem; }
        .wall-empty { background: #172033; color: #d5e2f2; padding: 0.8rem 1rem; border-radius: 10px; }
        .wall-top { display: flex; gap: 16px; align-items: stretch; flex-wrap: wrap; margin-bottom: 10px; }
        .clock { width: 168px; background: #121a2b; border-radius: 14px; padding: 8px 8px 10px; text-align: center; }
        .face { position: relative; width: 132px; height: 132px; margin: 0 auto; border-radius: 50%;
                background: radial-gradient(circle at 50% 50%, #1c283c 62%, #0b1220 63%); border: 2px solid #8ea0b8; }
        .hand { position: absolute; left: 50%; bottom: 50%; transform-origin: 50% 100%; border-radius: 4px; }
        .hand.hour { width: 5px; height: 36px; margin-left: -2.5px; background: #f4f8fd; transform: rotate(var(--hour)); animation: sweep-h 43200s linear infinite; }
        .hand.minute { width: 3px; height: 50px; margin-left: -1.5px; background: #d5e2f2; transform: rotate(var(--minute)); animation: sweep-m 3600s linear infinite; }
        .hand.second { width: 2px; height: 58px; margin-left: -1px; background: #e45959; transform: rotate(var(--second)); animation: sweep-s 60s linear infinite; }
        .cap { position: absolute; width: 10px; height: 10px; left: 61px; top: 61px; background: #f4f8fd; border-radius: 50%; }
        @keyframes sweep-h { to { transform: rotate(calc(var(--hour) + 360deg)); } }
        @keyframes sweep-m { to { transform: rotate(calc(var(--minute) + 360deg)); } }
        @keyframes sweep-s { to { transform: rotate(calc(var(--second) + 360deg)); } }
        .digital { margin-top: 6px; font-variant-numeric: tabular-nums; font-size: 0.78rem; color: #f4f8fd; }
        .counters, .alarms { display: flex; gap: 8px; flex-wrap: wrap; flex: 1; }
        .count, .alarm { min-width: 108px; flex: 1; border-radius: 12px; padding: 8px 10px; background: #172033; }
        .count b, .alarm b { display: block; font-size: 1.8rem; line-height: 1.1; }
        .count span, .alarm span { font-size: 0.85rem; }
        .count.all b { color: #9ec1ff; } .count.ok b { color: #7dcea0; } .count.warn b { color: #f0b429; }
        .count.bad b { color: #ff8a80; } .count.off b { color: #b0bec5; }
        .alarm.hot { background: #8f1d1d; } .alarm.calm { background: #146c43; }
        .alarm.hot b, .alarm.calm b, .alarm.hot span, .alarm.calm span { color: #fff; }
        .group { margin: 8px 0 14px; }
        .group h3 { margin: 0 0 8px; font-size: 1rem; color: #9fb4cc; }
        .tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 10px; }
        .tile { border-radius: 12px; padding: 12px 14px; min-height: 118px; }
        .tile .state { font-size: 1.45rem; font-weight: 800; }
        .tile .model { font-size: 1.02rem; font-weight: 700; margin-top: 2px; }
        .tile .meta, .tile .age { opacity: 0.92; font-size: 0.85rem; }
        .tile.ok { background: #146c43; color: #f3fff8; }
        .tile.warn { background: #e0b333; color: #1d1604; }
        .tile.bad { background: #c62828; color: #fff5f5; }
        .tile.off { background: #4b5568; color: #eef2f6; }
        .gauges { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }
        .gcard { background: #121a2b; border-radius: 12px; padding: 8px 10px 12px; min-width: 0; }
        .ghead { color: #d5e2f2; font-weight: 700; margin-bottom: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .grow { display: flex; justify-content: space-between; gap: 8px; }
        .gauge { flex: 1 1 0; min-width: 0; text-align: center; color: #f4f8fd; }
        .gauge svg { width: 100%; height: auto; display: block; }
        .gauge .gv { font-size: 1.35rem; font-weight: 800; line-height: 1; }
        .gauge .gu, .gauge .gl { font-size: 0.75rem; color: #9fb4cc; overflow-wrap: anywhere; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _banner(text: str) -> None:
    st.markdown(f'<div class="wall-banner">{escape(text)}</div>', unsafe_allow_html=True)


def _clock_html(now) -> str:
    clock = kst_clock(now)
    return (
        f'<div class="clock" style="--hour:{clock["hour"]:.2f}deg;--minute:{clock["minute"]:.2f}deg;--second:{clock["second"]:.2f}deg">'
        '<div class="face"><div class="hand hour"></div><div class="hand minute"></div>'
        f'<div class="hand second"></div><div class="cap"></div></div><div class="digital">{escape(clock["digital"])}</div></div>'
    )


def _arc(cx: float, cy: float, radius: float, start: float, end: float, color: str, width: float) -> str:
    if end <= start:
        return ""
    steps = 16
    points = []
    for index in range(steps + 1):
        deg = start + (end - start) * index / steps
        rad = math.radians(deg)
        points.append(f"{cx + radius * math.cos(rad):.1f},{cy - radius * math.sin(rad):.1f}")
    return f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>'


def _gauge_svg(spec: dict, size: int = 120) -> str:
    value = spec.get("value")
    low, high = float(spec["min"]), float(spec["max"])
    span = high - low if high > low else 1.0
    cx, cy, radius = size / 2, size * 0.62, size * 0.36
    parts = []
    for start, end, color in spec.get("bands") or []:
        a0 = 180 - (max(low, start) - low) / span * 180
        a1 = 180 - (min(high, end) - low) / span * 180
        parts.append(_arc(cx, cy, radius, min(a0, a1), max(a0, a1), color, max(8, size * 0.08)))
    if value is not None:
        frac = min(1.0, max(0.0, (float(value) - low) / span))
        deg = 180 - frac * 180
        rad = math.radians(deg)
        x2, y2 = cx + radius * 0.78 * math.cos(rad), cy - radius * 0.78 * math.sin(rad)
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#f4f8fd" stroke-width="2"/>')
    parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#f4f8fd"/>')
    shown = "—" if value is None else (f"{float(value):.0f}" if span >= 10 else f"{float(value):.2f}")
    svg = f'<svg viewBox="0 0 {size:.0f} {size * 0.72:.0f}" width="{size}" height="{size * 0.72:.0f}">{"".join(parts)}</svg>'
    return (
        f'<div class="gauge">{svg}<div class="gv">{shown}</div>'
        f'<div class="gu">{escape(str(spec.get("unit") or ""))}</div>'
        f'<div class="gl">{escape(str(spec.get("label") or ""))}</div></div>'
    )


def _header(board: dict, now) -> None:
    counts = board["counts"]
    alarms = board["alarms"]
    bits = [
        ("all", "전체 디스크", counts["전체"]),
        ("ok", "정상", counts["정상"]),
        ("warn", "주의", counts["주의"]),
        ("bad", "위험", counts["위험"]),
        ("off", "오프라인", counts["오프라인"]),
    ]
    counters = "".join(f'<div class="count {kind}"><b>{value}</b><span>{label}</span></div>' for kind, label, value in bits)
    alarm_html = []
    for name in ALARM_KEYS:
        value = int(alarms.get(name) or 0)
        kind = "hot" if value > 0 else "calm"
        alarm_html.append(f'<div class="alarm {kind}"><b>{value}</b><span>{escape(name)}</span></div>')
    st.markdown(
        f'<div class="wall-top">{_clock_html(now)}<div class="counters">{counters}</div></div>'
        f'<div class="alarms">{"".join(alarm_html)}</div>',
        unsafe_allow_html=True,
    )


def _severity_bar(board: dict) -> None:
    st.markdown("**Problems by severity**")
    fig = go.Figure()
    for key, label, color in SEVERITY_SCALE:
        fig.add_bar(
            x=[board["severity"].get(key, 0)],
            y=["문제"],
            name=f"{label} {board['severity'].get(key, 0)}",
            orientation="h",
            marker_color=color,
            hovertemplate="%{x}<extra>" + label + "</extra>",
        )
    fig.update_layout(
        barmode="stack",
        height=128,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d5e2f2", size=12),
        margin=dict(l=4, r=4, t=4, b=4),
        legend=dict(orientation="h", yanchor="top", y=-0.35),
        xaxis=dict(visible=False, range=[0, max(1, sum(board["severity"].values()))]),
        yaxis=dict(visible=False),
    )
    plot_fig(fig)


def _tiles(board: dict, show_empty: bool = True) -> None:
    shown = prefer_tiles(board["tiles"], TILE_LIMIT)
    hidden = len(board["tiles"]) - len(shown)
    if hidden > 0:
        st.caption(f"타일은 위험·오프라인·주의 순으로 {len(shown)}대만 그립니다. 집계에는 {len(board['tiles'])}대가 모두 들어 있습니다.")
    if not shown:
        if show_empty:
            st.markdown('<div class="wall-empty">보고된 디스크가 없습니다. 에이전트가 보내면 여기에 타일이 생깁니다.</div>', unsafe_allow_html=True)
        return
    chunks = []
    for facility, host, items in group_tiles(shown):
        cards = []
        for tile in items:
            kind = STATUS_CLASS.get(tile["status"], "off")
            cards.append(
                "<article class='tile {kind}'><div class='meta'>{fac} · {host}</div>"
                "<div class='model'>{model}</div><div class='state'>{status}</div><div class='age'>{age}</div></article>".format(
                    kind=kind,
                    fac=escape(str(tile["facility"])),
                    host=escape(str(tile["hostname"])),
                    model=escape(str(tile["model_short"])),
                    status=escape(str(tile["status"])),
                    age=escape(str(tile["age"])),
                )
            )
        chunks.append(
            f"<section class='group'><h3>{escape(facility)} · {escape(host)} · {len(items)}</h3><div class='tiles'>{''.join(cards)}</div></section>"
        )
    st.markdown("".join(chunks), unsafe_allow_html=True)


def _gauges(board: dict, disk_id: str) -> None:
    st.markdown("**게이지**")
    st.caption("온도는 °C, 수명은 남은 비율입니다. NVMe 위험 게이지는 HDD 모델이 아니라 규칙 점수이고 모델 대상 아님(NVMe)이라고 적습니다.")
    if disk_id and disk_id != "전체":
        chosen = [tile for tile in board["tiles"] if tile["id"] == disk_id]
        size = 210
    else:
        chosen = prefer_tiles(board["tiles"], GAUGE_LIMIT)
        size = 116
        if len(board["tiles"]) > len(chosen):
            st.caption(f"전체에서는 상태가 나쁜 {len(chosen)}대의 게이지를 앞에 둡니다.")
    if not chosen:
        st.caption("그릴 게이지가 없습니다.")
        return
    cards = []
    for tile in chosen:
        gauges = tile["gauges"]
        row = "".join(_gauge_svg(gauges[name], size) for name in ("temp", "wear", "risk"))
        cards.append(
            f"<div class='gcard'><div class='ghead'>{escape(tile['hostname'])} · {escape(tile['model_short'])} · {escape(tile['status'])}</div><div class='grow'>{row}</div></div>"
        )
    st.markdown(f"<div class='gauges'>{''.join(cards)}</div>", unsafe_allow_html=True)


def _score_live(devices: list[dict], warn: float, danger: float) -> list[dict]:
    disks = [device for device in devices if is_disk(device)]
    sata = [device for device in disks if (device.get("protocol") or "") != "nvme"]
    scores: dict[str, tuple[float, float, float]] = {}
    if sata:
        model, _scored = _fitted()
        frame = pd.DataFrame(sata)
        frame["serial_number"] = frame.get("serial", pd.Series(dtype=str)).fillna("").astype(str)
        frame["date"] = pd.Timestamp("1970-01-01")
        scored = model.score_frame(frame)
        for device, score in zip(sata, scored.itertuples(index=False)):
            scores[str(device.get("device_id"))] = (float(score.ml_prob), float(score.anomaly_score), float(model.anomaly_cut))
    rows = []
    for device in disks:
        extra = dict(device)
        found = scores.get(str(device.get("device_id")))
        if (device.get("protocol") or "") == "nvme":
            extra["ml"] = "모델 대상 아님(NVMe)"
        elif found:
            extra["prob"] = found[0]
            extra["ml"] = ml_level(found[0], warn, danger)
            extra["anomaly"] = found[1]
            extra["anomaly_cut"] = found[2]
        rows.append(extra)
    return rows


def _sample_rows(day: pd.Timestamp, facility: str, warn: float, danger: float) -> tuple[list[dict], object]:
    model, scored = _fitted()
    dates = pd.to_datetime(scored["date"]).dt.normalize()
    day_rows = scored.loc[dates == day.normalize()].copy()
    if facility and facility != "전체":
        day_rows = day_rows.loc[day_rows["facility"].astype(str) == facility]
    rows = []
    for record in day_rows.to_dict(orient="records"):
        rows.append(
            {
                "sample": True,
                "protocol": "sata",
                "facility": record.get("facility") or "미지정",
                "hostname": "샘플",
                "model": "" if record.get("model") is None or pd.isna(record.get("model")) else str(record.get("model")),
                "serial": str(record.get("serial_number") or ""),
                "device_id": str(record.get("serial_number") or ""),
                "collected_at": pd.Timestamp(record.get("date")).date().isoformat() if record.get("date") is not None else "",
                "smart_5_raw": record.get("smart_5_raw"),
                "smart_187_raw": record.get("smart_187_raw"),
                "smart_194_raw": record.get("smart_194_raw"),
                "smart_197_raw": record.get("smart_197_raw"),
                "smart_198_raw": record.get("smart_198_raw"),
                "prob": float(record.get("ml_prob") or 0),
                "ml": ml_level(float(record.get("ml_prob") or 0), warn, danger),
                "anomaly": float(record.get("anomaly_score") or 0),
                "anomaly_cut": float(model.anomaly_cut),
            }
        )
    return rows, model


def _live_rows(url: str, facility: str, warn: float, danger: float) -> tuple[list[dict] | None, str]:
    health = _get_json(url.rstrip("/") + "/health")
    if not health or not health.get("ok"):
        return None, f"수집 서버에 연결하지 못했습니다 ({url})."
    payload = _get_json(url.rstrip("/") + "/devices")
    if payload is None:
        return None, f"장치 목록을 받지 못했습니다 ({url})."
    devices = payload.get("devices") or []
    if facility and facility != "전체":
        devices = [device for device in devices if (device.get("facility") or "미지정") == facility]
    return _score_live(devices, warn, danger), ""


def _scene() -> None:
    chosen = st.session_state.get("wall_set") or REAL_SET
    url = (st.session_state.get("wall_url") or "http://localhost:8000").strip()
    warn = float(st.session_state.get("fleet_warn") or 0.53)
    danger = float(st.session_state.get("fleet_danger") or max(warn, 0.69))
    if danger < warn:
        danger = warn
    now = utc_now_text()
    banner = ""
    rows: list[dict] = []
    facilities = ["전체"]
    try:
        if chosen == SAMPLE_SET:
            model, scored = _fitted()
            warn = float(st.session_state.get("fleet_warn") or model.suggested_warn)
            danger = float(st.session_state.get("fleet_danger") or model.suggested_danger)
            if danger < warn:
                danger = warn
            dates = sorted(pd.to_datetime(scored["date"]).dt.normalize().unique())
            if not len(dates):
                _banner("샘플에서 재생할 날짜가 없습니다.")
                _header(empty_board(), now)
                return
            labels = [pd.Timestamp(day).date().isoformat() for day in dates]
            if st.session_state.get("wall_day") not in labels:
                st.session_state["wall_day"] = labels[-1]
            day_label = st.selectbox("샘플 날짜", labels, key="wall_day")
            day = pd.Timestamp(day_label)
            names = sorted(scored.loc[pd.to_datetime(scored["date"]).dt.normalize() == day, "facility"].astype(str).unique())
            facilities = ["전체", *names]
            if st.session_state.get("wall_facility") not in facilities:
                st.session_state["wall_facility"] = "전체"
            facility = st.selectbox("설비", facilities, key="wall_facility")
            rows, _model = _sample_rows(day, facility, warn, danger)
        else:
            probe = _get_json(url.rstrip("/") + "/devices")
            names = sorted({(item.get("facility") or "미지정") for item in ((probe or {}).get("devices") or []) if is_disk(item)})
            facilities = ["전체", *names]
            if st.session_state.get("wall_facility") not in facilities:
                st.session_state["wall_facility"] = "전체"
            facility = st.selectbox("설비", facilities, key="wall_facility")
            loaded, banner = _live_rows(url, facility, warn, danger)
            rows = loaded or []
    except Exception as exc:
        _banner(f"관제 화면을 만들지 못했습니다. {exc.__class__.__name__}")
        _header(empty_board(), now)
        return
    board = build_wall(rows, now, warn, danger)
    labels = ["전체"] + [f"{tile['facility']} · {tile['hostname']} · {tile['model_short']}" for tile in prefer_tiles(board["tiles"], 80)]
    ids = ["전체"] + [tile["id"] for tile in prefer_tiles(board["tiles"], 80)]
    if st.session_state.get("wall_disk") not in labels:
        st.session_state["wall_disk"] = "전체"
    picked = st.selectbox("게이지 디스크", labels, key="wall_disk")
    disk_id = ids[labels.index(picked)] if picked in labels else "전체"
    if banner:
        _banner(banner)
    _header(board, now)
    _severity_bar(board)
    _gauges(board, disk_id)
    _tiles(board, show_empty=not banner)


def render() -> None:
    _css()
    st.markdown('<div class="wall-title">관제 보기</div>', unsafe_allow_html=True)
    st.caption("실제 수집 설비를 벽면 모니터용으로 봅니다. 샘플 셋은 날짜를 골라 따로 엽니다. 왼쪽 사이드바를 접으면 화면에 더 가깝습니다.")
    st.radio("설비 셋", [REAL_SET, SAMPLE_SET], horizontal=True, key="wall_set")
    cols = st.columns([2, 1])
    with cols[0]:
        st.text_input("수집 서버", value=st.session_state.get("fleet_url") or "http://localhost:8000", key="wall_url")
    with cols[1]:
        st.selectbox("새로고침", [10, 30, 60, 120, 0], index=1, format_func=lambda value: "끄기" if value == 0 else f"{value}초", key="wall_refresh")
    seconds = int(st.session_state.get("wall_refresh") if st.session_state.get("wall_refresh") is not None else 30)
    if seconds > 0:
        @st.fragment(run_every=timedelta(seconds=seconds))
        def _tick() -> None:
            _scene()

        _tick()
    else:
        _scene()
