"""설비 전체의 디스크를 한 화면에서 봅니다."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pandas as pd
import plotly.express as px
import streamlit as st

from src.fleet_model import (
    TEMP_LIMIT_C,
    explain_row,
    facility_name,
    find_early_examples,
    fit_fleet,
    level_counts,
    load_monitor_frame,
    ml_level,
    nvme_status,
    rule_reason,
)
from src.ui_shell import ensure, kpi_row, plot_fig


@st.cache_resource(show_spinner=False)
def _fitted():
    return fit_fleet(load_monitor_frame())


def _get_json(url: str, timeout: float = 2.5) -> dict | None:
    request = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _live_table(devices: list[dict], warn: float, danger: float, model) -> pd.DataFrame:
    rows = []
    sata_index = []
    sata_rows = []
    for device in devices:
        protocol = device.get("protocol") or "unknown"
        base = {
            "장치": device.get("device_id"),
            "설비": device.get("facility") or "미지정",
            "PC": device.get("hostname") or "",
            "모델": device.get("model") or "",
            "시리얼": device.get("serial") or "",
            "종류": protocol,
            "수신": device.get("collected_at") or "",
        }
        if protocol == "nvme":
            level, reason = nvme_status(device)
            base.update(
                {
                    "ML 등급": "모델 대상 아님(NVMe)",
                    "ML 확률": None,
                    "이상 점수": None,
                    "규칙": level,
                    "이유": reason or "NVMe 규칙",
                }
            )
            rows.append(base)
            continue
        sata_index.append(len(rows))
        sata_rows.append(device)
        rows.append(base)
    if sata_rows:
        frame = pd.DataFrame(sata_rows)
        frame["serial_number"] = frame.get("serial", pd.Series(dtype=str)).fillna("").astype(str)
        frame["date"] = pd.Timestamp("1970-01-01")
        scores = model.score_frame(frame)
        for offset, (pos, score) in enumerate(zip(sata_index, scores.itertuples(index=False))):
            device = sata_rows[offset]
            level = ml_level(float(score.ml_prob), warn, danger)
            reason = rule_reason(pd.Series(device), TEMP_LIMIT_C)
            rows[pos].update(
                {
                    "ML 등급": level,
                    "ML 확률": round(float(score.ml_prob), 3),
                    "이상 점수": round(float(score.anomaly_score), 3),
                    "규칙": "주의" if reason else "정상",
                    "이유": reason,
                }
            )
    return pd.DataFrame(rows)


def _render_live(url: str, warn: float, danger: float, model) -> None:
    health = _get_json(url.rstrip("/") + "/health")
    if not health or not health.get("ok"):
        st.warning(
            f"수집 서버에 연결하지 못했습니다 ({url}). "
            "가상 설비 재생은 서버 없이 Backblaze 샘플을 날짜별로 보여 줍니다."
        )
        _render_virtual(warn, danger, model, banner=False)
        return
    payload = _get_json(url.rstrip("/") + "/devices")
    devices = (payload or {}).get("devices") or []
    if payload is None:
        st.warning("장치 목록을 받지 못했습니다. 가상 설비 재생을 대신 보여 줍니다.")
        _render_virtual(warn, danger, model, banner=False)
        return
    st.caption("실시간 한 점은 7일 차분이 없어 0으로 두고 HDD 모델에 넣습니다. NVMe는 규칙만 봅니다.")
    if not devices:
        st.info("아직 보고가 없습니다. 시설 PC에서 에이전트를 실행하세요.")
        return
    table = _live_table(devices, warn, danger, model)
    counts = table["ML 등급"].value_counts() if "ML 등급" in table.columns else pd.Series(dtype=int)
    kpi_row(
        [
            ("디스크", f"{len(table):,}"),
            ("ML 주의·위험", f"{int(counts.get('주의', 0) + counts.get('위험', 0)):,}"),
            ("NVMe", f"{int((table['종류'] == 'nvme').sum()) if '종류' in table else 0:,}"),
            ("설비", f"{table['설비'].nunique() if len(table) else 0:,}"),
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")
    if table.empty:
        return
    choice = st.selectbox("드라이브", table["장치"].astype(str).tolist())
    history = _get_json(url.rstrip("/") + "/history/" + urllib.request.quote(str(choice), safe=""))
    reports = (history or {}).get("reports") or []
    if not reports:
        st.caption("이력이 없습니다.")
        return
    hist = pd.DataFrame(reports)
    hist["받은 시각"] = hist["received_at"]
    value_cols = [c for c in ("smart_5_raw", "smart_197_raw", "smart_198_raw", "smart_194_raw", "smart_9_raw", "nvme_temperature", "nvme_percentage_used") if c in hist.columns]
    if value_cols:
        long = hist.melt(id_vars=["받은 시각"], value_vars=value_cols, var_name="항목", value_name="값")
        long = long.dropna(subset=["값"])
        if not long.empty:
            fig = px.line(long, x="받은 시각", y="값", color="항목")
            fig.update_layout(title="수집 이력", height=360, template="plotly_white")
            plot_fig(fig)


def _render_virtual(warn: float, danger: float, model, banner: bool = True) -> None:
    _model, scored = _fitted()
    dates = sorted(pd.to_datetime(scored["date"]).dt.normalize().unique())
    if not len(dates):
        st.error("재생할 날짜가 없습니다.")
        return
    ensure("fleet_day", 0)
    if st.session_state.fleet_day > len(dates) - 1:
        st.session_state.fleet_day = len(dates) - 1
    buttons = st.columns(2)
    if buttons[0].button("이전 날", width="stretch"):
        st.session_state.fleet_day = max(0, int(st.session_state.fleet_day) - 1)
    if buttons[1].button("다음 날", width="stretch"):
        st.session_state.fleet_day = min(len(dates) - 1, int(st.session_state.fleet_day) + 1)
    day_index = st.slider("날짜", min_value=0, max_value=len(dates) - 1, key="fleet_day")
    day = pd.Timestamp(dates[int(day_index)])
    st.caption(f"{day.date().isoformat()} · 샘플 {scored['serial_number'].nunique():,}대 · 설비는 시리얼을 A–F로 나눈 가상 배치입니다.")
    if banner:
        st.caption("위치 열(datacenter, cluster, pod)은 이 샘플에 없어 시리얼 해시로 설비 A–F를 만들었습니다. 학습에 쓴 드라이브 점수는 낙관적일 수 있어, 조기 경보 예시는 평가 드라이브만 씁니다.")
    day_rows = scored[pd.to_datetime(scored["date"]).dt.normalize() == day].copy()
    day_rows["ML 등급"] = [ml_level(float(p), warn, danger) for p in day_rows["ml_prob"]]
    day_rows["규칙"] = day_rows["rule_flag"].map(lambda flag: "주의" if flag else "정상")
    counts = level_counts(day_rows, warn, danger)
    kpi_row(
        [
            ("정상", f"{counts['정상']:,}"),
            ("주의", f"{counts['주의']:,}"),
            ("위험", f"{counts['위험']:,}"),
            ("규칙 주의", f"{int(day_rows['rule_flag'].sum()):,}"),
        ]
    )
    facility = (
        day_rows.groupby("facility")
        .agg(디스크=("serial_number", "nunique"), ML주의=("ML 등급", lambda s: int(s.isin(["주의", "위험"]).sum())), 규칙주의=("rule_flag", "sum"))
        .reset_index()
        .rename(columns={"facility": "설비"})
        .sort_values("ML주의", ascending=False)
    )
    left, right = st.columns(2)
    with left:
        st.dataframe(facility, hide_index=True, width="stretch")
    with right:
        fig = px.bar(facility, x="설비", y="ML주의", labels={"ML주의": "ML 주의·위험"})
        fig.update_layout(title="설비별 ML 주의·위험", height=280, template="plotly_white")
        plot_fig(fig)

    examples = find_early_examples(scored, warn, limit=2)
    if examples:
        st.subheader("규칙보다 먼저 올라온 평가 드라이브")
        for example in examples:
            rule_text = "고장 전까지 규칙은 정상입니다." if not example["rule_ever_before"] else (
                f"규칙은 고장 {example['rule_days_ahead']}일 전에야 주의가 됩니다."
            )
            short = " 이 분기 기록이 짧아, 경보는 관측이 시작된 날부터입니다." if example["history_days"] <= 7 else ""
            st.info(
                f"{example['serial']} ({example['model']}, {example['facility']}) · "
                f"ML은 고장 {example['days_ahead']}일 전({example['warn_date'].date().isoformat()})에 "
                f"확률 {example['ml_prob']:.2f}로 넘었습니다. {rule_text}{short}"
            )
            match = [i for i, value in enumerate(dates) if pd.Timestamp(value) == example["warn_date"].normalize()]

            def _jump(serial: str, index: int) -> None:
                st.session_state.fleet_pick = serial
                if index >= 0:
                    st.session_state.fleet_day = index

            st.button(
                f"{example['serial']} 추세 보기",
                key=f"jump-{example['serial']}",
                on_click=_jump,
                args=(example["serial"], match[0] if match else -1),
            )
    else:
        st.caption("이 기준에서는, 규칙은 정상인데 ML만 고장 전에 넘은 평가 드라이브가 없습니다. 주의 기준을 낮추면 더 보일 수 있습니다.")

    ranking = day_rows.sort_values("ml_prob", ascending=False).head(30)
    view = ranking[
        ["serial_number", "model", "facility", "ML 등급", "ml_prob", "anomaly_score", "규칙", "in_test"]
    ].rename(
        columns={
            "serial_number": "시리얼",
            "model": "모델명",
            "facility": "설비",
            "ml_prob": "ML 확률",
            "anomaly_score": "이상 점수",
            "in_test": "평가 드라이브",
        }
    )
    st.subheader("위험 순위")
    st.dataframe(view, hide_index=True, width="stretch")
    options = ranking["serial_number"].astype(str).tolist()
    current = str(st.session_state.get("fleet_pick") or "")
    if current and current not in options:
        options = [current] + options
    if not options:
        st.caption("이 날짜에 드라이브가 없습니다.")
        return
    picked = st.selectbox("추세를 볼 드라이브", options, key="fleet_pick")
    typed = st.text_input("시리얼 직접 입력", value="")
    known = set(scored["serial_number"].astype(str))
    if typed.strip() in known:
        picked = typed.strip()
    _drilldown(scored, str(picked), day, warn, danger, model)


def _trend(hist: pd.DataFrame, day: pd.Timestamp, columns: tuple[str, ...], title: str, y_label: str) -> None:
    present = [column for column in columns if column in hist.columns]
    if not present:
        return
    long = hist.melt(id_vars=["date"], value_vars=present, var_name="항목", value_name=y_label)
    fig = px.line(long, x="date", y=y_label, color="항목", labels={"date": "날짜"})
    fig.add_vline(x=day, line_dash="dot", line_color="#1f6f8b")
    fig.update_layout(title=title, height=320, template="plotly_white")
    plot_fig(fig)


def _drilldown(scored: pd.DataFrame, serial: str, day: pd.Timestamp, warn: float, danger: float, model) -> None:
    hist = scored[scored["serial_number"] == serial].sort_values("date")
    if hist.empty:
        st.caption("이 드라이브의 기록이 없습니다.")
        return
    held = "평가" if bool(hist["in_test"].iloc[0]) else "학습"
    st.caption(f"{facility_name(serial)} · {held} 드라이브. 학습 드라이브의 확률은 같은 이력을 보고 만든 것이라 높을 수 있습니다.")
    today = hist[pd.to_datetime(hist["date"]).dt.normalize() == day.normalize()]
    if not today.empty:
        row = today.iloc[0]
        level = ml_level(float(row["ml_prob"]), warn, danger)
        st.write(
            f"선택일 ML {level} (확률 {float(row['ml_prob']):.2f}), "
            f"이상 점수 {float(row['anomaly_score']):.3f} (평가 정상 상위 1% 기준 {model.anomaly_cut:.3f}), "
            f"규칙 {'주의' if bool(row['rule_flag']) else '정상'}"
            + (f" · {rule_reason(row)}" if bool(row["rule_flag"]) else "")
        )
        explained = explain_row(model, row)
        if explained:
            st.caption("확률을 밀어 올린 항목(중요도 × 학습 중앙값과의 차이). 대략적인 설명입니다.")
            st.dataframe(pd.DataFrame(explained).rename(columns={"feature": "항목", "value": "값", "score": "기여"}), hide_index=True, width="stretch")
    fail_rows = hist[pd.to_numeric(hist["failure"], errors="coerce").fillna(0) > 0]
    if not fail_rows.empty:
        fail_at = pd.Timestamp(fail_rows["date"].iloc[0])
        before = hist[hist["date"] < fail_at]
        warned = before[before["ml_prob"] >= warn]
        ruled = before[before["rule_flag"].astype(bool)]
        ml_days = "없음" if warned.empty else f"{int((fail_at.normalize() - pd.Timestamp(warned['date'].iloc[0]).normalize()).days)}일 전"
        rule_days = "고장 전까지 정상" if ruled.empty else f"{int((fail_at.normalize() - pd.Timestamp(ruled['date'].iloc[0]).normalize()).days)}일 전"
        st.write(f"실제 고장 {fail_at.date().isoformat()}. ML 첫 주의 {ml_days}, 규칙 첫 주의 {rule_days}.")
    _trend(hist, day, ("smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw", "smart_194_raw"), "섹터·온도", "raw")
    _trend(hist, day, ("smart_9_raw",), "사용 시간", "시간")
    _trend(hist, day, ("smart_5_raw_d7", "smart_187_raw_d7", "smart_197_raw_d7", "smart_198_raw_d7", "smart_194_raw_d7"), "7일 차분 (섹터·온도)", "7일 차분")
    _trend(hist, day, ("smart_9_raw_d7",), "사용 시간 7일 차분", "시간")


def render() -> None:
    st.title("설비 모니터링")
    st.caption("시설 PC가 SMART를 중앙 서버로 보내고, 여기서 디스크 전체의 이상과 7일 고장 위험을 봅니다.")
    st.sidebar.markdown("### 모니터링")
    source = st.sidebar.radio("원천", ["가상 설비 (Backblaze 재생)", "실시간 수집"], key="fleet_source")
    url = st.sidebar.text_input("수집 서버", value="http://localhost:8000", key="fleet_url")
    st.sidebar.caption("같은 Wi-Fi의 중앙 PC는 http://192.168.50.162:8000 처럼 넣습니다. 연결이 안 되면 가상 재생으로 넘어갑니다.")
    with st.spinner("7일 고장 모델과 고립 숲을 준비합니다."):
        model, _scored = _fitted()
    ensure("fleet_warn", float(model.suggested_warn))
    ensure("fleet_danger", float(model.suggested_danger))
    warn = st.sidebar.slider("주의 확률", min_value=0.02, max_value=0.95, step=0.01, key="fleet_warn")
    danger = st.sidebar.slider("위험 확률", min_value=0.05, max_value=0.99, step=0.01, key="fleet_danger")
    if danger < warn:
        danger = warn
        st.sidebar.caption("위험 기준이 주의보다 낮아 주의 기준에 맞췄습니다.")
    st.sidebar.caption(
        "확률은 불균형을 맞춘 랜덤 포레스트 점수라 실제 0.64% 빈도와 같지 않습니다. "
        f"기본 주의 {model.suggested_warn:.2f}는 평가용 정상 드라이브 확률의 상위 2% 근처입니다. "
        f"온도 규칙은 {TEMP_LIMIT_C:.0f}°C를 넘을 때입니다."
    )
    if source.startswith("실시간"):
        _render_live(url.strip() or "http://localhost:8000", float(warn), float(danger), model)
    else:
        _render_virtual(float(warn), float(danger), model)
