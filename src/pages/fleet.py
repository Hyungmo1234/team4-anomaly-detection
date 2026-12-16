"""실제 수집 설비와 샘플 설비를 따로 봅니다."""

from __future__ import annotations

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
    rows_for_facility,
    rule_reason,
)
from src.ui_shell import ensure, kpi_row, plot_fig

SAMPLE_REL = "data/samples/toshiba_q3_2024_dashboard_sample.csv.gz"
DB_REL = "data/fleet.sqlite"
REAL_SET = "실제 수집 설비"
SAMPLE_SET = "샘플 설비(Backblaze 재생)"


@st.cache_resource(show_spinner=False)
def _fitted():
    return fit_fleet(load_monitor_frame())


def _render_live(url: str, warn: float, danger: float) -> None:
    from src.pages.fleet_live import render_collected

    render_collected(url, warn, danger)


def _pick_facility(names: list[str], key: str) -> str:
    options = ["전체", *names]
    current = st.session_state.get(key)
    if current not in options:
        st.session_state[key] = "전체"
    return st.selectbox("설비", options, key=key)


def _render_virtual(warn: float, danger: float, model) -> None:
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
    st.caption(
        f"{day.date().isoformat()} · 샘플 파일 {SAMPLE_REL} · "
        f"{scored['serial_number'].nunique():,}대. 위치 열이 없어 시리얼을 설비 A–F로 나눴습니다."
    )
    st.caption("전체 69열 parquet는 릴리스의 toshiba_q3_2024.parquet 입니다. 이 재생은 그 파일을 읽지 않고 위의 gzip 샘플을 읽습니다. 조기 경보 예시는 평가 드라이브만 씁니다.")
    day_rows = scored[pd.to_datetime(scored["date"]).dt.normalize() == day].copy()
    names = sorted(day_rows["facility"].dropna().astype(str).unique())
    facility = _pick_facility(names, "fleet_sample_facility")
    day_rows = rows_for_facility(day_rows, facility)
    if facility != "전체":
        st.caption(f"{facility} 만 보는 중입니다.")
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
    facility_table = (
        day_rows.groupby("facility")
        .agg(디스크=("serial_number", "nunique"), ML주의=("ML 등급", lambda s: int(s.isin(["주의", "위험"]).sum())), 규칙주의=("rule_flag", "sum"))
        .reset_index()
        .rename(columns={"facility": "설비"})
        .sort_values("ML주의", ascending=False)
    )
    if facility == "전체":
        left, right = st.columns(2)
        with left:
            st.dataframe(facility_table, hide_index=True, width="stretch")
        with right:
            fig = px.bar(facility_table, x="설비", y="ML주의", labels={"ML주의": "ML 주의·위험"})
            fig.update_layout(title="설비별 ML 주의·위험", height=280, template="plotly_white")
            plot_fig(fig)

    examples = find_early_examples(scored, warn, limit=2)
    if facility != "전체":
        examples = [example for example in examples if example["facility"] == facility]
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

    ranking = day_rows.sort_values("ml_prob", ascending=False)
    view = ranking.head(30)[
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
    allowed = set(day_rows["serial_number"].astype(str))
    options = ranking["serial_number"].astype(str).head(30).tolist()
    current = str(st.session_state.get("fleet_pick") or "")
    if current in allowed and current not in options:
        options = [current] + options
    if not options:
        st.caption("이 날짜에 드라이브가 없습니다.")
        return
    if st.session_state.get("fleet_pick") not in options:
        st.session_state["fleet_pick"] = options[0]
    picked = st.selectbox("추세를 볼 드라이브", options, key="fleet_pick")
    typed = st.text_input("시리얼 직접 입력", value="", key="fleet_serial_query")
    known = set(scored["serial_number"].astype(str))
    query = typed.strip()
    if query in known:
        home = facility_name(query)
        if facility != "전체" and home != facility:
            st.caption(f"{query} 은 {home} 에 있습니다. 설비를 {home} 로 바꾸면 그 디스크만 볼 수 있습니다.")
        else:
            picked = query
    _drilldown(rows_for_facility(scored, facility), str(picked), day, warn, danger, model)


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
    st.caption("실제 수집 설비와 샘플 설비는 각각 따로 엽니다. 한 화면 안에서 설비를 고르면 그 디스크만 남습니다.")
    st.caption(
        f"수집 기록의 기본 SQLite는 저장소의 `{DB_REL}` 입니다. `FLEET_DB` 또는 `collector --db` 로 바꿉니다. "
        f"샘플 재생 파일은 `{SAMPLE_REL}` 입니다. 전체 69열 parquet는 릴리스의 toshiba_q3_2024.parquet 이고, 이 페이지는 그 파일을 읽지 않습니다."
    )
    chosen = st.radio("설비 셋", [REAL_SET, SAMPLE_SET], horizontal=True, key="fleet_set")
    st.sidebar.markdown("### 모니터링")
    url = st.sidebar.text_input("수집 서버", value="http://localhost:8000", key="fleet_url")
    st.sidebar.caption("실제 수집 설비에서 이 주소로 붙습니다. 같은 Wi-Fi의 중앙 PC는 http://192.168.50.162:8000 입니다.")
    model = None
    if chosen == SAMPLE_SET:
        with st.spinner("7일 고장 모델과 고립 숲을 준비합니다."):
            model, _scored = _fitted()
        ensure("fleet_warn", float(model.suggested_warn))
        ensure("fleet_danger", float(model.suggested_danger))
    else:
        ensure("fleet_warn", 0.53)
        ensure("fleet_danger", 0.69)
    warn = st.sidebar.slider("주의 확률", min_value=0.02, max_value=0.95, step=0.01, key="fleet_warn")
    danger = st.sidebar.slider("위험 확률", min_value=0.05, max_value=0.99, step=0.01, key="fleet_danger")
    if danger < warn:
        danger = warn
        st.sidebar.caption("위험 기준이 주의보다 낮아 주의 기준에 맞췄습니다.")
    hint = f"기본 주의 {model.suggested_warn:.2f}는 평가용 정상 드라이브 확률의 상위 2% 근처입니다. " if model is not None else ""
    st.sidebar.caption(
        "확률은 불균형을 맞춘 랜덤 포레스트 점수라 실제 0.64% 빈도와 같지 않습니다. "
        f"{hint}온도 규칙은 {TEMP_LIMIT_C:.0f}°C를 넘을 때입니다."
    )
    if chosen == SAMPLE_SET:
        _render_virtual(float(warn), float(danger), model)
    else:
        _render_live(url.strip() or "http://localhost:8000", float(warn), float(danger))
