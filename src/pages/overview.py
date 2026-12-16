"""데이터 개요."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    corr_heatmap,
    distribution,
    dtype_pie,
    hdd_failures_by_model,
    hdd_smart_before_failure,
    missing_bar,
    sensor_preview,
)
from src.loading import dtype_counts, numeric_describe, within_group_step
from src.metro_labels import LITERATURE_NOTE
from src.presets import get_preset
from src.ui_shell import active_windows, fmt_time, kpi_row, plot_fig, require_df


def render() -> None:
    df = require_df()
    profile = st.session_state.profile
    preset = get_preset(st.session_state.get("preset_id"))
    kind = "전처리된 표" if st.session_state.get("processed_df") is not None else "원본"
    st.title("SMART 데이터 개요")
    if preset is not None and preset.id == "backblaze":
        st.caption("하루 한 행은 드라이브 하나의 SMART 스냅샷입니다. 목표는 7일 안 고장입니다.")
    else:
        st.caption("추가 샘플입니다. 본 과제는 Backblaze Toshiba SMART입니다.")
    st.caption(f"{st.session_state.get('source_name')} · {kind}")
    tmin = fmt_time(profile.get("time_min"))
    tmax = fmt_time(profile.get("time_max"))
    span = f"{tmin[:10]} ~ {tmax[:10]}" if profile.get("time_col") else "-"
    kpi_row(
        [
            ("행", f"{profile['n_rows']:,}"),
            ("열", f"{profile['n_cols']:,}"),
            ("결측 셀", f"{profile['missing_pct']:.2f}%"),
            ("중복 행", f"{profile['n_duplicates']:,}"),
            ("시간 범위", span),
            ("라벨 후보", f"{len(profile.get('label_cols') or [])}"),
        ]
    )
    if profile.get("time_col"):
        step = profile.get("time_step")
        if preset is not None and preset.group_column:
            step = within_group_step(df, profile["time_col"], preset.group_column) or step
        st.caption(
            f"시간 열 {profile['time_col']}"
            + (f", 간격 중앙값 {step}" if step else "")
            + (f", {tmin} ~ {tmax}" if profile.get("time_min") is not None else "")
        )
    if preset is not None:
        st.info(preset.summary)
        if preset.citations:
            st.markdown(" · ".join(f"[{text}]({url})" for text, url in preset.citations))
        with st.expander("데이터 설명"):
            st.write(preset.detail)
            if preset.id == "metropt3":
                st.caption(LITERATURE_NOTE)
        if preset.id == "backblaze":
            raw = st.session_state.get("raw_df")
            if raw is not None:
                plot_fig(hdd_failures_by_model(raw))
                plot_fig(hdd_smart_before_failure(raw))
                st.caption(
                    "고장 드라이브는 첫 failure=1 날을 0으로, 정상 드라이브는 관측 마지막 날을 0으로 맞췄습니다. "
                    "이 카운터의 중앙값은 대부분 0이라, 그날 값이 0보다 큰 드라이브 비율로 그렸습니다. "
                    "정상은 최대 400대입니다. 왼쪽 끝은 그날까지 기록이 있는 드라이브만 포함합니다."
                )
    note = st.session_state.get("load_note")
    if note:
        st.caption(note)

    table = profile["column_table"]
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    ensure_col = numeric[0] if numeric else None
    if "ov_dist" not in st.session_state or st.session_state.ov_dist not in numeric:
        st.session_state.ov_dist = ensure_col
    grid = st.columns(2)
    with grid[0]:
        plot_fig(missing_bar(table))
    with grid[1]:
        plot_fig(dtype_pie(dtype_counts(df)))
    grid2 = st.columns(2)
    with grid2[0]:
        plot_fig(corr_heatmap(df, numeric))
    with grid2[1]:
        if numeric:
            name = st.selectbox("분포", numeric, key="ov_dist")
            plot_fig(distribution(df[name], name))
        else:
            st.info("수치 열이 없습니다.")

    windows = active_windows(df)
    time_col = profile.get("time_col")
    preview_cols = [c for c in numeric if c != time_col]
    if preview_cols:
        if "ov_sensor" not in st.session_state or st.session_state.ov_sensor not in preview_cols:
            st.session_state.ov_sensor = preview_cols[0]
        sensor = st.selectbox("시계열 미리보기", preview_cols, key="ov_sensor")
        times = df[time_col] if time_col else None
        plot_fig(sensor_preview(times, df[sensor], sensor, windows))
        if len(df) > 3500:
            st.caption("시계열 그림은 구간 대표점만 그립니다. 표와 지표는 전체 행을 씁니다.")

    left, right = st.columns(2)
    with left:
        st.dataframe(table, hide_index=True, height=280, width="stretch")
    with right:
        described = numeric_describe(df, numeric)
        if described.empty:
            st.info("기술통계를 낼 수치 열이 없습니다.")
        else:
            st.dataframe(described, height=280, width="stretch")
