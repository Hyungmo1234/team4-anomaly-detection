"""열별 결측 처리, 리샘플, 그룹 기준, 스케일."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import bar_values, distribution
from src.loading import feature_options
from src.preprocessing import (
    CAST_FROM_KO,
    RESAMPLE_RULES,
    SCALE_FROM_KO,
    STRATEGY_FROM_KO,
    group_summary,
    preprocess,
    recommended_config,
)
from src.presets import get_preset
from src.ui_shell import ensure, kpi_row, plot_fig, require_df


def _editor_frame(raw: pd.DataFrame, profile: dict) -> pd.DataFrame:
    time_col = profile.get("time_col")
    rows = []
    for col in raw.columns:
        series = raw[col]
        missing = int(series.isna().sum())
        numeric = pd.api.types.is_numeric_dtype(series)
        if missing == 0:
            strategy = "유지"
        elif numeric and time_col:
            strategy = "보간"
        elif numeric:
            strategy = "중앙값"
        else:
            strategy = "최빈값"
        rows.append(
            {
                "컬럼": str(col),
                "타입": str(series.dtype),
                "결측 수": missing,
                "사용": True,
                "전략": strategy,
                "상수": 0.0,
                "타입변환": "유지",
            }
        )
    return pd.DataFrame(rows)


def _config_from_editor(edited: pd.DataFrame, raw_profile: dict) -> dict:
    columns = {}
    for row in edited.to_dict(orient="records"):
        columns[row["컬럼"]] = {
            "keep": bool(row["사용"]),
            "strategy": STRATEGY_FROM_KO.get(row["전략"], "none"),
            "constant": row["상수"],
            "cast": CAST_FROM_KO.get(row["타입변환"], "keep"),
        }
    return {
        "columns": columns,
        "time_col": raw_profile.get("time_col"),
        "label_cols": list(raw_profile.get("label_cols") or []),
        "drop_duplicates": bool(st.session_state.get("pp_dup")),
        "resample_rule": RESAMPLE_RULES.get(st.session_state.get("pp_resample")),
        "rolling": {
            "columns": list(st.session_state.get("pp_roll_cols") or []),
            "window": int(st.session_state.get("pp_roll_window") or 10),
            "mean": bool(st.session_state.get("pp_roll_mean")),
            "std": bool(st.session_state.get("pp_roll_std")),
            "diff": bool(st.session_state.get("pp_roll_diff")),
        },
        "one_hot": list(st.session_state.get("pp_onehot") or []),
        "group_z": _group_z(),
        "scale": {
            "method": SCALE_FROM_KO.get(st.session_state.get("pp_scale"), "none"),
            "columns": list(st.session_state.get("pp_scale_cols") or []),
        },
    }


def _group_z():
    column = st.session_state.get("pp_groupz_col")
    if not column or column == "(안 함)":
        return None
    return {"column": column, "columns": list(st.session_state.get("pp_groupz_cols") or [])}


def _apply(raw: pd.DataFrame, config: dict) -> None:
    out, log = preprocess(raw, config)
    st.session_state.processed_df = out
    from src.loading import profile_dataframe

    st.session_state.profile = profile_dataframe(out)
    st.session_state.preprocess_log = log
    st.session_state.pop("an_features", None)
    st.session_state.pop("sv_features", None)
    st.session_state.anomaly_batch = None
    st.session_state.supervised_batch = None


def render() -> None:
    require_df()
    raw = st.session_state.raw_df
    raw_profile = st.session_state.raw_profile
    preset = get_preset(st.session_state.get("preset_id"))
    if st.session_state.pop("_reset_editor", False):
        st.session_state.pop("missing_editor", None)
    if st.session_state.pop("_sync_recommended", False):
        recommended = recommended_config(raw, raw_profile)
        st.session_state.pp_onehot = list(recommended["one_hot"])
        st.session_state.pp_resample = "안 함"
        st.session_state.pp_scale = "안 함"
        st.session_state.pp_scale_cols = []
        st.session_state.pp_groupz_col = "(안 함)"
        st.session_state.pp_roll_cols = []
        st.session_state.pp_dup = False

    st.title("피처 전처리")
    if preset is not None and preset.id == "backblaze":
        st.caption("결측을 채운 뒤, 드라이브별 7일 차분이나 구간 통계를 여기에 더할 수 있습니다. SMART raw가 기본 피처입니다.")
    processed = st.session_state.get("processed_df")
    before_miss = int(raw.isna().sum().sum())
    after = processed if processed is not None else raw
    after_miss = int(after.isna().sum().sum())
    added = len(set(after.columns) - set(raw.columns))
    features = feature_options(after, st.session_state.profile, preset)
    kpi_row(
        [
            ("원본 행", f"{len(raw):,}"),
            ("현재 행", f"{len(after):,}"),
            ("원본 결측", f"{before_miss:,}"),
            ("현재 결측", f"{after_miss:,}"),
            ("수치 피처", f"{len(features):,}"),
            ("추가된 열", f"{added:,}"),
        ]
    )
    st.caption("거리 기반 모델은 학습 때 다시 표준화합니다. 여기서 스케일하지 않아도 됩니다.")

    edited = st.data_editor(
        _editor_frame(raw, raw_profile),
        column_config={
            "컬럼": st.column_config.TextColumn(disabled=True),
            "타입": st.column_config.TextColumn(disabled=True),
            "결측 수": st.column_config.NumberColumn(disabled=True),
            "사용": st.column_config.CheckboxColumn(),
            "전략": st.column_config.SelectboxColumn(options=list(STRATEGY_FROM_KO)),
            "상수": st.column_config.NumberColumn(),
            "타입변환": st.column_config.SelectboxColumn(options=list(CAST_FROM_KO)),
        },
        hide_index=True,
        height=260,
        key="missing_editor",
        width="stretch",
    )

    numeric = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
    groups = ["(안 함)"] + list(raw_profile.get("group_candidates") or [])
    categoricals = [c for c in (raw_profile.get("categorical_cols") or []) if c in raw.columns]
    ensure("pp_dup", False)
    ensure("pp_resample", "안 함")
    ensure("pp_roll_window", 10)
    ensure("pp_roll_mean", False)
    ensure("pp_roll_std", False)
    ensure("pp_roll_diff", False)
    ensure("pp_scale", "안 함")
    if "pp_group" not in st.session_state or st.session_state.pp_group not in groups:
        suggested = preset.suggested_group if preset and preset.suggested_group in groups else "(안 함)"
        st.session_state.pp_group = suggested
    if "pp_onehot" not in st.session_state:
        st.session_state.pp_onehot = [
            c for c in categoricals if int(raw[c].nunique(dropna=True)) <= 12 and c not in (raw_profile.get("label_cols") or [])
        ]
    st.session_state.pp_onehot = [c for c in st.session_state.pp_onehot if c in categoricals]
    if "pp_roll_cols" not in st.session_state:
        st.session_state.pp_roll_cols = []
    st.session_state.pp_roll_cols = [c for c in st.session_state.pp_roll_cols if c in numeric]
    if "pp_scale_cols" not in st.session_state:
        st.session_state.pp_scale_cols = []
    st.session_state.pp_scale_cols = [c for c in st.session_state.pp_scale_cols if c in numeric]
    z_options = ["(안 함)"] + groups[1:]
    if "pp_groupz_col" not in st.session_state or st.session_state.pp_groupz_col not in z_options:
        st.session_state.pp_groupz_col = "(안 함)"
    if "pp_groupz_cols" not in st.session_state:
        st.session_state.pp_groupz_cols = []
    st.session_state.pp_groupz_cols = [c for c in st.session_state.pp_groupz_cols if c in numeric]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.checkbox("중복 행 삭제", key="pp_dup")
        st.selectbox("시간 간격 다시 모으기", list(RESAMPLE_RULES), key="pp_resample")
        st.multiselect("원-핫", categoricals, key="pp_onehot")
    with c2:
        st.number_input("이동 창", min_value=2, max_value=500, step=1, key="pp_roll_window")
        st.multiselect("이동 창 열", numeric, key="pp_roll_cols")
        st.checkbox("이동 평균", key="pp_roll_mean")
        st.checkbox("이동 표준편차", key="pp_roll_std")
        st.checkbox("차분", key="pp_roll_diff")
    with c3:
        st.selectbox("그룹 기준선 열", z_options, key="pp_groupz_col")
        st.multiselect("그룹 Z-score 대상", numeric, key="pp_groupz_cols")
        st.selectbox("스케일", list(SCALE_FROM_KO), key="pp_scale")
        st.multiselect("스케일 열", numeric, key="pp_scale_cols")
    if st.session_state.pp_groupz_col != "(안 함)":
        st.caption("그룹 Z-score는 전체 구간의 그룹 통계를 씁니다. 탐색용이며, 미래 정보가 섞일 수 있습니다.")

    b1, b2 = st.columns(2)
    if b1.button("이 설정 적용", type="primary"):
        try:
            _apply(raw, _config_from_editor(edited, raw_profile))
        except Exception as exc:
            st.error(str(exc))
        else:
            st.rerun()
    if b2.button("권장 전처리"):
        st.session_state._reset_editor = True
        st.session_state._sync_recommended = True
        try:
            _apply(raw, recommended_config(raw, raw_profile))
        except Exception as exc:
            st.error(str(exc))
        else:
            st.rerun()

    log = st.session_state.get("preprocess_log") or []
    if log:
        with st.expander("적용 로그", expanded=True):
            for line in log:
                st.write(line)
    if processed is not None:
        st.dataframe(processed.head(100), hide_index=True, height=240, width="stretch")
        st.download_button(
            "전처리 CSV",
            data=processed.to_csv(index=False).encode("utf-8-sig"),
            file_name="preprocessed.csv",
            mime="text/csv",
        )

    st.subheader("그룹 요약")
    view = processed if processed is not None else raw
    view_groups = ["(안 함)"] + [
        c for c in view.columns if 2 <= int(view[c].nunique(dropna=True)) <= 30 and c != (st.session_state.profile or {}).get("time_col")
    ]
    if st.session_state.get("pp_group") not in view_groups:
        st.session_state.pp_group = view_groups[0]
    view_numeric = [c for c in view.columns if pd.api.types.is_numeric_dtype(view[c])]
    g1, g2 = st.columns(2)
    with g1:
        group = st.selectbox("그룹", view_groups, key="pp_group")
    with g2:
        if view_numeric:
            if "pp_group_value" not in st.session_state or st.session_state.pp_group_value not in view_numeric:
                st.session_state.pp_group_value = view_numeric[0]
            value_col = st.selectbox("수치", view_numeric, key="pp_group_value")
        else:
            value_col = None
    if group != "(안 함)" and value_col:
        summary = group_summary(view, group, [value_col]).reset_index()
        count_col = "행 수" if "행 수" in summary.columns else summary.columns[1]
        mean_col = f"{value_col}_mean"
        charts = st.columns(2)
        with charts[0]:
            plot_fig(bar_values(summary[group].astype(str).tolist(), summary[count_col].tolist(), "그룹 행 수"))
        with charts[1]:
            if mean_col in summary.columns:
                plot_fig(bar_values(summary[group].astype(str).tolist(), summary[mean_col].tolist(), f"{value_col} 평균"))
            else:
                plot_fig(distribution(view[value_col], value_col))
        st.dataframe(summary, hide_index=True, height=240, width="stretch")
