"""학습 결과를 한 장으로 모은다."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.explain import interpret_anomaly, interpret_supervised, top_features
from src.metrics import lead_times
from src.ui_board import render_board
from src.ui_shell import active_windows, kpi_row, require_df, work_frame
from src.unsupervised import batch_matrix


def _num(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(number):
        return "-"
    return f"{number:.3f}"


def _best_anomaly(batch):
    ok = [result for result in batch.results if not result.error and result.scores is not None]
    if not ok:
        return None

    def score(result):
        pr = (result.metrics or {}).get("pr_auc")
        f1 = (result.metrics or {}).get("f1")
        pr = pr if pr is not None and np.isfinite(pr) else -1
        f1 = f1 if f1 is not None and np.isfinite(f1) else -1
        return (pr, f1)

    focus = next((result for result in ok if result.key == batch.focus_key), None)
    return focus or max(ok, key=score)


def render() -> None:
    df = require_df()
    profile = st.session_state.profile
    st.title("모델 비교")
    st.caption("비지도 이상 점수와 7일 고장 분류를 같은 세션에서 비교합니다. PR-AUC와 재현율을 먼저 봅니다.")
    anomaly = st.session_state.get("anomaly_batch")
    supervised = st.session_state.get("supervised_batch")
    board = st.session_state.get("leaderboard") or []
    best_pr = "-"
    best_f1 = "-"
    best_r2 = "-"
    top_sensor = "-"
    texts = []
    if anomaly is not None:
        focus = _best_anomaly(anomaly)
        if focus is not None:
            best_pr = _num((focus.metrics or {}).get("pr_auc"))
            work, _filled = work_frame()
            try:
                matrix = batch_matrix(work, anomaly)
            except Exception:
                matrix = None
            leads = []
            windows = active_windows(work)
            if matrix is not None and windows and anomaly.time_col:
                clock = work.iloc[anomaly.row_pos][anomaly.time_col]
                leads = lead_times(
                    clock,
                    focus.scores,
                    focus.threshold,
                    windows,
                    getattr(anomaly, "lookback", 48),
                    getattr(anomaly, "persist", 3),
                )
            if matrix is not None:
                text = interpret_anomaly(anomaly, focus, matrix, leads, getattr(anomaly, "lookback", 48))
                texts.append(text)
                from src.explain import signed_shift

                shift = signed_shift(anomaly, focus.scores, focus.threshold, matrix)
                if shift is not None and len(shift):
                    top_sensor = anomaly.feature_names[int(np.nanargmax(np.abs(shift)))]
    if supervised is not None and any(not result.error for result in supervised.results):
        texts.append(interpret_supervised(supervised))
        if supervised.task == "classification":
            from src.pages.supervised import _best

            best = _best(supervised)
            if best is not None:
                best_f1 = _num(best.metrics.get("f1"))
                names = top_features(best)
                if names and top_sensor == "-":
                    top_sensor = names[0]
        else:
            from src.pages.supervised import _best

            best = _best(supervised)
            if best is not None:
                best_r2 = _num(best.metrics.get("r2"))
    for row in board:
        if row.get("구분") == "분류" and row.get("최고") == "●":
            best_f1 = _num(row.get("F1"))
        if row.get("구분") == "회귀" and row.get("최고") == "●":
            best_r2 = _num(row.get("R2"))
        if row.get("구분") == "비지도" and row.get("최고") == "●" and best_pr == "-":
            best_pr = _num(row.get("PR-AUC"))
    kpi_row(
        [
            ("행", f"{len(df):,}"),
            ("비지도 PR-AUC", best_pr),
            ("분류 F1", best_f1),
            ("회귀 R²", best_r2),
            ("모델 수", f"{len(board)}"),
            ("눈에 띄는 센서", top_sensor),
        ]
    )
    if not texts and not board:
        st.info("아직 학습 결과가 없습니다. 비지도 이상탐지 또는 지도학습을 실행하면 이 페이지에 문장이 모입니다.")
    for text in texts:
        st.info(text)
    log = st.session_state.get("preprocess_log") or []
    if log:
        with st.expander("전처리 로그"):
            for line in log:
                st.write(line)
    if profile.get("time_col"):
        st.caption(f"시간 열 {profile['time_col']}")
    render_board("summary")
