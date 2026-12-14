"""세션 리더보드를 표와 곡선으로 보여 준다."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import streamlit as st

from src.charts import metric_bars, pr_overlay, roc_overlay
from src.leaderboard import SHOW_COLUMNS, make_row, upsert
from src.ui_shell import plot_fig

NUMBER_FORMAT = {
    "F1": "{:.3f}",
    "정밀도": "{:.3f}",
    "재현율": "{:.3f}",
    "PR-AUC": "{:.3f}",
    "ROC-AUC": "{:.3f}",
    "정확도": "{:.3f}",
    "MAE": "{:.3f}",
    "RMSE": "{:.3f}",
    "R2": "{:.3f}",
    "학습시간(초)": "{:.2f}",
    "학습행": "{:.0f}",
    "임계값": "{:.4g}",
    "상위비율%": "{:.2f}",
}


def run_id(dataset: str, family: str, key: str, features, params: dict) -> str:
    payload = json.dumps({"f": list(features), "p": params}, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.md5(payload.encode()).hexdigest()[:10]
    return f"{dataset}|{family}|{key}|{digest}"


def push_rows(rows: list[dict]) -> None:
    board = list(st.session_state.get("leaderboard") or [])
    for row in rows:
        board = upsert(board, row)
    st.session_state.leaderboard = board


def rows_from_anomaly(batch, dataset: str) -> list[dict]:
    rows = []
    for result in batch.results:
        if result.error or result.scores is None:
            continue
        result.run_id = run_id(dataset, "anomaly", result.key, batch.feature_names, result.params)
        rows.append(
            make_row(
                dataset=dataset,
                family="anomaly",
                name=result.name,
                metrics=result.metrics,
                seconds=result.seconds,
                n_fit=result.n_fit,
                threshold=result.threshold,
                rate=batch.rate,
                protocol=batch.protocol,
                params=result.params,
                sampled=result.sampled,
                run_id=result.run_id,
                curves=result.curves,
            )
        )
    return rows


def rows_from_supervised(batch, dataset: str) -> list[dict]:
    rows = []
    for result in batch.results:
        if result.error or not result.metrics:
            continue
        result.run_id = run_id(dataset, result.task, result.key, batch.feature_names, result.params)
        threshold = result.threshold if result.task == "classification" and not result.multiclass else None
        rows.append(
            make_row(
                dataset=dataset,
                family=result.task,
                name=result.name,
                metrics=result.metrics,
                seconds=result.seconds,
                n_fit=result.n_train,
                threshold=threshold,
                rate=None,
                protocol=batch.protocol,
                params=result.params,
                sampled=result.sampled,
                run_id=result.run_id,
                curves=result.curves,
            )
        )
    return rows


def _paint(row: pd.Series) -> list[str]:
    if row.get("최고") == "●":
        return ["background-color: #e7f6ec"] * len(row)
    return [""] * len(row)


def render_board(suffix: str) -> None:
    st.subheader("모델 비교")
    st.caption(
        "정확도는 한쪽으로 치우친 라벨에서 오해를 부릅니다. 이상 점수는 모델마다 단위가 달라 "
        "ROC와 PR-AUC로 비교하는 편이 맞습니다. 이 표는 이 브라우저 세션에만 있고, 새로고침하면 사라집니다."
    )
    rows = list(st.session_state.get("leaderboard") or [])
    if not rows:
        st.info("아직 학습한 모델이 없습니다. 비지도 또는 지도학습을 실행하면 여기에 쌓입니다.")
        return
    frame = pd.DataFrame(rows)
    show = [column for column in SHOW_COLUMNS if column in frame.columns]
    view = frame[show]
    formats = {key: value for key, value in NUMBER_FORMAT.items() if key in view.columns}
    styled = view.style.format(formats, na_rep="").apply(_paint, axis=1)
    st.dataframe(styled, hide_index=True, height=320, width="stretch")
    left, right = st.columns(2)
    with left:
        plot_fig(roc_overlay(rows))
    with right:
        plot_fig(pr_overlay(rows))
    class_rows = [row for row in rows if row.get("구분") != "회귀"]
    reg_rows = [row for row in rows if row.get("구분") == "회귀"]
    charts = st.columns(2)
    with charts[0]:
        plot_fig(metric_bars(class_rows, "F1", "F1 비교"))
    with charts[1]:
        plot_fig(metric_bars(reg_rows, "R2", "R² 비교"))
    actions = st.columns([1, 1, 2])
    if actions[0].button("리더보드 비우기", key=f"clear_board_{suffix}"):
        st.session_state.leaderboard = []
        st.rerun()
    actions[1].download_button(
        "리더보드 CSV",
        data=view.to_csv(index=False).encode("utf-8-sig"),
        file_name="leaderboard.csv",
        mime="text/csv",
        key=f"dl_board_{suffix}",
    )
