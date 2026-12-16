"""비지도 이상탐지."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.catalog import specs_for
from src.charts import (
    bar_values,
    cluster_heatmap,
    lead_bars,
    pca_scatter,
    score_hist,
    score_timeline,
)
from src.explain import interpret_anomaly, signed_shift
from src.loading import feature_options
from src.metrics import lead_times
from src.presets import get_preset, group_split_column, resolve_default_features
from src.ui_board import push_rows, render_board, rows_from_anomaly
from src.ui_shell import (
    active_windows,
    collect_params,
    ensure,
    kpi_row,
    pick_models,
    plot_fig,
    require_df,
    work_frame,
)
from src.unsupervised import batch_matrix, display_pca, reconstruction_contrib, run_anomaly_models


def _best(batch):
    ok = [result for result in batch.results if not result.error and result.scores is not None]
    if not ok:
        return None

    def score(result):
        metrics = result.metrics or {}
        pr = metrics.get("pr_auc")
        f1 = metrics.get("f1")
        pr = pr if pr is not None and np.isfinite(pr) else -1
        f1 = f1 if f1 is not None and np.isfinite(f1) else -1
        return (pr, f1)

    return max(ok, key=score)


def _lead_table(rows: list[dict]) -> pd.DataFrame:
    view = []
    for row in rows:
        hours = row.get("lead_hours")
        if hours is None:
            text = "표본 없음" if row.get("n_before", 0) == 0 else "미검출"
        elif row.get("censored"):
            text = f"≥{hours:.1f}시간"
        else:
            text = f"{hours:.1f}시간"
        view.append(
            {
                "고장": row["name"],
                "시작": row["start"],
                "종료": row["end"],
                "선행시간": text,
                "검열": "예" if row.get("censored") else "",
                "직전 평균 점수": None if not np.isfinite(row["mean_before"]) else round(row["mean_before"], 3),
                "고장 중 평균 점수": None if not np.isfinite(row["mean_during"]) else round(row["mean_during"], 3),
                "비고": row["note"],
            }
        )
    return pd.DataFrame(view)


def _lead_kpi(rows: list[dict]) -> str:
    crossed = [row for row in rows if row.get("crossed") and row.get("lead_hours") is not None]
    if not crossed:
        return "미검출"
    exact = [row for row in crossed if not row.get("censored")]
    pool = exact or crossed
    best = max(pool, key=lambda row: row["lead_hours"])
    prefix = "" if exact else "≥"
    return f"{prefix}{best['lead_hours']:.1f}시간"


def render() -> None:
    require_df()
    work, filled = work_frame()
    profile = st.session_state.profile
    preset = get_preset(st.session_state.get("preset_id"))
    st.title("비지도 이상탐지")
    if preset is not None and preset.id == "backblaze":
        st.caption("고립 숲 등 비지도 점수를 fail_within_7d와 비교합니다. 같은 드라이브는 학습과 평가에 나뉘지 않습니다.")
    if filled:
        st.caption("수치 결측을 중앙값으로 채운 표를 학습합니다. 전처리 화면에서 적용하면 그 설정이 우선입니다.")
    st.caption("거리·밀도 모델은 학습 구간만으로 다시 표준화합니다. 전처리에서 스케일해도 방향은 대체로 같습니다.")

    specs, missing = specs_for("anomaly")
    options = feature_options(work, profile, preset)
    if "an_features" not in st.session_state:
        st.session_state.an_features = resolve_default_features(preset, options) or options[:12]
    st.session_state.an_features = [col for col in st.session_state.an_features if col in options]
    label_options = ["(없음)"]
    for col in profile.get("label_cols") or []:
        if col in work.columns and col not in label_options:
            label_options.append(col)
    if preset and preset.anomaly_label in work.columns and preset.anomaly_label not in label_options:
        label_options.append(preset.anomaly_label)
    if "an_label" not in st.session_state or st.session_state.an_label not in label_options:
        default = preset.anomaly_label if preset and preset.anomaly_label in label_options else "(없음)"
        st.session_state.an_label = default
    ensure("an_fit_normal", True)
    ensure("an_test_size", 0.3)

    with st.expander("학습 설정", expanded=False, key="an_settings"):
        st.multiselect("피처", options, key="an_features")
        chosen = pick_models(specs, "an_models")
        if missing:
            st.caption("설치되지 않아 뺀 모델: " + ", ".join(missing))
        columns = st.columns(3)
        with columns[0]:
            st.selectbox("평가 라벨", label_options, key="an_label")
        with columns[1]:
            st.checkbox("정상만으로 학습", key="an_fit_normal", help="라벨이 있을 때 학습 구간의 정상 행만 맞춥니다. 점수는 전체 구간에 매깁니다.")
        with columns[2]:
            st.slider("평가 비율", min_value=0.1, max_value=0.5, step=0.05, key="an_test_size")
        st.caption("기본값은 고립 숲, PCA, KMeans, 롤링 Z, 로버스트 Z입니다. DBSCAN·LOF·One-Class SVM·MLP는 큰 표에서 표본만 학습합니다.")
        params = collect_params(chosen)
    if any(spec.slow for spec in chosen) and len(work) > 20000:
        st.warning("느린 모델이 포함되어 있고 행이 2만 개를 넘습니다. 해당 모델은 학습 행을 자동으로 줄입니다.")

    dataset = st.session_state.get("source_name") or "데이터"
    if st.button("이상탐지 학습", type="primary"):
        if len(st.session_state.an_features) < 1 or not chosen:
            st.error("피처와 모델을 하나 이상 고르세요.")
        else:
            bar = st.progress(0.0, text="준비")

            def on_progress(done, total, name):
                bar.progress(min(done / max(total, 1), 1.0), text=f"{name} ({done}/{total})")

            label = None if st.session_state.an_label == "(없음)" else st.session_state.an_label
            try:
                batch = run_anomaly_models(
                    work,
                    list(st.session_state.an_features),
                    [spec.key for spec in chosen],
                    params,
                    time_col=profile.get("time_col"),
                    group_col=group_split_column(preset, work.columns),
                    label_col=label,
                    test_size=float(st.session_state.an_test_size),
                    fit_on_normal=bool(st.session_state.an_fit_normal),
                    rate=float(st.session_state.get("an_rate", 2.0)) / 100.0,
                    data_key=(dataset, len(work), tuple(work.columns)),
                    on_progress=on_progress,
                )
            except Exception as exc:
                bar.empty()
                st.error(str(exc))
            else:
                bar.empty()
                st.session_state.anomaly_batch = batch
                push_rows(rows_from_anomaly(batch, dataset))

    batch = st.session_state.get("anomaly_batch")
    if batch is None:
        st.info("모델을 고르고 학습하면 점수, 임계값, 선행시간이 나옵니다.")
        render_board("anomaly")
        return
    for warning in batch.warnings:
        st.warning(warning)
    for result in batch.results:
        if result.error:
            st.warning(f"{result.name}: {result.error}")
        elif result.note:
            st.caption(f"{result.name}: {result.note}")
    st.caption(f"{batch.protocol}. 지표는 평가 구간만 쓰고, 시간 축과 선행시간은 전체 점수를 봅니다.")
    if batch.time_cut is not None:
        st.caption(f"평가 시작 시각 {batch.time_cut}. 이보다 앞에서 시작한 고장은 학습 시간 범위에 있습니다.")

    ensure("an_rate", 2.0)
    ensure("an_lookback", 48)
    ensure("an_persist", 3)
    controls = st.columns(3)
    with controls[0]:
        st.slider("학습 구간 기준 상위 비율(%)", min_value=0.5, max_value=20.0, step=0.5, key="an_rate")
    with controls[1]:
        st.number_input("선행 조회(시간)", min_value=1, max_value=168, step=1, key="an_lookback")
    with controls[2]:
        st.number_input("연속 점수", min_value=1, max_value=20, step=1, key="an_persist")
    rate = float(st.session_state.an_rate) / 100.0
    if abs(batch.rate - rate) > 1e-9:
        from src.unsupervised import rescore

        rescore(batch, rate)
        push_rows(rows_from_anomaly(batch, dataset))
    batch.lookback = float(st.session_state.an_lookback)
    batch.persist = int(st.session_state.an_persist)

    ok = [result for result in batch.results if not result.error and result.scores is not None]
    if not ok:
        render_board("anomaly")
        return
    names = [result.name for result in ok]
    best = _best(batch)
    if "an_focus" not in st.session_state or st.session_state.an_focus not in names:
        st.session_state.an_focus = best.name if best else names[0]
    focus_name = st.selectbox("볼 모델", names, key="an_focus")
    focus = next(result for result in ok if result.name == focus_name)
    batch.focus_key = focus.key
    scores = focus.scores
    eval_flag = scores[batch.eval_pos] >= focus.threshold
    eval_rate = float(np.mean(eval_flag)) if len(eval_flag) else float("nan")
    metrics = focus.metrics or {}
    pr = metrics.get("pr_auc")
    f1 = metrics.get("f1")
    recall = metrics.get("recall")
    windows = active_windows(work)
    leads = []
    if windows and batch.time_col:
        clock = work.iloc[batch.row_pos][batch.time_col]
        leads = lead_times(clock, scores, focus.threshold, windows, batch.lookback, batch.persist)
    def _metric(value):
        return "-" if value is None or not np.isfinite(value) else f"{value:.3f}"

    if preset is not None and preset.emphasize_pr:
        kpi_row(
            [
                ("PR-AUC", _metric(pr)),
                ("재현율", _metric(recall)),
                ("F1", _metric(f1)),
                ("평가 이상 비율", f"{eval_rate:.2%}" if np.isfinite(eval_rate) else "-"),
                ("점수 임계값", f"{focus.threshold:.4g}"),
                ("학습 행", f"{focus.n_fit:,}"),
            ]
        )
        st.caption(
            "평가는 7일 내 고장(fail_within_7d)입니다. 양성 비율이 낮아 PR-AUC와 재현율을 먼저 봅니다. "
            "임계값은 학습에 쓴 점수 분포의 상위 비율입니다."
        )
    else:
        kpi_row(
            [
                ("평가 이상 비율", f"{eval_rate:.2%}" if np.isfinite(eval_rate) else "-"),
                ("점수 임계값", f"{focus.threshold:.4g}"),
                ("PR-AUC", _metric(pr)),
                ("F1", _metric(f1)),
                ("최장 선행", _lead_kpi(leads) if leads else "-"),
                ("학습 행", f"{focus.n_fit:,}"),
            ]
        )
        st.caption(
            "임계값은 학습에 쓴 점수 분포의 상위 비율입니다. "
            "점 단위 F1은 공식 고장 구간만 양성으로 보므로, 고장 전에 점수가 오르면 거짓 양성으로 잡힙니다. 선행시간은 따로 계산합니다."
        )
    if preset is not None and preset.id == "metropt3":
        from src.metro_labels import LITERATURE_NOTE

        st.caption(LITERATURE_NOTE)

    X = batch_matrix(work, batch)
    token = (dataset, tuple(batch.feature_names), len(batch.row_pos))
    if st.session_state.get("pca_token") != token:
        st.session_state.pca_view = display_pca(X, batch.fit_pos)
        st.session_state.pca_token = token
    color_mode = st.radio("산점도 색", ["임계값", "실제 라벨", "KMeans"], horizontal=True, key="an_color")
    if color_mode == "실제 라벨" and batch.y_bin is not None:
        color = np.where(batch.y_bin == 1, "양성", "정상")
    elif color_mode == "KMeans":
        km = next((result for result in batch.results if result.key == "kmeans_dist" and result.extras.get("labels") is not None), None)
        color = km.extras["labels"] if km is not None else np.where(scores >= focus.threshold, "이상", "정상")
    else:
        color = np.where(scores >= focus.threshold, "이상", "정상")

    mode = st.radio("센서 기여", ["임계값 초과 평균", "점수 최고 행", "점수 상위 행 선택"], horizontal=True, key="an_contrib")
    if mode == "점수 최고 행":
        idx = np.array([int(np.nanargmax(scores))])
    elif mode == "점수 상위 행 선택":
        top = np.argsort(scores)[::-1][:25]
        labels = [f"{int(i)} · {scores[i]:.4g}" for i in top]
        if "an_top_row" not in st.session_state or st.session_state.an_top_row not in labels:
            st.session_state.an_top_row = labels[0]
        pick = st.selectbox("상위 행", labels, key="an_top_row")
        idx = np.array([int(top[labels.index(pick)])])
    else:
        idx = np.flatnonzero(scores >= focus.threshold)
    if len(idx) > 3000:
        idx = idx[np.argsort(scores[idx])[-3000:]]
    contrib = reconstruction_contrib(focus, X, idx) if len(idx) else None
    if contrib is None and len(idx):
        contrib = signed_shift(batch, scores, focus.threshold, X, idx)
    contrib_title = "재구성 오차" if focus.key in {"pca_recon", "mlp_ae"} else "학습 평균 대비"

    times = work.iloc[batch.row_pos][batch.time_col] if batch.time_col else None
    grid = st.columns(2)
    with grid[0]:
        plot_fig(score_timeline(times, scores, focus.threshold, windows, focus.name))
    with grid[1]:
        plot_fig(score_hist(scores, focus.threshold))
    grid2 = st.columns(2)
    with grid2[0]:
        view = st.session_state.get("pca_view")
        coords = None if view is None else view["coords"]
        plot_fig(pca_scatter(coords, color, color_mode))
    with grid2[1]:
        if contrib is None:
            st.info("기여도를 계산할 행이 없습니다.")
        else:
            plot_fig(bar_values(batch.feature_names, contrib, contrib_title))
    if len(work) > 3500:
        st.caption("시간 축은 구간 최댓값을 남긴 축소 그림입니다. 임계값과 지표는 전체 행으로 계산합니다. 산점도는 이상 행과 정상 표본입니다.")

    loadings = None if st.session_state.get("pca_view") is None else st.session_state.pca_view.get("loadings")
    km = next((result for result in batch.results if result.key == "kmeans_dist" and result.extras.get("centers") is not None), None)
    bottom = st.columns(3)
    with bottom[0]:
        if loadings is not None:
            plot_fig(bar_values(batch.feature_names, loadings[:, 0], "PC1 로딩"))
        else:
            st.info("주성분을 만들지 못했습니다.")
    with bottom[1]:
        if km is not None:
            plot_fig(cluster_heatmap(km.extras["centers"], batch.feature_names))
        elif contrib is not None:
            plot_fig(bar_values(batch.feature_names, contrib, "센서 이동"))
        else:
            st.info("군집 중심이 없습니다. KMeans를 함께 학습하면 프로파일이 나옵니다.")
    with bottom[2]:
        plot_fig(lead_bars(leads) if leads else score_hist(scores, focus.threshold))

    st.info(interpret_anomaly(batch, focus, X, leads, batch.lookback))
    if leads:
        st.dataframe(_lead_table(leads), hide_index=True, height=220, width="stretch")

    order = np.argsort(scores)[::-1][:80]
    show_cols = []
    if batch.time_col:
        show_cols.append(batch.time_col)
    if batch.label_name:
        show_cols.append(batch.label_name)
    show_cols.extend(batch.feature_names[:6])
    table = work.iloc[batch.row_pos[order]][show_cols].copy()
    table.insert(0, "점수", np.round(scores[order], 4))
    st.dataframe(table, hide_index=True, height=240, width="stretch")
    render_board("anomaly")
