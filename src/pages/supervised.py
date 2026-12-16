"""분류와 회귀."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.catalog import specs_for
from src.charts import (
    bar_values,
    class_f1_bar,
    confusion_fig,
    pr_overlay,
    pred_vs_actual,
    residual_hist,
    residual_vs_pred,
    roc_overlay,
    support_bar,
)
from src.explain import interpret_supervised, top_features
from src.loading import feature_options
from src.presets import get_preset, group_split_column, resolve_default_features
from src.supervised import attach_shap, infer_task, rescore_supervised, run_supervised
from src.ui_board import push_rows, render_board, rows_from_supervised
from src.ui_shell import collect_params, ensure, kpi_row, pick_models, plot_fig, require_df, work_frame


def _best(batch, prefer_pr: bool = False):
    ok = [result for result in batch.results if not result.error and result.metrics]
    if not ok:
        return None

    def score(result):
        if batch.task == "regression":
            r2 = result.metrics.get("r2")
            rmse = result.metrics.get("rmse")
            r2 = r2 if r2 is not None and np.isfinite(r2) else -1e9
            rmse = rmse if rmse is not None and np.isfinite(rmse) else 1e18
            return (r2, -rmse)
        f1 = result.metrics.get("f1")
        pr = result.metrics.get("pr_auc")
        recall = result.metrics.get("recall")
        f1 = f1 if f1 is not None and np.isfinite(f1) else -1
        pr = pr if pr is not None and np.isfinite(pr) else -1
        recall = recall if recall is not None and np.isfinite(recall) else -1
        if prefer_pr:
            return (pr, recall, f1)
        return (f1, pr)

    return max(ok, key=score)


def render() -> None:
    require_df()
    base = st.session_state.processed_df if st.session_state.get("processed_df") is not None else st.session_state.raw_df
    profile = st.session_state.profile
    preset = get_preset(st.session_state.get("preset_id"))
    st.title("7일 고장 예측")
    if preset is not None and preset.id == "backblaze":
        st.caption("기본 타깃은 fail_within_7d입니다. 랜덤 포레스트와 XGBoost를 포함해 분류 모델을 비교합니다.")
    time_col = profile.get("time_col")
    ban = set(profile.get("id_cols") or [])
    if time_col:
        ban.add(time_col)
    if preset is not None:
        labels = set(profile.get("label_cols") or [])
        for col in preset.leak_columns:
            if col not in base.columns or col == preset.suggested_target or col in labels:
                continue
            series = base[col]
            if pd.api.types.is_numeric_dtype(series) and int(series.nunique(dropna=True)) <= 12:
                continue
            ban.add(col)
    targets = [col for col in base.columns if col not in ban]
    if not targets:
        st.error("타깃으로 쓸 열이 없습니다.")
        return
    suggested = preset.suggested_target if preset and preset.suggested_target in targets else targets[0]
    if "sv_target" not in st.session_state or st.session_state.sv_target not in targets:
        st.session_state.sv_target = suggested
    target = st.selectbox("타깃", targets, key="sv_target")
    inferred = infer_task(base[target])
    inferred_ko = {"classification": "분류", "regression": "회귀", "invalid": "사용 불가"}.get(inferred, inferred)
    ensure("sv_task_choice", "자동")
    if st.session_state.sv_task_choice not in ("자동", "분류", "회귀"):
        st.session_state.sv_task_choice = "자동"
    choice = st.radio("과제", ["자동", "분류", "회귀"], horizontal=True, key="sv_task_choice")
    if choice == "분류":
        task = "classification"
    elif choice == "회귀":
        task = "regression"
    else:
        task = inferred
    if preset is not None and preset.split_by == "group":
        st.caption(
            f"자동 판단은 {inferred_ko}입니다. 같은 드라이브의 다른 날이 학습과 평가에 나뉘지 않게 일련번호로 나눕니다. "
            "양성 비율이 낮으면 정확도보다 PR-AUC와 재현율을 봅니다."
        )
    else:
        st.caption(f"자동 판단은 {inferred_ko}입니다. 시간 열이 있으면 뒤쪽을 평가로 남기고 섞지 않습니다.")
    if st.session_state.get("sv_resolved") != task:
        if st.session_state.get("sv_resolved") is not None:
            st.session_state.pop("sv_models", None)
        st.session_state.sv_resolved = task
    if task == "invalid":
        st.error("타깃 값이 한 종류뿐입니다.")
        return
    if task == "classification" and int(base[target].nunique(dropna=True)) > 30:
        st.error("클래스 종류가 30개를 넘습니다. 식별자이거나 회귀로 두는 편이 맞습니다.")
        return

    work, filled = work_frame(extra_skip=[target])
    if filled:
        st.caption("타깃이 아닌 수치 결측을 중앙값으로 채웠습니다. 전처리 화면에서 적용하면 그 설정이 우선입니다.")
    if preset and preset.id == "ai4i" and target == "Machine failure":
        st.caption("TWF, HDF, PWF, OSF, RNF는 고장 모드라 기본 피처에서 빠져 있습니다. 넣으면 정답이 새어 나갑니다.")

    specs, missing = specs_for(task)
    options = [col for col in feature_options(work, profile, preset) if col != target]
    if "sv_features" not in st.session_state:
        st.session_state.sv_features = [col for col in resolve_default_features(preset, options) or options[:12] if col != target]
    st.session_state.sv_features = [col for col in st.session_state.sv_features if col in options]
    ensure("sv_balance", True)
    ensure("sv_test_size", 0.3)
    with st.expander("학습 설정", expanded=False, key="sv_settings"):
        st.multiselect("피처", options, key="sv_features")
        chosen = pick_models(specs, "sv_models")
        if missing:
            st.caption("설치되지 않아 뺀 모델: " + ", ".join(missing))
        columns = st.columns(2)
        with columns[0]:
            st.slider("평가 비율", min_value=0.1, max_value=0.5, step=0.05, key="sv_test_size")
        with columns[1]:
            st.checkbox("클래스 가중치", key="sv_balance")
        if task == "regression":
            st.caption("회귀에서는 클래스 가중치를 쓰지 않습니다.")
        else:
            st.caption("가중치는 로지스틱, 트리, 랜덤포레스트, 엑스트라 트리, HistGB, 선형 SVM, LightGBM에 적용됩니다. XGBoost 이진 분류는 양성 가중치를 씁니다.")
        if any(spec.slow for spec in chosen) and len(work) > 20000:
            st.warning("느린 모델은 행이 많으면 학습 표본을 줄입니다. KNN과 RBF SVM은 평가도 2만 행까지만 점수를 매깁니다.")
        params = collect_params(chosen)

    dataset = st.session_state.get("source_name") or "데이터"
    if st.button("지도학습 실행", type="primary"):
        if not st.session_state.sv_features or not chosen:
            st.error("피처와 모델을 하나 이상 고르세요.")
        else:
            bar = st.progress(0.0, text="준비")

            def on_progress(done, total, name):
                bar.progress(min(done / max(total, 1), 1.0), text=f"{name} ({done}/{total})")

            try:
                batch = run_supervised(
                    work,
                    list(st.session_state.sv_features),
                    target,
                    [spec.key for spec in chosen],
                    params,
                    time_col=time_col,
                    group_col=group_split_column(preset, work.columns),
                    task=task,
                    test_size=float(st.session_state.sv_test_size),
                    class_weight=bool(st.session_state.sv_balance),
                    threshold=float(st.session_state.get("sv_threshold", 0.5)),
                    data_key=(dataset, target, task, len(work)),
                    on_progress=on_progress,
                )
            except Exception as exc:
                bar.empty()
                st.error(str(exc))
            else:
                bar.empty()
                st.session_state.supervised_batch = batch
                push_rows(rows_from_supervised(batch, dataset))

    batch = st.session_state.get("supervised_batch")
    if batch is None or batch.target != target or batch.task != task:
        if batch is not None and (batch.target != target or batch.task != task):
            st.caption("타깃이나 과제가 바뀌었습니다. 다시 학습하면 이 설정으로 갱신됩니다.")
        else:
            st.info("타깃과 모델을 고르고 학습하면 지표와 중요도가 나옵니다.")
        render_board("supervised")
        return
    for warning in batch.warnings:
        st.warning(warning)
    for result in batch.results:
        if result.error:
            st.warning(f"{result.name}: {result.error}")
        elif result.note:
            st.caption(f"{result.name}: {result.note}")
    st.caption(batch.protocol)
    if batch.positive_label is not None:
        st.caption(f"양성 클래스: {batch.positive_label}")

    ok = [result for result in batch.results if not result.error and result.metrics]
    if not ok:
        render_board("supervised")
        return
    names = [result.name for result in ok]
    prefer_pr = bool(preset and preset.emphasize_pr and batch.task == "classification")
    best = _best(batch, prefer_pr=prefer_pr)
    if "sv_focus" not in st.session_state or st.session_state.sv_focus not in names:
        st.session_state.sv_focus = best.name if best else names[0]
    focus_name = st.selectbox("볼 모델", names, key="sv_focus")
    focus = next(result for result in ok if result.name == focus_name)
    binary = batch.task == "classification" and not focus.multiclass and focus.score_test is not None
    if binary:
        ensure("sv_threshold", 0.5)
        st.slider("양성 확률 임계값", min_value=0.05, max_value=0.95, step=0.05, key="sv_threshold")
        threshold = float(st.session_state.sv_threshold)
        if abs(batch.threshold - threshold) > 1e-9:
            rescore_supervised(batch, threshold)
            push_rows(rows_from_supervised(batch, dataset))
    metrics = focus.metrics
    if batch.task == "regression":
        kpi_row(
            [
                ("MAE", f"{metrics.get('mae', float('nan')):.3f}"),
                ("RMSE", f"{metrics.get('rmse', float('nan')):.3f}"),
                ("R²", f"{metrics.get('r2', float('nan')):.3f}"),
                ("학습 행", f"{focus.n_train:,}"),
                ("평가 행", f"{focus.n_test:,}"),
            ]
        )
    else:
        def cell(key):
            value = metrics.get(key)
            return "-" if value is None or not np.isfinite(value) else f"{value:.3f}"

        if prefer_pr:
            kpi_row(
                [
                    ("PR-AUC", cell("pr_auc")),
                    ("재현율", cell("recall")),
                    ("F1", cell("f1")),
                    ("정밀도", cell("precision")),
                    ("ROC-AUC", cell("roc_auc")),
                    ("정확도", cell("accuracy")),
                ]
            )
            st.caption("양성 비율이 약 0.64%라 정확도는 거의 항상 높습니다. PR-AUC와 재현율을 먼저 봅니다.")
        else:
            kpi_row(
                [
                    ("F1", cell("f1")),
                    ("정밀도", cell("precision")),
                    ("재현율", cell("recall")),
                    ("PR-AUC", cell("pr_auc")),
                    ("ROC-AUC", cell("roc_auc")),
                    ("정확도", cell("accuracy")),
                ]
            )
    st.info(interpret_supervised(batch))
    names_top = top_features(focus)
    if names_top:
        st.caption("상위 피처: " + ", ".join(names_top))

    importance = focus.shap_mean if getattr(focus, "shap_mean", None) is not None else focus.importance
    grid = st.columns(2)
    if batch.task == "regression":
        with grid[0]:
            plot_fig(pred_vs_actual(focus.y_test, focus.pred_test))
        with grid[1]:
            plot_fig(residual_hist(focus.y_test, focus.pred_test))
        grid2 = st.columns(2)
        with grid2[0]:
            plot_fig(residual_vs_pred(focus.y_test, focus.pred_test))
        with grid2[1]:
            if importance is None:
                st.info("중요도를 계산하지 못했습니다.")
            else:
                plot_fig(bar_values(focus.feature_names, importance, "피처 중요도"))
    elif focus.multiclass:
        with grid[0]:
            plot_fig(confusion_fig(metrics.get("confusion"), metrics.get("classes") or []))
        with grid[1]:
            plot_fig(class_f1_bar(metrics.get("per_class_f1") or {}))
        grid2 = st.columns(2)
        with grid2[0]:
            plot_fig(support_bar(focus.y_test, metrics.get("classes") or []))
        with grid2[1]:
            if importance is None:
                st.info("중요도를 계산하지 못했습니다.")
            else:
                plot_fig(bar_values(focus.feature_names, importance, "피처 중요도"))
        st.caption("클래스가 여러 개라 ROC·PR 겹침 그림은 그리지 않습니다. F1은 매크로 평균입니다.")
    else:
        curve_row = {
            "모델": focus.name,
            "_fpr": (focus.curves or {}).get("fpr"),
            "_tpr": (focus.curves or {}).get("tpr"),
            "_precision": (focus.curves or {}).get("precision"),
            "_recall": (focus.curves or {}).get("recall"),
        }
        with grid[0]:
            plot_fig(confusion_fig(metrics.get("confusion"), metrics.get("classes") or ["음성", "양성"]))
        with grid[1]:
            plot_fig(roc_overlay([curve_row]))
        grid2 = st.columns(2)
        with grid2[0]:
            plot_fig(pr_overlay([curve_row]))
        with grid2[1]:
            if importance is None:
                st.info("중요도를 계산하지 못했습니다.")
            else:
                plot_fig(bar_values(focus.feature_names, importance, "피처 중요도"))
    if focus.key in {
        "tree",
        "rf",
        "extra_trees",
        "gb",
        "hist_gb",
        "adaboost",
        "xgb",
        "lgbm",
        "tree_reg",
        "rf_reg",
        "gb_reg",
        "hist_gb_reg",
        "xgb_reg",
        "lgbm_reg",
    }:
        if st.button("SHAP 계산 (약 200행)"):
            with st.spinner("트리를 다시 맞춰 SHAP을 계산합니다."):
                try:
                    message = attach_shap(work, batch, focus)
                except Exception as exc:
                    message = f"SHAP 계산 실패: {exc}"
            st.caption(message)
            if getattr(focus, "shap_mean", None) is not None:
                plot_fig(bar_values(focus.feature_names, focus.shap_mean, "SHAP 평균"))
    render_board("supervised")
