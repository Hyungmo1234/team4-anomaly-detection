"""플롯리 차트. 타임라인은 구간 최댓값을 남겨 짧은 스파이크가 지워지지 않게 한다."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

FONT = "Noto Sans CJK KR, Noto Sans CJK, sans-serif"


def empty_fig(message: str):
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(size=14, family=FONT))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, "")


def _layout(fig, title: str, height: int = 300):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family=FONT)),
        height=height,
        margin=dict(l=48, r=16, t=46, b=36),
        template="plotly_white",
        font=dict(family=FONT, size=12),
        legend=dict(orientation="h", yanchor="top", y=-0.18, font=dict(size=11)),
    )
    return fig


def peak_index(values, max_points: int = 3500) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n <= max_points:
        return np.arange(n)
    edges = np.linspace(0, n, max_points + 1).astype(int)
    chosen = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop <= start:
            continue
        segment = y[start:stop]
        if np.isfinite(segment).any():
            chosen.append(start + int(np.nanargmax(segment)))
        else:
            chosen.append(start)
    return np.unique(np.asarray(chosen, dtype=int))


def spike_index(values, max_points: int = 3500) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    center = np.nanmedian(y) if np.isfinite(y).any() else 0.0
    return peak_index(np.abs(y - center), max_points)


def scatter_index(flags, max_points: int = 3500, seed: int = 42) -> np.ndarray:
    flags = np.asarray(flags, dtype=bool)
    ano = np.flatnonzero(flags)
    normal = np.flatnonzero(~flags)
    rng = np.random.default_rng(seed)
    if len(ano) >= max_points:
        return np.sort(rng.choice(ano, max_points, replace=False))
    room = max_points - len(ano)
    if len(normal) > room:
        normal = rng.choice(normal, room, replace=False)
    return np.sort(np.concatenate([ano, np.asarray(normal, dtype=int)]))


def add_windows(fig, windows, tmin, tmax):
    if not windows or tmin is None or tmax is None:
        return fig
    tmin = pd.Timestamp(tmin)
    tmax = pd.Timestamp(tmax)
    for window in windows:
        start = pd.Timestamp(window.start)
        end = pd.Timestamp(window.end)
        if end < tmin or start > tmax:
            continue
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor="rgba(176, 48, 48, 0.16)",
            line_width=0,
            annotation_text=window.name,
            annotation_position="top left",
        )
    return fig


def missing_bar(table: pd.DataFrame):
    if table is None or table.empty:
        return empty_fig("결측이 없습니다")
    view = table.sort_values("결측 수", ascending=False).head(25)
    view = view[view["결측 수"] > 0]
    if view.empty:
        return empty_fig("결측이 없습니다")
    fig = px.bar(view, x="컬럼", y="결측 수")
    fig.update_traces(marker_color="#1f6f8b")
    return _layout(fig, "결측 수")


def dtype_pie(counts: dict):
    if not counts:
        return empty_fig("열이 없습니다")
    fig = px.pie(names=list(counts), values=list(counts.values()))
    return _layout(fig, "열 타입")


def corr_heatmap(df: pd.DataFrame, cols: list[str]):
    use = [c for c in cols if c in df.columns][:15]
    if len(use) < 2:
        return empty_fig("상관을 그릴 수치 열이 부족합니다")
    corr = df[use].corr(numeric_only=True)
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    return _layout(fig, "상관")


def distribution(series: pd.Series, name: str):
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return empty_fig("그릴 값이 없습니다")
    if len(values) > 8000:
        values = values.iloc[:: max(len(values) // 8000, 1)]
    fig = px.histogram(x=values, nbins=40)
    fig.update_traces(marker_color="#1f6f8b")
    fig.update_layout(xaxis_title=name, yaxis_title="행 수")
    return _layout(fig, f"{name} 분포")


def sensor_preview(times, values, name: str, windows=()):
    values = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce"), dtype=float)
    idx = spike_index(values)
    x = pd.to_datetime(pd.Series(times)).iloc[idx] if times is not None else idx
    fig = go.Figure(go.Scatter(x=x, y=values[idx], mode="lines", line=dict(width=1.2, color="#1f6f8b"), name=name))
    if times is not None and len(times):
        add_windows(fig, windows, pd.to_datetime(pd.Series(times)).min(), pd.to_datetime(pd.Series(times)).max())
    fig.update_layout(xaxis_title="시간" if times is not None else "행", yaxis_title=name)
    return _layout(fig, f"{name} 미리보기")


def score_timeline(times, scores, threshold: float, windows=(), name: str = "점수"):
    scores = np.asarray(scores, dtype=float)
    idx = peak_index(scores)
    x = pd.to_datetime(pd.Series(times)).iloc[idx] if times is not None else idx
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=scores[idx], mode="lines", line=dict(width=1.2, color="#1f6f8b"), name=name))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#b03030", annotation_text="임계값")
    if times is not None and len(times):
        clock = pd.to_datetime(pd.Series(times))
        add_windows(fig, windows, clock.min(), clock.max())
    return _layout(fig, "이상 점수")


def score_hist(scores, threshold: float):
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) > 20000:
        scores = scores[:: max(len(scores) // 20000, 1)]
    fig = px.histogram(x=scores, nbins=50)
    fig.update_traces(marker_color="#5b8fa8")
    fig.add_vline(x=threshold, line_dash="dash", line_color="#b03030")
    fig.update_layout(xaxis_title="점수", yaxis_title="행 수")
    return _layout(fig, "점수 분포")


def pca_scatter(coords, color, color_name: str = "구분"):
    if coords is None or len(coords) == 0:
        return empty_fig("산점도를 만들 수 없습니다")
    labels = pd.Series(color).astype(str).to_numpy()
    if len(np.unique(labels)) == 2:
        minority = pd.Series(labels).value_counts().idxmin()
        idx = scatter_index(labels == minority)
    elif len(labels) > 3500:
        idx = np.sort(np.random.default_rng(42).choice(len(labels), 3500, replace=False))
    else:
        idx = np.arange(len(labels))
    fig = px.scatter(x=coords[idx, 0], y=coords[idx, 1], color=labels[idx], opacity=0.75)
    fig.update_layout(xaxis_title="PC1", yaxis_title="PC2")
    fig.update_traces(marker=dict(size=6))
    return _layout(fig, f"PCA ({color_name})")


def bar_values(names, values, title: str, color: str = "#1f6f8b"):
    if names is None or len(names) == 0:
        return empty_fig("값이 없습니다")
    order = np.argsort(np.asarray(values, dtype=float))
    names = [names[i] for i in order]
    values = np.asarray(values, dtype=float)[order]
    fig = px.bar(x=values, y=names, orientation="h")
    fig.update_traces(marker_color=color)
    fig.update_layout(xaxis_title="", yaxis_title="")
    return _layout(fig, title)


def cluster_heatmap(centers: np.ndarray, names: list[str]):
    if centers is None or len(centers) == 0:
        return empty_fig("군집 중심이 없습니다")
    centers = np.asarray(centers, dtype=float)
    variance = centers.var(axis=0)
    keep = np.argsort(variance)[::-1][:20]
    block = centers[:, keep]
    fig = px.imshow(
        block,
        x=[names[i] for i in keep],
        y=[f"군집 {i}" for i in range(len(block))],
        color_continuous_scale="RdBu_r",
        aspect="auto",
    )
    return _layout(fig, "군집 중심")


def lead_bars(rows: list[dict]):
    if not rows:
        return empty_fig("선행시간이 없습니다")
    names = [row["name"] for row in rows]
    hours = [0 if row.get("lead_hours") is None else row["lead_hours"] for row in rows]
    text = []
    for row, hour in zip(rows, hours):
        if row.get("n_before", 0) == 0:
            text.append("표본 없음")
        elif not row.get("crossed"):
            text.append("미검출")
        elif row.get("censored"):
            text.append(f"≥{hour:.1f}h")
        else:
            text.append(f"{hour:.1f}h")
    fig = px.bar(x=names, y=hours, text=text)
    fig.update_traces(marker_color="#1f6f8b", textposition="outside")
    fig.update_layout(yaxis_title="시간", xaxis_title="")
    return _layout(fig, "고장 선행시간")


def confusion_fig(matrix, classes):
    if matrix is None:
        return empty_fig("혼동행렬이 없습니다")
    fig = px.imshow(
        np.asarray(matrix),
        x=[str(c) for c in classes],
        y=[str(c) for c in classes],
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig.update_layout(xaxis_title="예측", yaxis_title="실제")
    return _layout(fig, "혼동행렬")


def roc_overlay(rows: list[dict]):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="기준", line=dict(dash="dash", color="#99a")))
    drawn = 0
    for row in rows:
        fpr, tpr = row.get("_fpr"), row.get("_tpr")
        if not fpr or not tpr:
            continue
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{row.get('모델')}"))
        drawn += 1
    if drawn == 0:
        return empty_fig("ROC를 그릴 이진 점수가 없습니다")
    fig.update_layout(xaxis_title="거짓 양성 비율", yaxis_title="재현율")
    return _layout(fig, "ROC")


def pr_overlay(rows: list[dict]):
    fig = go.Figure()
    drawn = 0
    for row in rows:
        recall, precision = row.get("_recall"), row.get("_precision")
        if not recall or not precision:
            continue
        fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"{row.get('모델')}"))
        drawn += 1
    if drawn == 0:
        return empty_fig("PR 곡선을 그릴 이진 점수가 없습니다")
    fig.update_layout(xaxis_title="재현율", yaxis_title="정밀도")
    return _layout(fig, "정밀도-재현율")


def metric_bars(rows: list[dict], column: str, title: str):
    names, values = [], []
    for row in rows:
        value = row.get(column)
        if value is None:
            continue
        names.append(f"{row.get('구분')} · {row.get('모델')}")
        values.append(value)
    if not names:
        return empty_fig("비교할 지표가 없습니다")
    fig = px.bar(x=names, y=values)
    fig.update_traces(marker_color="#1f6f8b")
    fig.update_layout(xaxis_title="", yaxis_title=column)
    return _layout(fig, title)


def pred_vs_actual(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if len(y) > 4000:
        idx = np.linspace(0, len(y) - 1, 4000).astype(int)
        y, pred = y[idx], pred[idx]
    fig = px.scatter(x=y, y=pred, opacity=0.6)
    lo = float(np.nanmin([np.nanmin(y), np.nanmin(pred)]))
    hi = float(np.nanmax([np.nanmax(y), np.nanmax(pred)]))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y=x", line=dict(dash="dash", color="#b03030")))
    fig.update_traces(marker=dict(size=6, color="#1f6f8b"), selector=dict(mode="markers"))
    fig.update_layout(xaxis_title="실제", yaxis_title="예측")
    return _layout(fig, "예측과 실제")


def residual_hist(y_true, y_pred):
    resid = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    if len(resid) > 8000:
        resid = resid[:: max(len(resid) // 8000, 1)]
    fig = px.histogram(x=resid, nbins=40)
    fig.update_traces(marker_color="#5b8fa8")
    fig.update_layout(xaxis_title="잔차 (실제-예측)", yaxis_title="행 수")
    return _layout(fig, "잔차 분포")


def residual_vs_pred(y_true, y_pred):
    pred = np.asarray(y_pred, dtype=float)
    resid = np.asarray(y_true, dtype=float) - pred
    if len(pred) > 4000:
        idx = np.linspace(0, len(pred) - 1, 4000).astype(int)
        pred, resid = pred[idx], resid[idx]
    fig = px.scatter(x=pred, y=resid, opacity=0.6)
    fig.add_hline(y=0, line_dash="dash", line_color="#b03030")
    fig.update_traces(marker=dict(size=6, color="#1f6f8b"))
    fig.update_layout(xaxis_title="예측", yaxis_title="잔차")
    return _layout(fig, "잔차와 예측")


def class_f1_bar(per_class: dict):
    if not per_class:
        return empty_fig("클래스별 F1이 없습니다")
    fig = px.bar(x=list(per_class), y=list(per_class.values()))
    fig.update_traces(marker_color="#1f6f8b")
    fig.update_layout(xaxis_title="클래스", yaxis_title="F1")
    return _layout(fig, "클래스별 F1")


def hdd_failures_by_model(df: pd.DataFrame):
    if "serial_number" not in df.columns or "model" not in df.columns or "failure" not in df.columns:
        return empty_fig("모델별 고장에 필요한 열이 없습니다")
    grouped = df.groupby("serial_number", observed=True)
    model = grouped["model"].first().astype(str)
    failed = pd.to_numeric(grouped["failure"].max(), errors="coerce").fillna(0) > 0
    tab = pd.DataFrame({"model": model.to_numpy(), "failed": failed.to_numpy()})
    summary = (
        tab.groupby("model", observed=True)
        .agg(드라이브=("failed", "size"), 고장=("failed", "sum"))
        .reset_index()
        .sort_values(["고장", "드라이브"], ascending=False)
    )
    fig = px.bar(
        summary,
        x="model",
        y=["드라이브", "고장"],
        barmode="group",
        labels={"model": "모델", "value": "대수", "variable": ""},
    )
    fig.update_layout(xaxis_tickangle=-30)
    return _layout(fig, "모델별 드라이브와 고장", height=360)


def hdd_smart_before_failure(df: pd.DataFrame, horizon: int = 90, healthy_cap: int = 400):
    sensors = ("smart_5_raw", "smart_197_raw", "smart_198_raw")
    needed = ("date", "serial_number", "failure", *sensors)
    if any(col not in df.columns for col in needed):
        return empty_fig("SMART 추세에 필요한 열이 없습니다")
    if "failed_drive" in df.columns:
        failed_flag = df.groupby("serial_number", observed=True)["failed_drive"].max()
    else:
        failed_flag = df.groupby("serial_number", observed=True)["failure"].max()
    failed_flag = pd.to_numeric(failed_flag, errors="coerce").fillna(0) > 0
    failed_ids = failed_flag[failed_flag].index
    healthy_ids = failed_flag[~failed_flag].index.to_numpy()
    if len(healthy_ids) > healthy_cap:
        healthy_ids = np.random.default_rng(42).choice(healthy_ids, healthy_cap, replace=False)
    failed_rows = df.loc[df["serial_number"].isin(failed_ids)]
    fail_day = failed_rows.loc[pd.to_numeric(failed_rows["failure"], errors="coerce").fillna(0) > 0]
    fail_day = fail_day.groupby("serial_number", observed=True)["date"].min()
    missing = [serial for serial in failed_ids if serial not in fail_day.index]
    if missing:
        last = failed_rows.loc[failed_rows["serial_number"].isin(missing)].groupby("serial_number", observed=True)["date"].max()
        fail_day = pd.concat([fail_day, last])
    healthy_rows = df.loc[df["serial_number"].isin(healthy_ids)]
    end_day = healthy_rows.groupby("serial_number", observed=True)["date"].max()

    def align(part: pd.DataFrame, anchors: pd.Series, name: str) -> pd.DataFrame:
        view = part.loc[:, ["serial_number", "date", *sensors]].copy()
        view["anchor"] = view["serial_number"].map(anchors)
        view = view.dropna(subset=["anchor"])
        view["days"] = (view["date"] - view["anchor"]).dt.days
        view = view[(view["days"] >= -horizon) & (view["days"] <= 0)]
        melted = view.melt(id_vars=["days"], value_vars=list(sensors), var_name="sensor", value_name="value")
        melted["hit"] = pd.to_numeric(melted["value"], errors="coerce").fillna(0) > 0
        med = melted.groupby(["days", "sensor"], observed=True)["hit"].mean().mul(100).reset_index(name="value")
        med["집단"] = name
        return med

    if len(failed_ids) == 0 and len(healthy_ids) == 0:
        return empty_fig("드라이브가 없습니다")
    pieces = []
    if len(failed_ids):
        pieces.append(align(failed_rows, fail_day, "고장 (고장일=0)"))
    if len(healthy_ids):
        pieces.append(align(healthy_rows, end_day, "정상 (마지막 날=0)"))
    med = pd.concat(pieces, ignore_index=True)
    if med.empty:
        return empty_fig("추세를 그릴 날이 없습니다")
    med["센서"] = med["sensor"].map(
        {
            "smart_5_raw": "SMART 5 재할당",
            "smart_197_raw": "SMART 197 보류 섹터",
            "smart_198_raw": "SMART 198 보정 불가",
        }
    )
    fig = px.line(
        med,
        x="days",
        y="value",
        color="집단",
        facet_row="센서",
        markers=False,
        labels={"days": "기준일까지 남은 날 (0=기준)", "value": "0보다 큰 비율 (%)", "집단": ""},
    )
    fig.update_yaxes(matches=None, range=[0, 100])
    fig.for_each_annotation(lambda ann: ann.update(text=ann.text.split("=")[-1]))
    return _layout(fig, "고장 전 SMART 5·197·198 (0 초과 비율)", height=560)


def support_bar(y_true, classes):
    y = pd.Series(y_true).astype(str)
    counts = y.value_counts()
    labels = [str(c) for c in classes] if classes else list(counts.index)
    values = [int(counts.get(label, 0)) for label in labels]
    fig = px.bar(x=labels, y=values)
    fig.update_traces(marker_color="#5b8fa8")
    fig.update_layout(xaxis_title="클래스", yaxis_title="평가 행")
    return _layout(fig, "클래스 개수")
