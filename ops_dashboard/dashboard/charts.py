"""Plotly 차트."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.data import SMART_COLS, SMART_LABELS, TIER_HIGH, TIER_LABEL, TIER_WATCH
from dashboard.style import HIGH, NAVY, TIER_COLOR, WATCH

_AXIS = dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.2)", linecolor="rgba(148,163,184,0.25)",
             tickfont=dict(color="#94A3B8"), title=dict(font=dict(color="#94A3B8")))
DARK = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#CBD5E1"),
    xaxis=_AXIS, yaxis=_AXIS, colorway=[NAVY, "#A78BFA", "#2DD4BF"]))
BASE_LAYOUT = dict(
    template=DARK,
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#CBD5E1")),
    font=dict(family="Pretendard, Malgun Gothic, Apple SD Gothic Neo, sans-serif", size=12, color="#CBD5E1"),
    hoverlabel=dict(font_size=12, bgcolor="#0F172A", bordercolor="#334155", font_color="#E2E8F0"),
    bargap=0.25,
)


DAY_FMT = ("%m-%d", "%Y-%m-%d")            # (축 눈금, 마우스 올렸을 때)
MINUTE_FMT = ("%H:%M", "%m-%d %H:%M")


def _fmt(minute: bool) -> tuple[str, str]:
    return MINUTE_FMT if minute else DAY_FMT


def daily_trend(counts: pd.DataFrame, minute: bool = False) -> go.Figure:
    """일별(minute=True면 1분별) 고위험/주의 경보 대수 누적 막대. 아래가 주의, 위가 고위험."""
    tick, hover = _fmt(minute)
    fig = go.Figure()
    for tier in (TIER_WATCH, TIER_HIGH):
        sub = counts[counts["tier"] == tier]
        if sub.empty:
            continue
        fig.add_bar(x=sub["date"], y=sub["count"], name=TIER_LABEL[tier], marker_color=TIER_COLOR[tier],
                    hovertemplate="%{x|" + hover + "}<br>" + TIER_LABEL[tier] + " %{y:,}대<extra></extra>")
    fig.update_layout(barmode="stack", height=320, **BASE_LAYOUT)
    fig.update_xaxes(tickformat=tick)
    fig.update_yaxes(title_text="대수", rangemode="tozero")
    return fig


def distribution(alerts: pd.DataFrame, by: str, top: int = 10) -> go.Figure:
    """by(제조사 또는 모델)별 고위험/주의 대수 가로 누적 막대. 많은 순으로 위에서부터."""
    pivot = alerts.groupby([by, "tier"]).size().unstack(fill_value=0)
    for tier in (TIER_WATCH, TIER_HIGH):
        if tier not in pivot.columns:
            pivot[tier] = 0
    pivot["total"] = pivot[TIER_WATCH] + pivot[TIER_HIGH]
    pivot = pivot.sort_values("total", ascending=False).head(top).iloc[::-1]
    fig = go.Figure()
    for tier in (TIER_HIGH, TIER_WATCH):
        fig.add_bar(y=pivot.index, x=pivot[tier], orientation="h", name=TIER_LABEL[tier],
                    marker_color=TIER_COLOR[tier],
                    hovertemplate="%{y}<br>" + TIER_LABEL[tier] + " %{x:,}대<extra></extra>")
    fig.update_layout(barmode="stack", height=320, **BASE_LAYOUT)
    fig.update_layout(legend_traceorder="normal")  # 범례를 왼쪽 차트와 같은 고위험 → 주의 순서로
    fig.update_xaxes(title_text="대수", rangemode="tozero")
    return fig


def score_history(hist: pd.DataFrame, tier1: float, tier2: float, minute: bool = False) -> go.Figure:
    """위험 점수 추이 + 1·2티어 임계선. 점 색은 그날(그 분) 등급."""
    tick, hover = _fmt(minute)
    fig = go.Figure()
    fig.add_scatter(x=hist["date"], y=hist["risk_score"], mode="lines+markers", name="위험 점수",
                    line=dict(color=NAVY, width=2),
                    marker=dict(color=[TIER_COLOR[t] for t in hist["tier"]], size=7),
                    hovertemplate="%{x|" + hover + "}<br>점수 %{y:.4f}<extra></extra>")
    fig.add_hline(y=tier2, line_dash="dash", line_color=HIGH, annotation_text=f"2티어 {tier2:.4f}",
                  annotation_position="top right", annotation_font_color=HIGH)
    fig.add_hline(y=tier1, line_dash="dash", line_color=WATCH, annotation_text=f"1티어 {tier1:.4f}",
                  annotation_position="bottom right", annotation_font_color=WATCH)
    lo = min(hist["risk_score"].min(), tier1)
    pad = max((1 - lo) * 0.08, 0.001)
    fig.update_layout(height=330, showlegend=False, **BASE_LAYOUT)
    fig.update_yaxes(range=[max(lo - pad, 0), 1 + pad * 0.3], tickformat=".3f" if tier1 > 0.9 else ".2f")
    fig.update_xaxes(tickformat=tick)
    return fig


def smart_history(hist: pd.DataFrame, minute: bool = False) -> go.Figure:
    tick, hover = _fmt(minute)
    fig = make_subplots(rows=2, cols=2, subplot_titles=[SMART_LABELS[c] for c in SMART_COLS],
                        vertical_spacing=0.2, horizontal_spacing=0.1)
    for i, col in enumerate(SMART_COLS):
        fig.add_scatter(x=hist["date"], y=hist[col], mode="lines", line=dict(color=NAVY, width=2),
                        hovertemplate="%{x|" + hover + "}<br>%{y:,.0f}<extra></extra>", row=i // 2 + 1, col=i % 2 + 1)
    fig.update_layout(height=330, showlegend=False, **{**BASE_LAYOUT, "margin": dict(l=10, r=10, t=40, b=10)})
    fig.update_annotations(font_size=12)
    fig.update_xaxes(tickformat=tick)
    fig.update_yaxes(rangemode="tozero")
    return fig


def readings_chart(df: pd.DataFrame, tier1: float, tier2: float) -> go.Figure:
    """15초 기록: 위험 점수(왼쪽 축, 점 색 = 그때 등급) + 온도(오른쪽 축)."""
    colors = {"위험": HIGH, "주의": WATCH}
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=df["time"], y=df["risk_score"], mode="lines+markers", name="위험 점수",
                    line=dict(color=NAVY, width=2), marker=dict(size=5, color=[colors.get(v, NAVY) for v in df["level"]]),
                    customdata=df[["level", "reason"]].to_numpy(),
                    hovertemplate="%{x|%H:%M:%S}<br>점수 %{y:.4f} · %{customdata[0]}<br>%{customdata[1]}<extra></extra>")
    if df["temperature"].notna().any():
        fig.add_scatter(x=df["time"], y=df["temperature"], mode="lines", name="온도(°C)", secondary_y=True,
                        line=dict(color="#64748B", width=1.5, dash="dot"),
                        hovertemplate="%{x|%H:%M:%S}<br>%{y:.0f}°C<extra></extra>")
    fig.add_hline(y=tier2, line_dash="dash", line_color=HIGH, annotation_text=f"위험 {tier2:.4f}",
                  annotation_position="top right", annotation_font_color=HIGH)
    fig.add_hline(y=tier1, line_dash="dash", line_color=WATCH, annotation_text=f"주의 {tier1:.4f}",
                  annotation_position="bottom right", annotation_font_color=WATCH)
    fig.update_layout(height=330, **BASE_LAYOUT)
    fig.update_yaxes(title_text="위험 점수", range=[0, 1.02], secondary_y=False)
    fig.update_yaxes(title_text="온도(°C)", rangemode="tozero", showgrid=False, secondary_y=True)
    fig.update_xaxes(tickformat="%H:%M:%S")
    return fig
