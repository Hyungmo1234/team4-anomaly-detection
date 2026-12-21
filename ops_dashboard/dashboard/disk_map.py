"""전체 디스크 현황의 디스크 맵 (Plotly). 디스크 1대 = 타일 1장, 제조사별로 묶어 그린다.

타일 가운데에 투명 점을 하나씩 두고, 그 점의 클릭을 Streamlit on_select로 받아 디스크를 고른다.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

import pandas as pd
import plotly.graph_objects as go

from dashboard.disks import STATE_MISSING, STATE_NORMAL, relative_score
from dashboard.style import MARK, MUTED, NORMAL, STATE_COLOR

COLS = 8
HEADER_H = 0.45   # 제조사 머리글 높이 (타일 1칸 = 1)
ROW_PX = 84       # 타일 1줄의 화면 높이(px)
GROUP_PREFIX = "group|"
FONT = "Malgun Gothic, Apple SD Gothic Neo, sans-serif"


@dataclass(frozen=True)
class Tile:
    key: str          # drive_key, 묶음 타일은 "group|제조사|모델"
    maker: str
    title: str
    value: str
    state: str
    spark: list[float]  # 0~1 높이 (임계값 기준), 데이터 없는 날은 NaN
    hover: str
    is_group: bool = False
    count: int = 1      # 머리글 대수에 더할 수 (묶음 타일은 정상 대수)


def group_key(maker: str, model: str) -> str:
    return f"{GROUP_PREFIX}{maker}|{model}"


def short_model(maker: str, model: str) -> str:
    """'TOSHIBA MG07ACA14TA' → 'MG07ACA14TA'."""
    head = model.split(" ", 1)
    return head[1] if len(head) == 2 and head[0].lower() in (maker.lower(), "toshiba", "hgst", "wdc") else model


def disk_tiles(tiles: pd.DataFrame, sparks: pd.DataFrame) -> list[Tile]:
    out = []
    for r in tiles.itertuples(index=False):
        if r.state == STATE_MISSING:
            value = f"미수신 {r.days_missing}일"
        else:
            value = f"{r.risk_score:.4f}" + (f" · {r.streak}일" if r.streak else "")
        row = sparks.loc[r.drive_key] if r.drive_key in sparks.index else pd.Series(dtype=float)
        spark = [relative_score(v, r.tier1_thr, r.tier2_thr) if pd.notna(v) else float("nan") for v in row]
        hours = f"<br>가동 {r.power_on_hours:,.0f}시간" if pd.notna(r.power_on_hours) else ""
        hover = (f"<b>{escape(r.serial_number)}</b><br>{escape(r.model)}<br>{r.state} · 위험 점수 {r.risk_score:.4f}"
                 f"<br>연속 경보 {r.streak}일{hours}<br>마지막 수신 {r.last_date:%Y-%m-%d}")
        out.append(Tile(r.drive_key, r.manufacturer, r.serial_number, value, r.state, spark, hover))
    return out


def group_tiles(groups: pd.DataFrame) -> list[Tile]:
    return [Tile(group_key(g.manufacturer, g.model), g.manufacturer, short_model(g.manufacturer, g.model),
                 f"정상 {g.n_normal:,}대", STATE_NORMAL, [], f"<b>{escape(g.model)}</b><br>정상 {g.n_normal:,}대 (묶음)",
                 is_group=True, count=int(g.n_normal))
            for g in groups.itertuples(index=False)]


def _place(tiles: list[Tile]) -> tuple[list[tuple[Tile, float, float]], list[tuple[str, int, float]], float]:
    """타일 좌상단 좌표와 제조사 머리글 위치, 전체 높이(칸)."""
    placed, headers, y = [], [], 0.0
    makers = sorted({t.maker for t in tiles})  # 정렬 방식이 바뀌어도 제조사 순서는 그대로
    for maker in makers:
        mine = [t for t in tiles if t.maker == maker]
        headers.append((maker, sum(t.count for t in mine), y))
        y += HEADER_H
        for k, t in enumerate(mine):
            r, c = divmod(k, COLS)
            placed.append((t, float(c), y + r))
        y += -(-len(mine) // COLS)
    return placed, headers, y


def _tile_shape(t: Tile, x: float, y: float, selected: bool) -> dict:
    color, bg = STATE_COLOR[t.state]
    line_color = color if t.state != STATE_NORMAL else "#D1D5DB"
    dash = "dash" if t.state == STATE_MISSING or t.is_group else "solid"
    if t.is_group:
        line_color, bg = NORMAL, "#F9FAFB"
    return dict(type="rect", x0=x + 0.03, x1=x + 0.97, y0=y + 0.06, y1=y + 0.94, layer="below", fillcolor=bg,
                line=dict(color=MARK if selected else line_color, width=3 if selected else 1,
                          dash="solid" if selected else dash))


def _spark_xy(spark: list[float], x: float, y: float) -> tuple[list, list]:
    """타일 아래쪽 미니 추이선 좌표. 데이터 없는 날은 끊고, 타일 끝에서도 끊는다(None)."""
    step = 0.82 / max(len(spark) - 1, 1)
    xs = [x + 0.09 + i * step for i in range(len(spark))] + [None]
    ys = [None if pd.isna(v) else y + 0.86 - 0.2 * v for v in spark] + [None]
    return xs, ys


def disk_map(tiles: list[Tile], selected: str | None) -> tuple[go.Figure, list[str]]:
    """디스크 맵 그림과, 클릭 점 순서대로의 타일 키 목록."""
    placed, headers, total_h = _place(tiles)
    sparks: dict[str, tuple[list, list]] = {}
    for t, x, y in placed:
        if t.spark:
            xs, ys = _spark_xy(t.spark, x, y)
            line = sparks.setdefault(STATE_COLOR[t.state][0], ([], []))
            line[0].extend(xs)
            line[1].extend(ys)

    fig = go.Figure()
    for color, (xs, ys) in sparks.items():
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=1.4), hoverinfo="skip")
    lx = [x + 0.09 for _, x, _ in placed]
    fig.add_scatter(x=lx, y=[y + 0.27 for *_, y in placed], text=[f"<b>{escape(t.title)}</b>" for t, *_ in placed],
                    mode="text", textposition="middle right", hoverinfo="skip",
                    textfont=dict(size=12, color="#1F2937", family=FONT))
    fig.add_scatter(x=lx, y=[y + 0.52 for *_, y in placed], text=[escape(t.value) for t, *_ in placed],
                    mode="text", textposition="middle right", hoverinfo="skip",
                    textfont=dict(size=12, family=FONT,
                                  color=[MUTED if t.state == STATE_MISSING else STATE_COLOR[t.state][0]
                                         for t, *_ in placed]))
    # 클릭을 받는 투명 점. 마지막 trace여야 한다 (view_disks가 curve_number로 찾는다)
    keys = [t.key for t, *_ in placed]
    fig.add_scatter(x=[x + 0.5 for _, x, _ in placed], y=[y + 0.5 for *_, y in placed], customdata=keys,
                    hovertext=[t.hover for t, *_ in placed], hovertemplate="%{hovertext}<extra></extra>",
                    mode="markers", marker=dict(size=40, color="rgba(0,0,0,0)", symbol="square"),
                    selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    fig.update_layout(
        shapes=[_tile_shape(t, x, y, t.key == selected) for t, x, y in placed],
        annotations=[dict(x=0.03, y=y + HEADER_H / 2 + 0.05, xanchor="left", yanchor="middle", showarrow=False,
                          text=f"<b>{escape(m)}</b>  <span style='color:{MUTED}'>{n:,}대</span>",
                          font=dict(size=13, family=FONT)) for m, n, y in headers],
        height=int(total_h * ROW_PX) + 10, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", hovermode="closest", hoverdistance=-1,
        clickmode="event+select", dragmode=False, hoverlabel=dict(font_size=12, font_family=FONT),
    )
    fig.update_xaxes(range=[0, COLS], visible=False, fixedrange=True)
    fig.update_yaxes(range=[total_h, 0], visible=False, fixedrange=True)
    return fig, keys
