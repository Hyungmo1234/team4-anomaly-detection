"""색과 카드 스타일. 고위험 빨강 / 주의 주황 / 정상 초록을 화면 전체에서 같은 뜻으로만 쓴다."""

from __future__ import annotations

import html

import streamlit as st

# 다크 테마 (.streamlit/config.toml base = "dark"). 상태 색은 어두운 배경에서 잘 보이게 밝은 톤.
HIGH = "#EF4444"
WATCH = "#F59E0B"
NORMAL = "#22C55E"
NAVY = "#60A5FA"      # 추이 선 (예전 이름 그대로)
MUTED = "#94A3B8"
MISSING = "#64748B"
MARK = "#3B82F6"  # 선택 표시
TEXT = "#E2E8F0"
SURFACE = "#111A2C"
LINE = "#1F2A40"
TIER_COLOR = {2: HIGH, 1: WATCH, 0: NORMAL}
# 상태 → (글자·테두리 색, 배경색)
STATE_COLOR = {"고위험": (HIGH, "#2A1418"), "주의": (WATCH, "#2A2010"), "정상": (NORMAL, SURFACE),
               "미수신": (MUTED, "#0F172A")}


def tint(hex_color: str, alpha: float) -> str:
    """'#RRGGBB' → 'rgba(r, g, b, alpha)'."""
    n = int(hex_color.lstrip("#"), 16)
    return f"rgba({(n >> 16) & 255}, {(n >> 8) & 255}, {n & 255}, {alpha})"


CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2rem; }}
.stApp {{ background: radial-gradient(1200px 600px at 10% -10%, rgba(59,130,246,0.08), transparent 60%),
                     radial-gradient(900px 500px at 100% 0%, rgba(34,197,94,0.05), transparent 60%), #0B1220; }}
.ops-title {{ font-size: 1.65rem; font-weight: 750; margin: 0; letter-spacing: -0.02em; color: #F8FAFC; }}
.ops-sub {{ color: {MUTED}; font-size: 0.85rem; margin-top: 0.1rem; }}
.ops-badge {{ display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.22rem 0.7rem; border-radius: 999px;
             font-size: 0.8rem; font-weight: 650; margin-left: 0.4rem; border: 1px solid currentColor; }}
.ops-badge .pulse {{ width: 7px; height: 7px; border-radius: 50%; background: currentColor; position: relative; }}
.ops-badge .pulse::after {{ content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 2px solid currentColor;
                           animation: ops-ping 1.8s cubic-bezier(0,0,0.2,1) infinite; }}
@keyframes ops-ping {{ 0% {{ transform: scale(0.5); opacity: 0.8; }} 80%, 100% {{ transform: scale(1.7); opacity: 0; }} }}
.ops-card {{ position: relative; border: 1px solid {LINE}; border-radius: 16px; padding: 0.95rem 1.1rem 0.9rem;
            height: 100%; background: linear-gradient(180deg, #131D31 0%, {SURFACE} 100%);
            box-shadow: 0 10px 30px -18px rgba(0,0,0,0.8); overflow: hidden; }}
.ops-card .t {{ color: {MUTED}; font-size: 0.82rem; font-weight: 600; display: flex; align-items: center; gap: 0.45rem; }}
.ops-card .t .dot {{ width: 8px; height: 8px; border-radius: 50%; }}
.ops-card .v {{ font-size: 2.05rem; font-weight: 780; line-height: 1.2; margin: 0.25rem 0 0.15rem; letter-spacing: -0.02em;
               font-variant-numeric: tabular-nums; color: #F8FAFC; }}
.ops-card .s {{ color: {MUTED}; font-size: 0.78rem; }}
.ops-card.alert-high {{ border-color: rgba(239,68,68,0.85) !important; animation: kpi-high 1.1s ease-in-out infinite; }}
.ops-card.alert-watch {{ border-color: rgba(245,158,11,0.75) !important; animation: kpi-watch 1.65s ease-in-out infinite; }}
@keyframes kpi-high {{ 0%, 100% {{ box-shadow: 0 0 0 1px rgba(239,68,68,0.5), 0 0 12px rgba(239,68,68,0.3); }}
                      50% {{ box-shadow: 0 0 0 2px rgba(239,68,68,0.9), 0 0 26px rgba(239,68,68,0.6); }} }}
@keyframes kpi-watch {{ 0%, 100% {{ box-shadow: 0 0 0 1px rgba(245,158,11,0.4), 0 0 10px rgba(245,158,11,0.22); }}
                       50% {{ box-shadow: 0 0 0 2px rgba(245,158,11,0.8), 0 0 22px rgba(245,158,11,0.5); }} }}
@media (prefers-reduced-motion: reduce) {{ .ops-card.alert-high, .ops-card.alert-watch, .ops-badge .pulse::after {{ animation: none; }} }}
.ops-card .glow {{ position: absolute; right: -40px; top: -40px; width: 140px; height: 140px; border-radius: 50%;
                  filter: blur(10px); opacity: 0.55; pointer-events: none; }}
.ops-section {{ font-size: 1.02rem; font-weight: 720; margin: 0.9rem 0 0.35rem 0; color: #F1F5F9; letter-spacing: -0.01em; }}
.ops-info {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.95rem 1.2rem; padding: 1.05rem 1.15rem;
            border: 1px solid {LINE}; border-radius: 16px; background: linear-gradient(180deg, #131D31 0%, {SURFACE} 100%); }}
.ops-info .k {{ color: {MUTED}; font-size: 0.78rem; font-weight: 600; }}
.ops-info .v {{ font-size: 1.0rem; font-weight: 650; color: #F1F5F9; }}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 16px;
            background: {SURFACE}; padding: 0.5rem 0.6rem; box-shadow: 0 10px 30px -20px rgba(0,0,0,0.8); }}
[data-testid="stExpander"] details {{ border-color: {LINE}; border-radius: 14px; background: {SURFACE}; }}
.st-key-go_disks button, .st-key-go_ops button {{ color: #93C5FD; font-weight: 650; padding: 0; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def badge(text: str, color: str, pulse: bool = False) -> str:
    dot = '<span class="pulse"></span>' if pulse else ""
    return (f'<span class="ops-badge" style="color:{color};background:{tint(color, 0.12)};border-color:{tint(color, 0.45)}">'
            f'{dot}{html.escape(text)}</span>')


ALERT_CLASS = {HIGH: "alert-high", WATCH: "alert-watch"}


def kpi_card(title: str, value: str, sub: str, color: str | None = None, alert: bool = True) -> None:
    """KPI 카드. 고위험·주의 색이고 alert(대수가 0보다 큼)면 테두리가 그 색으로 빛난다."""
    accent = color or MARK
    glow = f'<div class="glow" style="background:radial-gradient(circle, {tint(accent, 0.35)}, transparent 70%)"></div>'
    border = f"border-color:{tint(color, 0.45)};" if color else ""
    value_color = f"color:{color};" if color else ""
    cls = f"ops-card {ALERT_CLASS[color]}" if alert and color in ALERT_CLASS else "ops-card"
    st.markdown(
        f'<div class="{cls}" style="{border}">{glow}'
        f'<div class="t"><span class="dot" style="background:{accent};box-shadow:0 0 10px {tint(accent, 0.8)}"></span>'
        f'{html.escape(title)}</div>'
        f'<div class="v" style="{value_color}">{html.escape(value)}</div>'
        f'<div class="s">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def info_grid(items: list[tuple[str, str, str | None]]) -> None:
    """(이름, 값, 값 색) 목록을 2열 격자 카드로 보여 준다."""
    cells = "".join(
        f'<div><div class="k">{html.escape(k)}</div>'
        f'<div class="v" style="{f"color:{c};" if c else ""}">{html.escape(v)}</div></div>'
        for k, v, c in items
    )
    st.markdown(f'<div class="ops-info">{cells}</div>', unsafe_allow_html=True)


def pills_css(widget_key: str, colors: list[str | None]) -> None:
    """st.pills 버튼을 순서대로 상태 색으로 칠한다 (색만이 아니라 글자로도 상태를 쓴다)."""
    rules = "".join(
        f".st-key-{widget_key} button:nth-of-type({i + 1}) {{ color: {c}; border-color: {c}; }}"
        for i, c in enumerate(colors) if c
    )
    st.markdown(f"<style>{rules}</style>", unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="ops-section">{html.escape(title)}</div>', unsafe_allow_html=True)


def fmt_int(v) -> str:
    return f"{int(v):,}"


def _or_zero(v) -> float:
    """None·NaN은 0으로 (화면에 값이 비면 0을 보여 준다)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if v != v else v


def fmt_pct(v) -> str:
    return f"{_or_zero(v) * 100:.1f}%"


def fmt_num(v, digits: int = 2) -> str:
    return f"{_or_zero(v):,.{digits}f}"
