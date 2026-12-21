"""색과 카드 스타일. 고위험 빨강 / 주의 주황 / 정상 초록을 화면 전체에서 같은 뜻으로만 쓴다."""

from __future__ import annotations

import html

import streamlit as st

HIGH = "#C62828"
WATCH = "#EF6C00"
NORMAL = "#2E7D32"
NAVY = "#1F3A5F"
MUTED = "#6B7280"
MISSING = "#9CA3AF"
MARK = "#2563EB"  # 선택 표시
TIER_COLOR = {2: HIGH, 1: WATCH, 0: NORMAL}
# 전체 디스크 현황 타일: 상태 → (글자·테두리 색, 배경색)
STATE_COLOR = {"고위험": (HIGH, "#FDECEA"), "주의": (WATCH, "#FFF3E0"), "정상": (NORMAL, "#FFFFFF"),
               "미수신": (MUTED, "#F3F4F6")}

CSS = f"""
<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 2rem; }}
.ops-title {{ font-size: 1.6rem; font-weight: 700; margin: 0; }}
.ops-sub {{ color: {MUTED}; font-size: 0.85rem; margin-top: 0.1rem; }}
.ops-badge {{ display: inline-block; padding: 0.1rem 0.6rem; border-radius: 0.4rem; font-size: 0.8rem;
             font-weight: 600; border: 1.5px solid currentColor; margin-left: 0.4rem; }}
.ops-card {{ border: 1px solid rgba(128,128,128,0.3); border-radius: 0.5rem; padding: 0.8rem 1rem;
            height: 100%; border-left-width: 5px; }}
.ops-card .t {{ color: {MUTED}; font-size: 0.85rem; }}
.ops-card .v {{ font-size: 1.9rem; font-weight: 700; line-height: 1.25; margin: 0.15rem 0; }}
.ops-card .s {{ color: {MUTED}; font-size: 0.78rem; }}
.ops-section {{ font-size: 1.05rem; font-weight: 700; margin: 0.6rem 0 0.2rem 0; }}
.ops-info {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.9rem 1.2rem; padding: 1rem 1.1rem;
            border: 1px solid rgba(128,128,128,0.3); border-radius: 0.5rem; }}
.ops-info .k {{ color: {MUTED}; font-size: 0.8rem; }}
.ops-info .v {{ font-size: 1.0rem; font-weight: 600; }}
.st-key-go_disks button, .st-key-go_ops button {{ color: {MARK}; font-weight: 600; padding: 0; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return f'<span class="ops-badge" style="color:{color}">{html.escape(text)}</span>'


def kpi_card(title: str, value: str, sub: str, color: str | None = None) -> None:
    border = color or "rgba(128,128,128,0.3)"
    value_color = f"color:{color};" if color else ""
    st.markdown(
        f'<div class="ops-card" style="border-left-color:{border}">'
        f'<div class="t">{html.escape(title)}</div>'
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


def fmt_pct(v) -> str:
    return "—" if v is None else f"{v * 100:.1f}%"


def fmt_num(v, digits: int = 2) -> str:
    return "—" if v is None else f"{v:,.{digits}f}"
