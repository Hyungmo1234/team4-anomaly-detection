"""두 화면(OPS-01 관제, OPS-02 전체 디스크 현황)이 같이 쓰는 것: 데이터 묶음, 머리글, 필터 공유, 화면 전환."""

from __future__ import annotations

import datetime as dt
import html
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from dashboard import style as S

VIEW_PARAM = "view"
VIEW_OPS, VIEW_DISKS = "ops", "disks"


@dataclass(frozen=True)
class AppContext:
    config: dict
    meta: dict
    ready: list[str]
    pending: dict[str, dict]
    tiered: pd.DataFrame
    fleet: pd.DataFrame

    @property
    def test_period(self) -> str:
        return self.config.get("test_period", "")

    @property
    def first_day(self) -> dt.date:
        return self.tiered["date"].min().date()

    @property
    def last_day(self) -> dt.date:
        return self.tiered["date"].max().date()


# ---------------------------------------------------------------- 화면 전환 (주소 ?view=disks)

def current_view() -> str:
    return VIEW_DISKS if st.query_params.get(VIEW_PARAM) == VIEW_DISKS else VIEW_OPS


def go_to(view: str) -> None:
    if view == VIEW_OPS:
        if VIEW_PARAM in st.query_params:
            del st.query_params[VIEW_PARAM]
    else:
        st.query_params[VIEW_PARAM] = view
    st.rerun()


# ---------------------------------------------------------------- 머리글

def header(ctx: AppContext, title: str, back: bool = False) -> None:
    head_l, head_r = st.columns([3, 2], vertical_alignment="center")
    with head_l:
        if back and st.button("‹ 관제 화면으로", key="go_ops", type="tertiary"):
            go_to(VIEW_OPS)
        st.markdown(f'<div class="ops-title">{html.escape(title)}</div>', unsafe_allow_html=True)
        live = ctx.meta.get("source") == "live"
        if ctx.pending:
            if live:
                notes = html.escape(f"{'·'.join(ctx.pending)}: 학습 모델 파일 없음 → 이 제조사 HDD와 SSD는 규칙 기반 점수")
            else:
                notes = html.escape(" · ".join(f"{m}: 평가 진행 중 (집계 제외)" for m in ctx.pending))
            st.markdown(f'<div class="ops-sub">{notes}</div>', unsafe_allow_html=True)
    with head_r:
        if live:
            parts = [f"실제 PC 디스크 {ctx.meta['n_real']}대"]
            if ctx.meta.get("n_sim"):
                parts.append(f"가상 장비 {ctx.meta['n_sim']}대")
            if ctx.meta.get("n_replay"):
                parts.append(f"재생 HDD {ctx.meta['n_replay']}대")
            src = S.badge("실시간 수집 · " + " · ".join(parts), S.NORMAL, pulse=True)
            st.markdown(f'<div style="text-align:right">{src}<span class="ops-sub" style="margin-left:0.8rem">'
                        f'마지막 수신 {html.escape(str(ctx.meta.get("last_received") or "—"))}</span></div>',
                        unsafe_allow_html=True)
            return
        if ctx.meta.get("source") == "sample":
            label = "샘플 데이터 · 시연 30대" if ctx.meta.get("set") == "demo" else "샘플 데이터"
            src = S.badge(label, S.WATCH)
        else:
            src = S.badge(f"실제 예측 결과 · {ctx.test_period}", S.NORMAL)
        st.markdown(f'<div style="text-align:right">{src}'
                    f'<span class="ops-sub" style="margin-left:0.8rem">모델 기준 {ctx.config.get("as_of", "—")}</span></div>',
                    unsafe_allow_html=True)


# ---------------------------------------------------------------- 두 화면이 같이 쓰는 필터 (제조사, 기준일)
# 화면을 바꾸면 안 보이는 쪽 위젯 상태는 Streamlit이 지우므로, 값은 별도 키(shared_*)에 남겨 둔다.

def shared_selectbox(col, label: str, options: list[str], shared_key: str, widget_key: str) -> str:
    if st.session_state.get(widget_key) not in options:  # 처음이거나, 제조사 목록이 바뀌어 값이 사라졌을 때
        saved = st.session_state.get(shared_key)
        st.session_state[widget_key] = saved if saved in options else options[0]
    value = col.selectbox(label, options, key=widget_key)
    st.session_state[shared_key] = value
    return value


def shared_date(col, label: str, ctx: AppContext, shared_key: str, widget_key: str) -> dt.date:
    def in_range(v) -> bool:
        return isinstance(v, dt.date) and ctx.first_day <= v <= ctx.last_day

    if not in_range(st.session_state.get(widget_key)):  # 처음이거나, 데이터 기간이 바뀌어 범위를 벗어났을 때
        saved = st.session_state.get(shared_key)
        st.session_state[widget_key] = saved if in_range(saved) else ctx.last_day
    value = col.date_input(label, min_value=ctx.first_day, max_value=ctx.last_day, key=widget_key)
    st.session_state[shared_key] = value
    return value
