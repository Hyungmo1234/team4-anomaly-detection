"""HDD 이상 탐지 실무 관제 대시보드.

실행: streamlit run ops_dashboard/app.py
화면 2개: OPS-01 관제 화면(기본), OPS-02 전체 디스크 현황(?view=disks, '모니터링 디스크' 카드 아래 버튼).
바뀌는 값(임계값·모델·검증 수치)은 config/models.json, 데이터는 data/*.parquet에서 읽는다.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard import data as D
from dashboard import style as S
from dashboard import view_disks, view_ops
from dashboard.views_common import VIEW_DISKS, AppContext, current_view, header

st.set_page_config(page_title="HDD 이상 탐지 관제", layout="wide", initial_sidebar_state="collapsed")
S.inject_css()


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner="데이터를 불러오는 중…")
def load_tiered(scores_mtime: float, thresholds_key: str) -> pd.DataFrame:
    # 인자는 캐시 키: 파일이 바뀌거나 임계값이 바뀌면 다시 계산한다
    return D.assign_tiers(D.load_scores(), D.load_config())


@st.cache_data(show_spinner=False)
def load_fleet(fleet_mtime: float) -> pd.DataFrame:
    return D.load_fleet()


config = D.load_config()
D.ensure_data(config)
ctx = AppContext(
    config=config,
    meta=D.load_meta(),
    ready=list(D.ready_makers(config)),
    pending=D.pending_makers(config),
    tiered=load_tiered(_mtime(D.SCORES_PATH), json.dumps(D.thresholds(config), sort_keys=True)),
    fleet=load_fleet(_mtime(D.FLEET_PATH)),
)

view = current_view()
header(ctx, "전체 디스크 현황" if view == VIEW_DISKS else "HDD 이상 탐지 관제", back=view == VIEW_DISKS)

if ctx.tiered.empty:
    st.warning("판정할 수 있는 데이터가 없습니다. models.json의 status와 data/scores.parquet의 manufacturer 이름을 확인하세요.")
    st.stop()

if view == VIEW_DISKS:
    view_disks.render(ctx)
else:
    view_ops.render(ctx)
