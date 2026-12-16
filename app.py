"""SMART 데이터 기반 HDD 이상 탐지 및 고장 예측.

Streamlit Community Cloud 진입점. `streamlit run app.py`
"""

import streamlit as st

from src.pages import anomaly, fleet, overview, preprocess, summary, supervised, wall
from src.ui_shell import inject_css, render_sidebar

st.set_page_config(
    page_title="HDD SMART 고장 예측",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
render_sidebar()
nav = st.navigation(
    [
        st.Page(overview.render, title="SMART 데이터 개요", icon=":material/dataset:", url_path="overview", default=True),
        st.Page(fleet.render, title="설비 모니터링", icon=":material/monitoring:", url_path="fleet"),
        st.Page(wall.render, title="관제 보기", icon=":material/grid_view:", url_path="wall"),
        st.Page(preprocess.render, title="피처 전처리", icon=":material/tune:", url_path="preprocess"),
        st.Page(anomaly.render, title="비지도 이상탐지", icon=":material/query_stats:", url_path="anomaly"),
        st.Page(supervised.render, title="7일 고장 예측", icon=":material/model_training:", url_path="supervised"),
        st.Page(summary.render, title="모델 비교", icon=":material/summarize:", url_path="summary"),
    ]
)
nav.run()
