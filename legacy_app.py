"""예전 여러 페이지 연구용 앱 (SMART 개요·전처리·이상탐지·고장 예측·모델 비교).

배포 진입점은 루트 app.py(실무 관제 대시보드 ops_dashboard)로 바뀌었다. 예전 앱은 `streamlit run legacy_app.py`.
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
