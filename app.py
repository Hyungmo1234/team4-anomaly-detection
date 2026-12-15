"""설비 운영 데이터 이상탐지 대시보드.

Streamlit Community Cloud 진입점. `streamlit run app.py`
"""

import streamlit as st

from src.pages import anomaly, overview, preprocess, summary, supervised
from src.ui_shell import inject_css, render_sidebar

st.set_page_config(
    page_title="설비 이상탐지",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()
render_sidebar()
nav = st.navigation(
    [
        st.Page(overview.render, title="데이터 개요", icon=":material/dataset:", url_path="overview", default=True),
        st.Page(preprocess.render, title="전처리", icon=":material/tune:", url_path="preprocess"),
        st.Page(anomaly.render, title="비지도 이상탐지", icon=":material/query_stats:", url_path="anomaly"),
        st.Page(supervised.render, title="지도학습", icon=":material/model_training:", url_path="supervised"),
        st.Page(summary.render, title="결과 요약", icon=":material/summarize:", url_path="summary"),
    ]
)
nav.run()
