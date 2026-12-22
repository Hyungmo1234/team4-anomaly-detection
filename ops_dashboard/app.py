"""HDD 이상 탐지 실무 관제 대시보드.

실행: streamlit run ops_dashboard/app.py               (파일 모드: data/*.parquet)
      streamlit run ops_dashboard/app.py -- --live     (실시간 모드: 수집 서버 DB, FLEET_DB로 경로 지정)
화면 2개: OPS-01 관제 화면(기본), OPS-02 전체 디스크 현황(?view=disks, '모니터링 디스크' 카드 아래 버튼).
배포(Streamlit Community Cloud): 저장소 루트 app.py가 이 파일을 실행한다.
로컬 PC에 smartctl과 수집 엔진이 있으면 떠 있는 동안 SMART를 자동 수집한다 (dashboard/autocollect.py, 클라우드에서는 꺼짐).
원격 수집 서버: COLLECTOR_URL(환경 변수 또는 Streamlit secrets, Cloud에서는 없으면 Render 기본 주소)이 있으면 그 서버의 /scores 를 읽어 실시간으로 보여 주고,
서버가 응답하지 않거나 아직 보고가 없으면 파일(시연) 데이터로 보여 준다 (dashboard/live.py).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import autocollect as AC
from dashboard import data as D
from dashboard import live as L
from dashboard import style as S
from dashboard import view_disks, view_ops
from dashboard.views_common import VIEW_DISKS, AppContext, current_view, header

REFRESH_SECONDS = 10
REMOTE_REFRESH_SECONDS = 30   # 원격 수집 서버(COLLECTOR_URL) 모드

st.set_page_config(page_title="HDD 이상 탐지 관제", layout="wide", initial_sidebar_state="collapsed")
S.inject_css()


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner="데이터를 불러오는 중…")
def load_tiered(data_dir: str, scores_mtime: float, thresholds_key: str) -> pd.DataFrame:
    # 인자는 캐시 키: 폴더·파일이 바뀌거나 임계값이 바뀌면 다시 계산한다
    return D.assign_tiers(D.load_scores(Path(data_dir) / D.SCORES_PATH.name), D.load_config())


@st.cache_data(show_spinner=False)
def load_fleet(data_dir: str, fleet_mtime: float) -> pd.DataFrame:
    return D.load_fleet(Path(data_dir) / D.FLEET_PATH.name)


@st.cache_resource(show_spinner=False)
def auto_collector() -> AC.AutoCollector | None:
    # 프로세스당 하나 (rerun·세션이 여러 개여도 수집 스레드는 하나). 미지원 환경이면 None
    return AC.start_if_supported()


@st.cache_data(show_spinner=False)
def load_live(db_mtime: float, today: str) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    path, now = L.db_path(), pd.Timestamp(today)
    scores, fleet = L.to_frames(L.read_scores(path), now)
    config = L.live_config(scores, now)
    tiered = D.assign_tiers(scores, config) if not scores.empty else scores
    return tiered, fleet, config, L.live_meta(scores, path)


def file_context() -> AppContext:
    config = D.load_config()
    data_dir = D.ensure_data(config) or D.DATA_DIR   # 쓸 수 없는 환경이면 임시 폴더의 샘플
    scores_path, fleet_path = data_dir / D.SCORES_PATH.name, data_dir / D.FLEET_PATH.name
    return AppContext(
        config=config, meta=D.load_meta(data_dir / D.META_PATH.name), ready=list(D.ready_makers(config)),
        pending=D.pending_makers(config),
        tiered=load_tiered(str(data_dir), _mtime(scores_path), json.dumps(D.thresholds(config), sort_keys=True)),
        fleet=load_fleet(str(data_dir), _mtime(fleet_path)),
    )


def remote_context() -> AppContext | None:
    """COLLECTOR_URL 원격 수집 서버. 설정이 없거나 못 쓰면 None → 파일(시연) 데이터."""
    try:
        url = L.collector_url()
        if not url:
            return None
        got = L.remote_frames(url, L.today_kst())
    except Exception:
        return None
    if got is None:
        return None
    scores, fleet, config, meta = got
    tiered = D.assign_tiers(scores, config)
    return AppContext(config=config, meta=meta, ready=list(D.ready_makers(config)),
                      pending=D.pending_makers(config), tiered=tiered, fleet=fleet)


def live_context() -> AppContext:
    tiered, fleet, config, meta = load_live(_mtime(L.db_path()), L.today_kst().date().isoformat())
    return AppContext(config=config, meta=meta, ready=list(D.ready_makers(config)),
                      pending=D.pending_makers(config), tiered=tiered, fleet=fleet)


def collector_status() -> None:
    """자동 수집 상태 한 줄. 미지원 환경(클라우드 등)에서는 아무것도 그리지 않는다."""
    try:
        collector = auto_collector()
        text = AC.status_text(collector.status() if collector else None)
    except Exception:  # 상태 표시 때문에 화면이 멈추지 않게
        return
    if text:
        st.markdown(f'<div class="ops-sub" style="text-align:right">{html.escape(text)}</div>', unsafe_allow_html=True)


def body(live: bool) -> None:
    remote = None if live else remote_context()
    ctx = live_context() if live else (remote or file_context())
    view = current_view()
    header(ctx, "전체 디스크 현황" if view == VIEW_DISKS else "HDD 이상 탐지 관제", back=view == VIEW_DISKS)
    collector_status()
    if ctx.tiered.empty:
        if live:
            st.info(f"아직 받은 보고가 없습니다. 수집 서버(collector)와 에이전트가 켜져 있는지 확인하세요. DB: {L.db_path()}")
        else:
            st.warning("판정할 수 있는 데이터가 없습니다. models.json의 status와 data/scores.parquet의 manufacturer 이름을 확인하세요.")
        return
    if view == VIEW_DISKS:
        view_disks.render(ctx)
    else:
        view_ops.render(ctx)


if L.live_requested():
    st.fragment(run_every=f"{REFRESH_SECONDS}s")(body)(True)
elif L.collector_url():
    st.fragment(run_every=f"{REMOTE_REFRESH_SECONDS}s")(body)(False)
else:
    body(False)
