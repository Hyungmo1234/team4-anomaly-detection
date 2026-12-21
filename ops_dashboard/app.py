"""HDD 이상 탐지 실무 관제 대시보드 (단일 페이지).

실행: streamlit run ops_dashboard/app.py
바뀌는 값(임계값·모델·검증 수치)은 config/models.json, 데이터는 data/*.parquet에서 읽는다.
"""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard import charts as C
from dashboard import data as D
from dashboard import style as S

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
meta = D.load_meta()
ready = list(D.ready_makers(config))
pending = D.pending_makers(config)
tiered = load_tiered(_mtime(D.SCORES_PATH), json.dumps(D.thresholds(config), sort_keys=True))
fleet = load_fleet(_mtime(D.FLEET_PATH))
test_period = config.get("test_period", "")

# ---------------------------------------------------------------- 1 상태 표시
head_l, head_r = st.columns([3, 2], vertical_alignment="center")
with head_l:
    st.markdown('<div class="ops-title">HDD 이상 탐지 관제</div>', unsafe_allow_html=True)
    if pending:
        notes = " · ".join(f"{m}: 평가 진행 중 (집계 제외)" for m in pending)
        st.markdown(f'<div class="ops-sub">{notes}</div>', unsafe_allow_html=True)
with head_r:
    if meta.get("source") == "sample":
        src = S.badge("샘플 데이터", S.WATCH)
    else:
        src = S.badge(f"실제 예측 결과 · {test_period}", S.NORMAL)
    st.markdown(f'<div style="text-align:right">{src}'
                f'<span class="ops-sub" style="margin-left:0.8rem">모델 기준 {config.get("as_of", "—")}</span></div>',
                unsafe_allow_html=True)

if tiered.empty:
    st.warning("판정할 수 있는 데이터가 없습니다. models.json의 status와 data/scores.parquet의 manufacturer 이름을 확인하세요.")
    st.stop()

# ---------------------------------------------------------------- 2 필터 바
dates = tiered["date"]
first_day, last_day = dates.min().date(), dates.max().date()
f1, f2, f3, f4 = st.columns(4)
maker = f1.selectbox("제조사", [D.ALL, *ready])
tier_filter = f2.selectbox("경보 티어", list(D.TIER_FILTERS))
streak_choice = f3.selectbox("연속 경보", ["1일 이상", "2일 이상", "3일 이상"])
ref_day = f4.date_input("기준일", value=last_day, min_value=first_day, max_value=last_day)
min_streak = int(streak_choice[0])
ref = pd.Timestamp(ref_day)
makers_in_view = ready if maker == D.ALL else [maker]

# ---------------------------------------------------------------- 3 KPI 카드
all_alerts = D.alerts_on(tiered, ref, maker, D.ALL, min_streak)
n_high = int((all_alerts["tier"] == D.TIER_HIGH).sum())
n_watch = int((all_alerts["tier"] == D.TIER_WATCH).sum())
weights = D.fleet_by_maker(fleet, ref, makers_in_view)
metrics = D.kpi_metrics(config, weights)
t1m, t2m = metrics["tier1"], metrics["tier2"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    S.kpi_card("모니터링 디스크", f"{S.fmt_int(sum(weights.values()))}대", " · ".join(makers_in_view))
with k2:
    S.kpi_card("2티어 고위험", f"{n_high:,}대", "즉시 교체·데이터 이관 권장", S.HIGH)
with k3:
    S.kpi_card("1티어 주의", f"{n_watch:,}대", "백업·집중 모니터링 권장", S.WATCH)
with k4:
    lead = t1m.get("lead_time_days")
    S.kpi_card(
        "오경보율 · 사전 감지",
        f"{S.fmt_num(t2m.get('fa_per_1k'))} /1k",
        f"주의 기준 {S.fmt_num(t1m.get('fa_per_1k'))} /1k · 리드타임 {S.fmt_num(lead, 1)}일 · {test_period} 검증",
    )

with st.expander(f"모델 검증 성능 상세 ({test_period} 테스트, 제조사별)"):
    rows = []
    for m in makers_in_view:
        cfg = D.ready_makers(config)[m]
        for tier, tier_name in (("tier2", "2티어 고위험"), ("tier1", "1티어 주의")):
            mt = cfg.get("metrics", {}).get(tier, {})
            rows.append({
                "제조사": m, "선정 모델": cfg.get("model_name", "—"), "티어": tier_name,
                "임계값": f"{cfg[tier]:.4f}",
                "Drive Recall": S.fmt_pct(mt.get("drive_recall")),
                "Drive Precision": S.fmt_pct(mt.get("drive_precision")),
                "Row Precision": S.fmt_pct(mt.get("row_precision")),
                "FA/1k": S.fmt_num(mt.get("fa_per_1k")),
                "Lead Time(일)": S.fmt_num(mt.get("lead_time_days"), 1),
                "PR-AUC": S.fmt_num(cfg.get("metrics", {}).get("pr_auc"), 4),
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if pending:
        st.caption(" · ".join(f"{m}: {c.get('note', '평가 진행 중')}" for m, c in pending.items()))
    st.caption("오경보율·리드타임 카드는 디스크 수로 가중 평균한 값입니다. 값이 없는 제조사는 그 지표에서 제외합니다.")

# ---------------------------------------------------------------- 4 현황 차트
alerts_view = D.alerts_on(tiered, ref, maker, tier_filter, min_streak)
c_left, c_right = st.columns(2)
with c_left:
    S.section("일별 경보 추이 (최근 30일)")
    counts = D.daily_alert_counts(tiered, ref, 30, maker, tier_filter, min_streak)
    st.plotly_chart(C.daily_trend(counts), width="stretch", config={"displayModeBar": False})
with c_right:
    by, title = ("manufacturer", "제조사별 경보 분포") if maker == D.ALL else ("model", "모델별 경보 분포 (상위 10)")
    S.section(f"{title} · {ref:%Y-%m-%d}")
    if alerts_view.empty:
        st.info("기준일에 이 조건의 경보가 없습니다.")
    else:
        st.plotly_chart(C.distribution(alerts_view, by), width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------- 5 우선 점검 테이블
table = D.priority_table(D.add_reasons(alerts_view, tiered, ref, D.reason_rules(config)))
t_l, t_m, t_r = st.columns([3, 2, 1], vertical_alignment="bottom")
with t_l:
    S.section(f"우선 점검 대상 · {len(table):,}대")
with t_m:
    query = st.text_input("검색", placeholder="시리얼·모델 검색", label_visibility="collapsed")
shown = D.search_table(table, query)
with t_r:
    st.download_button("CSV 다운로드", shown.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"priority_{ref:%Y%m%d}.csv", mime="text/csv", width="stretch")

selected_key = None
if shown.empty:
    st.info("조건에 맞는 디스크가 없습니다.")
else:
    tier_css = {D.TIER_LABEL[t]: f"background-color:{S.TIER_COLOR[t]};color:white;font-weight:600"
                for t in (D.TIER_HIGH, D.TIER_WATCH)}
    styled = shown.style.map(lambda v: tier_css.get(v, ""), subset=["등급"])
    event = st.dataframe(
        styled, hide_index=True, width="stretch", height=min(38 + 35 * len(shown), 420),
        on_select="rerun", selection_mode="single-row", key="priority",
        column_config={
            "위험 점수": st.column_config.ProgressColumn("위험 점수", min_value=0.0, max_value=1.0, format="%.4f"),
            "연속 경보(일)": st.column_config.NumberColumn("연속 경보(일)", format="%d"),
        },
    )
    rows = event.selection.rows
    pos = rows[0] if rows and rows[0] < len(shown) else 0
    selected_key = shown.index[pos]

# ---------------------------------------------------------------- 6 상세 드릴다운
if selected_key is not None:
    hist = D.drive_history(tiered, selected_key, ref, 30)
    row = hist.iloc[-1]
    S.section(f"상세 · {row['manufacturer']} · {row['serial_number']} · {row['model']} · "
              f"현재 {D.TIER_LABEL[int(row['tier'])]}")
    if "failure" in tiered.columns:
        failed = tiered.loc[(tiered["drive_key"] == selected_key) & (tiered["failure"] == 1), "date"]
        if not failed.empty:
            st.caption(f"테스트 정답: {failed.iloc[0]:%Y-%m-%d} 실제 고장 "
                       f"(기준일로부터 {(failed.iloc[0] - ref).days:+d}일)")
    d_l, d_r = st.columns(2)
    with d_l:
        st.plotly_chart(C.score_history(hist, row["tier1_thr"], row["tier2_thr"]), width="stretch",
                        config={"displayModeBar": False})
    with d_r:
        st.plotly_chart(C.smart_history(hist), width="stretch", config={"displayModeBar": False})
