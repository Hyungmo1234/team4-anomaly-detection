"""OPS-01 실무 관제 화면: 필터 → KPI → 현황 차트 → 우선 점검 테이블 → 상세 드릴다운."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import charts as C
from dashboard import data as D
from dashboard import minutes as M
from dashboard import style as S
from dashboard.views_common import VIEW_DISKS, AppContext, go_to, shared_date, shared_selectbox

NO_BAR = {"displayModeBar": False}


def render(ctx: AppContext) -> None:
    # 2 필터 바
    f1, f2, f3, f4 = st.columns(4)
    maker = shared_selectbox(f1, "제조사", [D.ALL, *ctx.ready], "shared_maker", "ops_maker")
    tier_filter = f2.selectbox("경보 티어", list(D.TIER_FILTERS))
    streak_choice = f3.selectbox("연속 경보", ["1일 이상", "2일 이상", "3일 이상"])
    ref = pd.Timestamp(shared_date(f4, "기준일", ctx, "shared_ref", "ops_ref"))
    min_streak = int(streak_choice[0])
    makers_in_view = ctx.ready if maker == D.ALL else [maker]

    _kpis(ctx, ref, maker, min_streak, makers_in_view)
    alerts_view = D.alerts_on(ctx.tiered, ref, maker, tier_filter, min_streak)
    minutes = M.fleet_minutes(ctx) if M.is_live(ctx) else None
    _charts(ctx, ref, maker, tier_filter, min_streak, alerts_view, minutes)
    _priority_table(ctx, ref, alerts_view)
    from dashboard import disks as K
    from dashboard import view_disks   # view_disks가 이 파일을 import하므로 여기서 부른다
    view_disks.show_detail_dialog(ctx, ref, K.disk_states(ctx.tiered, ref), None, minutes)


def _kpis(ctx: AppContext, ref, maker: str, min_streak: int, makers_in_view: list[str]) -> None:
    """3 KPI 카드. '모니터링 디스크' 카드 아래 버튼으로 전체 디스크 현황(OPS-02)에 간다."""
    all_alerts = D.alerts_on(ctx.tiered, ref, maker, D.ALL, min_streak)
    n_high = int((all_alerts["tier"] == D.TIER_HIGH).sum())
    n_watch = int((all_alerts["tier"] == D.TIER_WATCH).sum())
    weights = D.fleet_by_maker(ctx.fleet, ref, makers_in_view)
    metrics = D.kpi_metrics(ctx.config, weights)
    t1m, t2m = metrics["tier1"], metrics["tier2"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        S.kpi_card("모니터링 디스크", f"{S.fmt_int(sum(weights.values()))}대", " · ".join(makers_in_view))
        if st.button("전체 디스크 보기 ›", key="go_disks", type="tertiary"):
            go_to(VIEW_DISKS)
    with k2:
        S.kpi_card("2티어 고위험", f"{n_high:,}대", "즉시 교체·데이터 이관 권장", S.HIGH, alert=n_high > 0)
    with k3:
        S.kpi_card("1티어 주의", f"{n_watch:,}대", "백업·집중 모니터링 권장", S.WATCH, alert=n_watch > 0)
    with k4:
        lead = t1m.get("lead_time_days")
        S.kpi_card(
            "오경보율 · 사전 감지",
            f"{S.fmt_num(t2m.get('fa_per_1k'))} /1k",
            f"주의 기준 {S.fmt_num(t1m.get('fa_per_1k'))} /1k · 리드타임 {S.fmt_num(lead, 1)}일 · {ctx.test_period} 검증",
        )
    _metrics_expander(ctx, makers_in_view)


def _metrics_expander(ctx: AppContext, makers_in_view: list[str]) -> None:
    with st.expander(f"모델 검증 성능 상세 ({ctx.test_period} 테스트, 제조사별)"):
        rows = []
        for m in makers_in_view:
            cfg = D.ready_makers(ctx.config)[m]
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
        if ctx.pending:
            st.caption(" · ".join(f"{m}: {c.get('note', '평가 진행 중')}" for m, c in ctx.pending.items()))
        st.caption("오경보율·리드타임 카드는 디스크 수로 가중 평균한 값입니다. 값이 없는 제조사는 그 지표에서 제외합니다.")


def _charts(ctx: AppContext, ref, maker: str, tier_filter: str, min_streak: int, alerts_view: pd.DataFrame,
            minutes: pd.DataFrame | None = None) -> None:
    """4 현황 차트. 실시간 모드(minutes 있음)면 경보 추이를 1분 단위로."""
    c_left, c_right = st.columns(2)
    with c_left:
        if minutes is not None:
            S.section("1분 단위 경보 추이 (최근 1시간)")
            counts = M.alert_counts(minutes, maker, tier_filter)
            st.plotly_chart(C.daily_trend(counts, minute=True), width="stretch", config=NO_BAR)
        else:
            S.section("일별 경보 추이 (최근 30일)")
            counts = D.daily_alert_counts(ctx.tiered, ref, 30, maker, tier_filter, min_streak)
            st.plotly_chart(C.daily_trend(counts), width="stretch", config=NO_BAR)
    with c_right:
        by, title = ("manufacturer", "제조사별 경보 분포") if maker == D.ALL else ("model", "모델별 경보 분포 (상위 10)")
        S.section(f"{title} · {ref:%Y-%m-%d}")
        if alerts_view.empty:
            st.info("기준일에 이 조건의 경보가 없습니다.")
        else:
            st.plotly_chart(C.distribution(alerts_view, by), width="stretch", config=NO_BAR)


def _priority_table(ctx: AppContext, ref, alerts_view: pd.DataFrame) -> str | None:
    """5 우선 점검 테이블. 고른 행(없으면 1순위)의 drive_key를 돌려준다."""
    table = D.priority_table(D.add_reasons(alerts_view, ctx.tiered, ref, D.reason_rules(ctx.config)))
    t_l, t_m, t_r = st.columns([3, 2, 1], vertical_alignment="bottom")
    with t_l:
        S.section(f"우선 점검 대상 · {len(table):,}대")
    with t_m:
        query = st.text_input("검색", placeholder="시리얼·모델 검색", label_visibility="collapsed")
    shown = D.search_table(table, query)
    with t_r:
        st.download_button("CSV 다운로드", shown.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"priority_{ref:%Y%m%d}.csv", mime="text/csv", width="stretch")
    if shown.empty:
        st.info("조건에 맞는 디스크가 없습니다.")
        return None
    tier_css = {D.TIER_LABEL[t]: f"background-color:{S.tint(S.TIER_COLOR[t], 0.18)};color:{S.TIER_COLOR[t]};font-weight:700"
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
    rows = [r for r in event.selection.rows if r < len(shown)]
    sig = tuple(shown.index[r] for r in rows)
    if rows and sig != st.session_state.get("priority_sig"):   # 새로 누른 행만 상세 창을 연다
        from dashboard import view_disks
        view_disks.open_detail(shown.index[rows[0]])
    st.session_state["priority_sig"] = sig
    st.caption("행을 누르면 그 디스크의 위험 정보·기기 정보가 상세 창으로 열립니다.")
    return shown.index[rows[0]] if rows else None


def _drilldown(ctx: AppContext, ref, selected_key: str, minutes: pd.DataFrame | None = None) -> None:
    """6 상세 드릴다운. 실시간 모드면 추이를 1분 단위로."""
    hist = D.drive_history(ctx.tiered, selected_key, ref, 30)
    row = hist.iloc[-1]
    S.section(f"상세 · {row['manufacturer']} · {row['serial_number']} · {row['model']} · "
              f"현재 {D.TIER_LABEL[int(row['tier'])]}")
    failure_caption(ctx, selected_key, ref)
    history_charts(hist, row, minutes, selected_key)


def history_charts(hist: pd.DataFrame, row: pd.Series, minutes: pd.DataFrame | None, key: str,
                   smart_in_expander: bool = False, right=None) -> None:
    """위험 점수 추이(왼쪽) + SMART 추이(오른쪽). minutes가 있으면 1분 단위(최근 1시간)."""
    minute = minutes is not None
    if minute:
        hist = M.drive_minutes(minutes, key)
    d_l, d_r = st.columns(2)
    with d_l:
        if hist.empty:
            st.info("최근 1시간 동안 받은 보고가 없습니다.")
        else:
            st.plotly_chart(C.score_history(hist, row["tier1_thr"], row["tier2_thr"], minute=minute),
                            width="stretch", config=NO_BAR)
        if minute:
            st.caption("1분 단위 (그 분의 마지막 보고) · 최근 1시간")
    with d_r:
        if right is not None:
            right()
        if hist.empty:
            return
        if smart_in_expander:
            with st.expander("SMART 5 · 187 · 197 · 198 추이"):
                st.plotly_chart(C.smart_history(hist, minute=minute), width="stretch", config=NO_BAR)
        else:
            st.plotly_chart(C.smart_history(hist, minute=minute), width="stretch", config=NO_BAR)


def failure_caption(ctx: AppContext, drive_key: str, ref) -> None:
    """테스트 정답(failure)이 있으면 실제 고장일을 알려 준다."""
    if "failure" not in ctx.tiered.columns:
        return
    t = ctx.tiered
    failed = t.loc[(t["drive_key"] == drive_key) & (t["failure"] == 1), "date"]
    if not failed.empty:
        st.caption(f"테스트 정답: {failed.iloc[0]:%Y-%m-%d} 실제 고장 (기준일로부터 {(failed.iloc[0] - ref).days:+d}일)")
