"""OPS-02 전체 디스크 현황: 필터 → 상태 요약 → 디스크 맵 → 선택 디스크 상세.

모니터링 대수가 INDIVIDUAL_LIMIT 이하면(시연 30대) 모든 디스크를 개별 타일로 보여 준다.
넘으면 경보·미수신 디스크만 개별 타일, 정상 디스크는 모델별 묶음 타일로 보여 준다.
"""

from __future__ import annotations

import html


import pandas as pd
import streamlit as st

from dashboard import limits as LM
from dashboard import charts as C
from dashboard import data as D
from dashboard import disk_cards as DC
from dashboard import disks as K
from dashboard import live as L
from dashboard import minutes as M
from dashboard import style as S
from dashboard.disk_map import GROUP_PREFIX, group_key, short_model
from dashboard.view_ops import NO_BAR, failure_caption, history_charts
from dashboard.views_common import AppContext, shared_date, shared_selectbox

MAP_KEY = "disk_map"
READING_WINDOWS = {"15분": pd.Timedelta(minutes=15), "1시간": pd.Timedelta(hours=1), "6시간": pd.Timedelta(hours=6),
                   "24시간": pd.Timedelta(hours=24), "전체": None}
READING_TABLE_ROWS = 200
STATE_PILL_COLORS = {K.STATE_HIGH: S.HIGH, K.STATE_WATCH: S.WATCH, K.STATE_MISSING: S.MUTED, K.STATE_NORMAL: S.NORMAL}


def render(ctx: AppContext) -> None:
    f1, f2, f3, f4 = st.columns(4)
    maker = shared_selectbox(f1, "제조사", [D.ALL, *ctx.ready], "shared_maker", "disks_maker")
    sort = f2.selectbox("정렬", K.SORTS, key="disks_sort")
    ref = pd.Timestamp(shared_date(f3, "기준일", ctx, "shared_ref", "disks_ref"))
    query = f4.text_input("검색", placeholder="시리얼·모델", key="disks_query")
    makers = ctx.ready if maker == D.ALL else [maker]

    states = K.disk_states(ctx.tiered, ref, maker)
    fleet_n = D.fleet_total(ctx.fleet, ref, makers)
    grouped = K.needs_grouping(states, fleet_n)
    groups = K.normal_groups(ctx.fleet, states, ref, makers) if grouped else None
    counts = K.state_counts(states)
    if grouped:
        counts[K.STATE_NORMAL] = int(groups["n_normal"].sum())

    state = _summary(counts)
    view = K.sort_states(K.filter_states(states, state, query), sort)
    shown_groups = _filter_groups(groups, state, query)
    layout = K.map_layout(view, fleet_n, shown_groups, grouped=grouped)
    minutes = M.fleet_minutes(ctx) if M.is_live(ctx) else None
    recent = M.recent_readings(ctx) if minutes is not None else None
    if recent is not None:     # 15초 기록 그대로: 보고가 들어오면 다음 새로고침(5초)에 선 끝에 점이 붙는다
        sparks = M.live_sparklines(ctx, recent, layout.tiles["drive_key"])
    elif minutes is not None:  # 예전 수집 서버: 1분 단위
        sparks = M.sparklines(minutes, layout.tiles["drive_key"])
    else:
        sparks = K.sparklines(ctx.tiered, layout.tiles["drive_key"], ref)
    valid = list(layout.tiles["drive_key"]) + [group_key(g.manufacturer, g.model)
                                                for g in (layout.groups.itertuples(index=False))]
    if not valid:
        st.info("조건에 맞는 디스크가 없습니다.")
        return

    chosen = st.session_state.get("disk_selected")
    selected = chosen if chosen in valid else valid[0]
    data = DC.payload(layout.tiles, sparks, layout.groups, DC.received_times(ctx.tiered), selected,
                      minute=minutes is not None)
    clicked = DC.render(data, key=MAP_KEY)
    if clicked and clicked in valid:
        st.session_state["disk_selected"] = clicked
        selected = clicked
        open_detail(clicked)
    _map_caption(fleet_n, grouped, layout, minute=minutes is not None, live_spark=recent is not None)

    show_detail_dialog(ctx, ref, states, layout.groups, minutes)


# ---------------------------------------------------------------- 상세 레이어 팝업 (st.dialog)
# 디스크(또는 관제 화면 표의 행)를 누르면 열린다. 열려 있는 동안 5초 새로고침마다 다시 그려 값이 바뀐다.
# 닫기(X·바깥 클릭·Esc)를 누르면 on_dismiss가 상태를 지워 다음 새로고침에 다시 열리지 않는다.

DIALOG_KEY = "disk_dialog"


def open_detail(key: str) -> None:
    st.session_state[DIALOG_KEY] = key


def _close_detail() -> None:
    st.session_state.pop(DIALOG_KEY, None)


def show_detail_dialog(ctx: AppContext, ref, states: pd.DataFrame, groups: pd.DataFrame | None,
                       minutes: pd.DataFrame | None) -> None:
    key = st.session_state.get(DIALOG_KEY)
    if not key:
        return
    if key.startswith(GROUP_PREFIX):
        if groups is None:
            _close_detail()
            return
        maker, model = key[len(GROUP_PREFIX):].split("|", 1)
        title, body = f"{maker} · {short_model(maker, model)} 묶음", lambda: _group_detail(key, states, groups)
    else:
        rows = states.set_index("drive_key")
        if key not in rows.index:
            _close_detail()
            return
        row = rows.loc[key]
        title = f"{row['serial_number']} · {row['manufacturer']} · {short_model(row['manufacturer'], row['model'])}"
        body = lambda: _disk_detail(ctx, ref, row, minutes, heading=False)   # noqa: E731
    st.dialog(title, width="large", on_dismiss=_close_detail)(body)()


def _summary(counts: dict[str, int]) -> str:
    """9 상태 요약. 누르면 그 상태만 남기는 칩(st.pills)."""
    total = sum(counts.values())
    options = [K.ALL_STATES, *K.STATE_ORDER]
    S.pills_css("disk_state", [None] + [STATE_PILL_COLORS[s] for s in K.STATE_ORDER])
    picked = st.pills(
        "상태", options, default=K.ALL_STATES, key="disk_state", label_visibility="collapsed",
        format_func=lambda s: f"전체 {total:,}대" if s == K.ALL_STATES else f"{s} {counts[s]:,}",
    )
    return picked or K.ALL_STATES  # 칩을 다시 눌러 선택을 풀면 전체


def _filter_groups(groups: pd.DataFrame | None, state: str, query: str) -> pd.DataFrame | None:
    if groups is None:
        return None
    if state not in (K.ALL_STATES, K.STATE_NORMAL):
        return groups.iloc[0:0]
    q = query.strip().lower()
    return groups[groups["model"].str.lower().str.contains(q, regex=False)] if q else groups


def _map_caption(fleet_n: int, grouped: bool, layout: K.MapLayout, minute: bool = False,
                 live_spark: bool = False) -> None:
    notes = ["디스크를 누르면 위험 정보·기기 정보가 상세 창으로 열립니다. 마우스를 올리면 모델·점수·최근 보고 시각이 보입니다."]
    if live_spark:
        notes.append(f"칸 안의 선은 최근 {M.RECENT_MINUTES}분 위험도(15초마다 한 점, 점선 = 주의·위험 기준)입니다.")
    elif minute:
        notes.append(f"칸 안의 선은 최근 {M.SPARK_MINUTES}분 위험도(1분 단위)입니다.")
    if minute:
        notes.append("초록 LED가 깜빡이면 1분 안에 보고가 들어온 디스크입니다.")
    if grouped:
        notes.append(f"모니터링 {fleet_n:,}대 중 정상 디스크는 모델별로 묶었습니다.")
    if layout.hidden:
        notes.append(f"개별 타일은 {K.INDIVIDUAL_LIMIT}대까지만 그립니다 (나머지 {layout.hidden:,}대는 관제 화면 표에서).")
    st.caption(" ".join(notes))


def _disk_detail(ctx: AppContext, ref, row: pd.Series, minutes: pd.DataFrame | None = None,
                 heading: bool = True) -> None:
    """11 선택 디스크 상세: 위험 점수 30일 추이 + 가동 상태·원인·권장 조치."""
    key = row.name
    color = STATE_PILL_COLORS[row["state"]]
    if heading:
        S.section(f"{row['serial_number']} · {row['manufacturer']} · {row['model']}")
    st.markdown(S.badge(row["state"], color) + f'<span class="ops-sub" style="margin-left:0.6rem">'
                f'{html.escape(str(row["model"]))}</span>', unsafe_allow_html=True)
    failure_caption(ctx, key, ref)
    hist = D.drive_history(ctx.tiered, key, ref, 30)
    history_charts(hist, row, minutes, key, smart_in_expander=True,
                   right=lambda: S.info_grid(_detail_items(ctx, ref, row)))
    _limits_section(hist.iloc[-1] if not hist.empty else row, row)
    if ctx.meta.get("source") == "live":
        _readings_section(ctx, key, row["tier1_thr"], row["tier2_thr"])


def _limits_section(latest: pd.Series, row: pd.Series) -> None:
    """컬럼별 임계값 점검: 어떤 SMART 항목이 기준을 벗어났는지 (점수와 별개 기준)."""
    table = LM.detail_table(LM.row_checks_json(latest))
    n_out = int(table["판정"].isin(["상한 초과", "하한 미달"]).sum()) if not table.empty else 0
    color = S.HIGH if n_out >= 2 else S.WATCH if n_out == 1 else S.NORMAL
    S.section(f"컬럼별 임계값 점검 · {LM.label(n_out)}")
    st.markdown(S.badge(LM.label(n_out), color), unsafe_allow_html=True)
    nvme = str(latest.get("kind", "")).lower() == "nvme"
    st.caption(f"기준: {LM.source_text(str(row['manufacturer']), nvme)} · 미수집 항목은 이탈로 세지 않습니다.")
    if table.empty:
        st.info("검사할 SMART 값이 없습니다.")
        return
    css = {"상한 초과": f"background-color:{S.tint(S.HIGH, 0.18)};color:{S.HIGH};font-weight:700",
           "하한 미달": f"background-color:{S.tint(S.WATCH, 0.18)};color:{S.WATCH};font-weight:700",
           "범위 내": f"color:{S.NORMAL}", "미수집": f"color:{S.MUTED}"}
    styled = table.style.map(lambda v: css.get(v, ""), subset=["판정"]).format(
        {"현재 값": _fmt_num, "하한": _fmt_num, "상한": _fmt_num})
    st.dataframe(styled, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 420))


def _fmt_num(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "0"   # 값이 없으면(미수집·경계 없음) 0으로 보여 준다
    v = float(v)
    return f"{v:,.0f}" if v.is_integer() or abs(v) >= 1000 else f"{v:,.1f}"


def _readings_section(ctx: AppContext, key: str, tier1: float, tier2: float) -> None:
    """실시간 모드: 보고마다(15초) 남긴 점수 기록. 위 일별 추이는 하루 마지막 값, 여기는 받은 그대로."""
    ids = ctx.tiered.loc[ctx.tiered["drive_key"] == key, "device_id"].dropna()
    if ids.empty:
        return
    S.section("15초 기록 (보고마다 계산한 위험 점수)")
    window = st.segmented_control("기간", list(READING_WINDOWS), default="1시간", key="readings_window",
                                  label_visibility="collapsed") or "1시간"
    span = READING_WINDOWS[window]
    since = None if span is None else pd.Timestamp.now(tz=L.KST).tz_localize(None) - span
    device_id = str(ids.iloc[-1])
    if ctx.meta.get("remote"):   # 원격 수집 서버(COLLECTOR_URL): 15초 × 기간만큼 받아 온다
        limit = L.REMOTE_READINGS_MAX if span is None else int(span / pd.Timedelta(seconds=15)) + 60
        df = L.fetch_remote_readings(ctx.meta["db"], device_id, since, min(limit, L.REMOTE_READINGS_MAX))
    else:
        df = L.read_readings(L.db_path(), device_id, since)
    if df.empty:
        st.caption("이 기간에 받은 보고가 없습니다.")
        return
    st.plotly_chart(C.readings_chart(df, tier1, tier2), width="stretch", config=NO_BAR)
    counts = df["level"].value_counts()
    st.caption(f"{len(df):,}건 · {df['time'].min():%m-%d %H:%M:%S} ~ {df['time'].max():%m-%d %H:%M:%S} · "
               + " · ".join(f"{lv} {int(counts.get(lv, 0)):,}건" for lv in ("정상", "주의", "위험"))
               + " · 날이 바뀌면 그날 마지막 보고가 일별 기록으로 올라갑니다.")
    table = (df.iloc[::-1].head(READING_TABLE_ROWS)
             [["time", "risk_score", "level", "temperature", "reason", "smart_5_raw", "smart_197_raw"]]
             .rename(columns={"time": "받은 시각", "risk_score": "위험 점수", "level": "등급", "temperature": "온도",
                              "reason": "원인", "smart_5_raw": "SMART 5", "smart_197_raw": "SMART 197"}))
    numeric = ["위험 점수", "온도", "SMART 5", "SMART 197"]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce").fillna(0)   # 값 없음 → 0
    with st.expander(f"기록 표 (최근 {min(len(df), READING_TABLE_ROWS):,}건)"):
        st.dataframe(table, hide_index=True, width="stretch", height=320,
                     column_config={"받은 시각": st.column_config.DatetimeColumn(format="MM-DD HH:mm:ss"),
                                    "위험 점수": st.column_config.NumberColumn(format="%.4f")})
    st.download_button("이 기간 기록 CSV", df.drop(columns=["time"]).to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"readings_{key.replace('|', '_')}.csv", mime="text/csv", key="readings_csv")


def _detail_items(ctx: AppContext, ref, row: pd.Series) -> list[tuple[str, str, str | None]]:
    state, key = row["state"], row.name
    alerts = D.alerts_on(ctx.tiered, ref)
    if state in (K.STATE_HIGH, K.STATE_WATCH):
        mine = alerts[alerts["drive_key"] == key]
        reason = D.add_reasons(mine, ctx.tiered, ref, D.reason_rules(ctx.config))["reason"].iloc[0]
        order = alerts.sort_values(["tier", "streak", "risk_score"], ascending=False, kind="stable")["drive_key"]
        rank = f"{order.tolist().index(key) + 1}위 / {len(order):,}대"
        action = D.ACTION[D.TIER_HIGH if state == K.STATE_HIGH else D.TIER_WATCH]
    elif state == K.STATE_MISSING:
        reason, rank, action = f"{row['days_missing']}일째 데이터 없음", "—", "전원·연결 상태 확인"
    else:
        reason, rank, action = "—", "—", "—"
    hours = row["power_on_hours"]
    alive = "데이터 수신 중" if state != K.STATE_MISSING else f"미수신 (마지막 {row['last_date']:%Y-%m-%d})"
    items = [
        ("가동 상태", alive, S.MUTED if state == K.STATE_MISSING else None),
        ("가동 시간", f"{(hours if pd.notna(hours) else 0):,.0f}시간", None),
        ("위험 점수", f"{row['risk_score']:.4f}", STATE_PILL_COLORS[state]),
        ("연속 경보", f"{row['streak']}일", None),
        ("주요 이상 원인", reason, None),
        ("권장 조치", action, STATE_PILL_COLORS[state] if state != K.STATE_NORMAL else None),
        ("우선 점검 순위", rank, None),
    ]
    note = _score_note(ctx, key)
    return items if note is None else [("점수 종류", note, None), *items]


def _score_note(ctx: AppContext, key: str) -> str | None:
    """실시간 모드에서 이 점수가 모델 점수인지 규칙 점수인지 (수집 서버가 남긴 note)."""
    if "note" not in ctx.tiered.columns:
        return None
    notes = ctx.tiered.loc[ctx.tiered["drive_key"] == key, "note"].dropna()
    return str(notes.iloc[-1]) if not notes.empty else None


def _group_detail(key: str, states: pd.DataFrame, groups: pd.DataFrame) -> None:
    """묶음 타일을 눌렀을 때: 그 모델의 정상 대수와, 경보 이력이 있지만 지금은 정상인 디스크 목록."""
    maker, model = key[len(GROUP_PREFIX):].split("|", 1)
    n = int(groups.loc[(groups["manufacturer"] == maker) & (groups["model"] == model), "n_normal"].sum())
    S.section(f"{maker} · {short_model(maker, model)} · 정상 {n:,}대 (묶음)")
    st.caption("경보가 난 적 없는 디스크는 서빙 파일에 일별 데이터가 없어 대수만 보여 줍니다. "
               "아래는 이 모델에서 경보 이력이 있지만 기준일에는 정상인 디스크입니다.")
    calm = states[(states["manufacturer"] == maker) & (states["model"] == model) & (states["state"] == K.STATE_NORMAL)]
    table = calm[["serial_number", "risk_score", "last_date"]].rename(
        columns={"serial_number": "시리얼", "risk_score": "위험 점수", "last_date": "마지막 수신"})
    table["마지막 수신"] = table["마지막 수신"].dt.strftime("%Y-%m-%d")
    st.dataframe(table, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 320),
                 column_config={"위험 점수": st.column_config.NumberColumn("위험 점수", format="%.4f")})
    st.download_button("CSV 다운로드", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"normal_{short_model(maker, model)}.csv", mime="text/csv")
