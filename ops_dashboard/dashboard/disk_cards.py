"""전체 디스크 현황의 카드 지도 (st.components.v2: HTML/CSS/JS). 디스크 1대 = 카드 1장, 제조사별로 묶는다.

카드를 누르면 그 카드의 키를 trigger 값 "selected"로 돌려준다 → view_disks가 상세를 그 디스크로 바꾼다.
데이터는 JS가 textContent로만 넣는다 (시리얼·모델 이름을 HTML로 해석하지 않는다).
카드의 "n초 전 보고"는 브라우저에서 1초마다 다시 계산해, 서버 새로고침 사이에도 화면이 살아 있다.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from dashboard.disk_map import group_key, short_model
from dashboard.disks import STATE_HIGH, STATE_MISSING, STATE_NORMAL, STATE_ORDER, STATE_WATCH, relative_score
from dashboard.style import HIGH, MUTED, NORMAL, WATCH

COMPONENT_NAME = "ops_disk_cards"
STATE_COLORS = {STATE_HIGH: HIGH, STATE_WATCH: WATCH, STATE_NORMAL: NORMAL, STATE_MISSING: MUTED}

CSS = """
:host { display: block; font-family: "Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", system-ui, sans-serif; }
.wrap { display: flex; flex-direction: column; gap: 22px; padding: 4px 2px 8px; }
.sec-head { display: flex; align-items: baseline; gap: 10px; margin: 0 0 10px 2px; }
.sec-name { font-size: 15px; font-weight: 700; color: #111827; letter-spacing: -0.01em; }
.sec-count { font-size: 13px; color: #6B7280; }
.sec-chips { display: flex; gap: 6px; margin-left: 4px; }
.chip { font-size: 11.5px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(196px, 1fr)); gap: 12px; }
.card { position: relative; background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 14px;
        padding: 12px 14px 10px; cursor: pointer; text-align: left; font: inherit; color: inherit;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05);
        transition: transform 120ms ease, box-shadow 160ms ease, border-color 160ms ease; }
.card:hover { transform: translateY(-2px); box-shadow: 0 8px 20px -8px rgba(16, 24, 40, 0.22); }
.card:focus-visible { outline: 2px solid #2563EB; outline-offset: 2px; }
.card.sel { border-color: #2563EB; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.18), 0 8px 20px -10px rgba(37, 99, 235, 0.35); }
.card.s-high { background: linear-gradient(180deg, #FFF5F5 0%, #FFFFFF 70%); border-color: #F6C9C6; }
.card.s-watch { background: linear-gradient(180deg, #FFF8F0 0%, #FFFFFF 70%); border-color: #F9D9B8; }
.card.s-missing { background: #F9FAFB; border-style: dashed; }
.card.group { background: #FAFBFC; border-style: dashed; }
.top { display: flex; align-items: center; gap: 7px; }
.dot { width: 8px; height: 8px; border-radius: 50%; flex: none; position: relative; }
.s-high .dot::after { content: ""; position: absolute; inset: -4px; border-radius: 50%; border: 2px solid currentColor;
                      opacity: 0; animation: ping 1.6s cubic-bezier(0, 0, 0.2, 1) infinite; }
@keyframes ping { 0% { transform: scale(0.6); opacity: 0.7; } 80%, 100% { transform: scale(1.6); opacity: 0; } }
.serial { font-size: 13px; font-weight: 700; color: #111827; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.badge { margin-left: auto; font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; flex: none; }
.model { font-size: 11.5px; color: #6B7280; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mid { display: flex; align-items: flex-end; justify-content: space-between; gap: 8px; margin-top: 8px; }
.score { font-size: 22px; font-weight: 750; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; line-height: 1; }
.score small { font-size: 11px; font-weight: 600; color: #9CA3AF; margin-left: 3px; letter-spacing: 0; }
.spark { width: 92px; height: 30px; flex: none; }
.foot { display: flex; align-items: center; gap: 6px; margin-top: 9px; font-size: 11px; color: #6B7280;
        font-variant-numeric: tabular-nums; }
.live { width: 6px; height: 6px; border-radius: 50%; background: #D1D5DB; flex: none; }
.live.on { background: #22C55E; box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18); animation: breathe 2s ease-in-out infinite; }
@keyframes breathe { 50% { box-shadow: 0 0 0 5px rgba(34, 197, 94, 0.06); } }
.foot .sep { color: #D1D5DB; }
.flash { animation: flash 900ms ease-out; }
@keyframes flash { 0% { box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.35); } 100% { box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05); } }
@media (prefers-reduced-motion: reduce) { .card, .flash, .live.on, .s-high .dot::after { animation: none; transition: none; } }
"""

JS = r"""
const LIVE_SECONDS = 60;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

function ago(iso) {
  if (!iso) return null;
  const s = Math.max(0, Math.round((Date.now() - Date.parse(iso)) / 1000));
  if (s < 60) return [s, `${s}초 전 보고`];
  if (s < 3600) return [s, `${Math.floor(s / 60)}분 전 보고`];
  if (s < 86400) return [s, `${Math.floor(s / 3600)}시간 전 보고`];
  return [s, `${Math.floor(s / 86400)}일 전 보고`];
}

function spark(values, color) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 100 30");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "spark");
  const y = (v) => 28 - v * 26;
  for (const [lvl, c] of [[0.6, "#F3C99B"], [0.8, "#F1A7A2"]]) {
    const line = document.createElementNS(NS, "line");
    line.setAttribute("x1", "0"); line.setAttribute("x2", "100");
    line.setAttribute("y1", y(lvl)); line.setAttribute("y2", y(lvl));
    line.setAttribute("stroke", c); line.setAttribute("stroke-width", "1");
    line.setAttribute("stroke-dasharray", "3 3"); line.setAttribute("vector-effect", "non-scaling-stroke");
    svg.appendChild(line);
  }
  if (!values || values.length === 0) return svg;
  const step = 100 / Math.max(values.length - 1, 1);
  let d = "", area = "", start = null, last = null;
  values.forEach((v, i) => {
    if (v === null) {
      if (start !== null) area += `L${last},30 L${start},30 Z `;
      start = null; return;
    }
    const x = (i * step).toFixed(2), yy = y(v).toFixed(2);
    if (start === null) { d += `M${x},${yy} `; area += `M${x},30 L${x},${yy} `; start = x; }
    else { d += `L${x},${yy} `; area += `L${x},${yy} `; }
    last = x;
  });
  if (start !== null) area += `L${last},30 L${start},30 Z`;
  const fill = document.createElementNS(NS, "path");
  fill.setAttribute("d", area); fill.setAttribute("fill", color); fill.setAttribute("fill-opacity", "0.10");
  svg.appendChild(fill);
  const path = document.createElementNS(NS, "path");
  path.setAttribute("d", d); path.setAttribute("fill", "none"); path.setAttribute("stroke", color);
  path.setAttribute("stroke-width", "1.8"); path.setAttribute("stroke-linejoin", "round");
  path.setAttribute("vector-effect", "non-scaling-stroke");
  svg.appendChild(path);
  return svg;
}

function tint(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

function card(c, selected, onPick, clocks) {
  const b = el("button", `card s-${c.cls}` + (c.group ? " group" : "") + (c.key === selected ? " sel" : ""));
  b.type = "button";
  b.title = c.tip;
  b.setAttribute("aria-pressed", c.key === selected ? "true" : "false");
  const top = el("div", "top");
  const dot = el("span", "dot"); dot.style.background = c.color; dot.style.color = c.color;
  top.append(dot, el("span", "serial", c.title));
  const badge = el("span", "badge", c.state);
  badge.style.color = c.color; badge.style.background = tint(c.color, 0.1);
  top.appendChild(badge);
  b.append(top, el("div", "model", c.model));
  const mid = el("div", "mid");
  const score = el("div", "score", c.value);
  score.style.color = c.cls === "normal" ? "#111827" : c.color;
  if (c.unit) score.appendChild(el("small", null, c.unit));
  mid.appendChild(score);
  if (!c.group) mid.appendChild(spark(c.spark, c.color));
  b.appendChild(mid);
  const foot = el("div", "foot");
  if (c.received) {
    const live = el("span", "live");
    const when = el("span", null, "");
    clocks.push(() => {
      const a = ago(c.received);
      when.textContent = a ? a[1] : "";
      live.classList.toggle("on", !!a && a[0] < LIVE_SECONDS);
    });
    foot.append(live, when);
  }
  (c.facts || []).forEach((f) => {
    if (foot.childNodes.length) foot.appendChild(el("span", "sep", "·"));
    foot.appendChild(el("span", null, f));
  });
  if (foot.childNodes.length) b.appendChild(foot);
  b.addEventListener("click", () => onPick(c.key, b));
  return b;
}

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const old = parentElement.querySelector(".wrap");
  if (old) old.remove();
  const root = el("div", "wrap");
  parentElement.appendChild(root);
  const clocks = [];
  const onPick = (key, node) => {
    root.querySelectorAll(".card.sel").forEach((n) => { n.classList.remove("sel"); n.setAttribute("aria-pressed", "false"); });
    node.classList.add("sel"); node.setAttribute("aria-pressed", "true");
    setTriggerValue("selected", key);
  };
  for (const sec of (data && data.sections) || []) {
    const box = el("section");
    const head = el("div", "sec-head");
    head.append(el("span", "sec-name", sec.maker), el("span", "sec-count", `${sec.count.toLocaleString()}대`));
    const chips = el("span", "sec-chips");
    for (const ch of sec.chips) {
      const chip = el("span", "chip", `${ch.state} ${ch.n}`);
      chip.style.color = ch.color; chip.style.background = tint(ch.color, 0.1);
      chips.appendChild(chip);
    }
    head.appendChild(chips);
    const grid = el("div", "grid");
    sec.cards.forEach((c) => grid.appendChild(card(c, data.selected, onPick, clocks)));
    box.append(head, grid);
    root.appendChild(box);
  }
  const tick = () => clocks.forEach((f) => f());
  tick();
  const timer = setInterval(tick, 1000);
  return () => clearInterval(timer);
}
"""

_STATE_CLASS = {STATE_HIGH: "high", STATE_WATCH: "watch", STATE_NORMAL: "normal", STATE_MISSING: "missing"}


def _num(v) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v) else float(v)


def _disk_card(r, spark_row: pd.Series | None, received: str | None, minute: bool) -> dict:
    color = STATE_COLORS[r.state]
    spark = [] if spark_row is None else [
        None if pd.isna(v) else round(min(max(relative_score(float(v), r.tier1_thr, r.tier2_thr), 0.0), 1.0), 4)
        for v in spark_row]
    facts = []
    if r.state == STATE_MISSING:
        value, unit = f"미수신 {r.days_missing}일", ""
    else:
        value, unit = f"{r.risk_score:.4f}", ""
        if r.streak:
            facts.append(f"연속 {r.streak}일")
    hours = _num(r.power_on_hours)
    if hours is not None and not received:
        facts.append(f"가동 {hours:,.0f}h")
    tip = f"{r.serial_number}\n{r.model}\n{r.state} · 위험 점수 {r.risk_score:.4f}"
    if hours is not None:
        tip += f"\n가동 {hours:,.0f}시간"
    tip += f"\n선: {'최근 15분 1분 단위' if minute else '최근 14일'} (점선 = 주의·위험 기준)"
    return {"key": r.drive_key, "title": r.serial_number, "model": short_model(r.manufacturer, r.model),
            "state": r.state, "cls": _STATE_CLASS[r.state], "color": color, "value": value, "unit": unit,
            "spark": spark, "received": received, "facts": facts, "tip": tip, "group": False}


def _group_card(g) -> dict:
    return {"key": group_key(g.manufacturer, g.model), "title": short_model(g.manufacturer, g.model),
            "model": "정상 디스크 묶음", "state": STATE_NORMAL, "cls": "normal", "color": NORMAL,
            "value": f"{int(g.n_normal):,}", "unit": "대", "spark": [], "received": None,
            "facts": ["눌러서 목록 보기"], "tip": f"{g.model}\n정상 {int(g.n_normal):,}대 (묶음)", "group": True}


def payload(tiles: pd.DataFrame, sparks: pd.DataFrame, groups: pd.DataFrame | None,
            received: dict[str, str], selected: str | None, minute: bool = False) -> dict:
    """카드 지도에 넘길 데이터 (JSON). 제조사 이름순, 제조사 안에서는 tiles 순서 그대로."""
    by_maker: dict[str, dict] = {}
    for r in tiles.itertuples(index=False):
        spark_row = sparks.loc[r.drive_key] if r.drive_key in sparks.index else None
        sec = by_maker.setdefault(r.manufacturer, {"maker": r.manufacturer, "count": 0, "cards": [], "states": {}})
        sec["cards"].append(_disk_card(r, spark_row, received.get(r.drive_key), minute))
        sec["count"] += 1
        sec["states"][r.state] = sec["states"].get(r.state, 0) + 1
    for g in (groups.itertuples(index=False) if groups is not None else []):
        sec = by_maker.setdefault(g.manufacturer, {"maker": g.manufacturer, "count": 0, "cards": [], "states": {}})
        sec["cards"].append(_group_card(g))
        sec["count"] += int(g.n_normal)
    sections = []
    for maker in sorted(by_maker):
        sec = by_maker[maker]
        chips = [{"state": s, "n": sec["states"][s], "color": STATE_COLORS[s]}
                 for s in STATE_ORDER if s != STATE_NORMAL and sec["states"].get(s)]
        sections.append({"maker": maker, "count": sec["count"], "cards": sec["cards"], "chips": chips})
    return {"sections": sections, "selected": selected}


def received_times(tiered: pd.DataFrame) -> dict[str, str]:
    """디스크별 마지막 보고 시각(UTC ISO). 파일(시연) 데이터처럼 칸이 없으면 빈 dict."""
    if "received_at" not in tiered.columns:
        return {}
    last = tiered.dropna(subset=["received_at"]).groupby("drive_key")["received_at"].max()
    return {k: str(v) for k, v in last.items() if str(v)}


@st.cache_resource(show_spinner=False)
def _component():
    return st.components.v2.component(COMPONENT_NAME, css=CSS, js=JS)


def render(data: dict, key: str) -> str | None:
    """카드 지도를 그리고, 이번 실행에서 누른 카드 키(없으면 None)를 돌려준다."""
    result = _component()(data=data, key=key, on_selected_change=lambda: None)
    return getattr(result, "selected", None)
