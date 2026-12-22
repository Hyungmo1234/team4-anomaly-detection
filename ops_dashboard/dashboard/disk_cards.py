"""전체 디스크 현황의 카드 지도 (st.components.v2: HTML/CSS/JS). 디스크 1대 = 카드 1장, 제조사별로 묶는다.

카드를 누르면 그 카드의 키를 trigger 값 "selected"로 돌려준다 → view_disks가 상세를 그 디스크로 바꾼다.
데이터는 JS가 textContent로만 넣는다 (시리얼·모델 이름을 HTML로 해석하지 않는다).
카드의 "n초 전 보고"는 브라우저에서 1초마다 다시 계산해, 서버 새로고침 사이에도 화면이 살아 있다.
"""

from __future__ import annotations

import math

import pandas as pd

from dashboard import limits as LM
import streamlit as st

from dashboard.disk_map import group_key, short_model
from dashboard.disks import STATE_HIGH, STATE_MISSING, STATE_NORMAL, STATE_ORDER, STATE_WATCH, relative_score
from dashboard.style import HIGH, MUTED, NORMAL, WATCH

COMPONENT_NAME = "ops_disk_cards"
STATE_COLORS = {STATE_HIGH: HIGH, STATE_WATCH: WATCH, STATE_NORMAL: NORMAL, STATE_MISSING: MUTED}

CSS = """
:host { display: block; font-family: "Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", system-ui, sans-serif; }
.wrap { display: flex; flex-direction: column; gap: 14px; padding: 2px 0 6px; }
.livebar { display: flex; align-items: center; gap: 10px; padding: 8px 12px; border-radius: 12px;
           background: linear-gradient(90deg, rgba(34, 197, 94, 0.10), rgba(34, 197, 94, 0.02) 60%);
           border: 1px solid rgba(34, 197, 94, 0.28); font-size: 12.5px; color: #CBD5E1; font-variant-numeric: tabular-nums; }
.livebar.late { background: linear-gradient(90deg, rgba(245, 158, 11, 0.12), transparent 60%); border-color: rgba(245, 158, 11, 0.35); }
.livebar .tag { font-weight: 800; letter-spacing: 0.08em; font-size: 11px; color: #22C55E; display: flex; align-items: center; gap: 6px; }
.livebar.late .tag { color: #F59E0B; }
.livebar .beat { width: 8px; height: 8px; border-radius: 50%; background: currentColor; position: relative; }
.livebar .beat::after { content: ""; position: absolute; inset: -5px; border-radius: 50%; border: 2px solid currentColor;
                        animation: ping 1.4s cubic-bezier(0, 0, 0.2, 1) infinite; }
@keyframes ping { 0% { transform: scale(0.5); opacity: 0.9; } 80%, 100% { transform: scale(1.8); opacity: 0; } }
.livebar .strong { color: #F1F5F9; font-weight: 700; }
.livebar .bars { display: flex; gap: 2px; align-items: flex-end; height: 14px; margin-left: auto; }
.livebar .bars span { width: 3px; border-radius: 1px; background: rgba(34, 197, 94, 0.75); animation: eq 1s ease-in-out infinite; }
.livebar.late .bars span { animation: none; background: rgba(148, 163, 184, 0.4); height: 4px !important; }
@keyframes eq { 0%, 100% { height: 3px; } 50% { height: 14px; } }
.card.flash { animation: arrive 1.2s ease-out; }
.card.s-high.flash { animation: arrive 1.2s ease-out, glow-high 1.1s ease-in-out 1.2s infinite; }
.card.s-watch.flash { animation: arrive 1.2s ease-out, glow-watch 1.65s ease-in-out 1.2s infinite; }
@keyframes arrive { 0% { box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.65), 0 0 18px rgba(34, 197, 94, 0.45); }
                    100% { box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); } }
.spark .now { animation: nowpulse 1.4s ease-in-out infinite; }
@keyframes nowpulse { 50% { opacity: 0.35; } }
.rack { background: linear-gradient(180deg, #0F1829 0%, #0C1424 100%); border: 1px solid #1F2A40; border-radius: 14px;
        padding: 10px 12px 12px; box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03); }
.sec-head { display: flex; align-items: center; gap: 8px; margin: 0 0 8px 2px; }
.sec-name { font-size: 13.5px; font-weight: 700; color: #F1F5F9; letter-spacing: -0.01em; }
.sec-count { font-size: 12px; color: #94A3B8; }
.sec-chips { display: flex; gap: 5px; margin-left: 2px; }
.chip { font-size: 11px; font-weight: 650; padding: 1px 7px; border-radius: 999px; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(88px, 1fr)); gap: 8px; }
.card { position: relative; display: flex; flex-direction: column; align-items: center; gap: 3px;
        background: #111A2C; border: 1px solid #1C273B; border-radius: 10px; padding: 8px 7px 6px;
        cursor: pointer; font: inherit; color: inherit; min-width: 0;
        transition: transform 120ms ease, border-color 160ms ease, box-shadow 160ms ease, background 160ms ease; }
.card:hover { transform: translateY(-2px); border-color: #334155; background: #142036;
              box-shadow: 0 12px 24px -14px rgba(0, 0, 0, 0.95); }
.card:focus-visible { outline: 2px solid #3B82F6; outline-offset: 2px; }
.card.sel { border-color: #3B82F6; background: #13213A; box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.35); }
.card.s-high { background: radial-gradient(120% 90% at 50% 0%, rgba(239, 68, 68, 0.20), #111A2C 70%); border-color: rgba(239, 68, 68, 0.45); }
.card.s-watch { background: radial-gradient(120% 90% at 50% 0%, rgba(245, 158, 11, 0.16), #111A2C 70%); border-color: rgba(245, 158, 11, 0.38); }
.card.s-missing { opacity: 0.6; border-style: dashed; }
.card.group { border-style: dashed; border-color: #334155; }
.hdd { width: 40px; height: 50px; display: block; }
.s-high .hdd { filter: drop-shadow(0 0 6px rgba(239, 68, 68, 0.55)); }
.s-high .platter { transform-origin: 20px 19px; animation: wobble 2.4s ease-in-out infinite; }
@keyframes wobble { 50% { opacity: 0.75; } }
.led { transition: fill 200ms; }
.led.on { animation: blink 1.1s steps(2, jump-none) infinite; }
/* 위험도가 높을수록 빨리 깜빡인다: 주의 1.5배, 고위험 2배 */
.s-watch .led.on { animation-duration: 0.733s; }
.s-high .led.on { animation-duration: 0.55s; }
/* 고위험·주의 칸: 테두리가 그 색으로 빛나며 숨 쉬듯 밝아졌다 어두워진다 (고위험이 더 빠르고 강하게) */
.card.s-high { border-color: rgba(239, 68, 68, 0.85); animation: glow-high 1.1s ease-in-out infinite; }
.card.s-watch { border-color: rgba(245, 158, 11, 0.75); animation: glow-watch 1.65s ease-in-out infinite; }
@keyframes glow-high {
  0%, 100% { box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.55), 0 0 10px rgba(239, 68, 68, 0.35); }
  50% { box-shadow: 0 0 0 2px rgba(239, 68, 68, 0.95), 0 0 22px rgba(239, 68, 68, 0.7); }
}
@keyframes glow-watch {
  0%, 100% { box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.45), 0 0 8px rgba(245, 158, 11, 0.25); }
  50% { box-shadow: 0 0 0 2px rgba(245, 158, 11, 0.85), 0 0 18px rgba(245, 158, 11, 0.55); }
}
.card.s-high.sel, .card.s-watch.sel { outline: 2px solid #3B82F6; outline-offset: 3px; }
@keyframes blink { 0% { opacity: 1; } 50% { opacity: 0.25; } }
.serial { font-size: 11px; font-weight: 650; color: #CBD5E1; max-width: 100%; padding: 0 2px;
          white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.spark { width: 100%; height: 16px; display: block; margin-top: 2px; }
.limit { font-size: 9.5px; font-weight: 650; line-height: 1.2; margin-top: 1px; padding: 0 5px; border-radius: 999px;
         white-space: nowrap; color: #64748B; }
.limit.out { color: #FCA5A5; background: rgba(239, 68, 68, 0.16); }
.limit.out1 { color: #FCD34D; background: rgba(245, 158, 11, 0.15); }
.score { font-size: 13px; font-weight: 760; font-variant-numeric: tabular-nums; line-height: 1.1; letter-spacing: -0.01em; }
@media (prefers-reduced-motion: reduce) {
  .card, .card.flash, .card.s-high, .card.s-watch, .led.on, .s-high .platter, .livebar .beat::after, .livebar .bars span, .spark .now { animation: none; transition: none; }
}
"""

JS = r"""
const LIVE_SECONDS = 60;
const NS = "http://www.w3.org/2000/svg";
const SEEN = new Map();   // 디스크별 지난 화면의 마지막 보고 시각 → 새 보고가 오면 칸이 번쩍인다

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

function svg(tag, attrs) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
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

function tint(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

// 3.5" 하드디스크 윗면: 몸체, 플래터(원판), 헤드 암, 나사, 상태 LED
function hddIcon(color, group) {
  const g = svg("svg", { viewBox: "0 0 40 50", class: "hdd", "aria-hidden": "true" });
  if (group) {   // 묶음: 뒤에 디스크가 더 있는 모양
    g.appendChild(svg("rect", { x: 6, y: 1, width: 31, height: 44, rx: 4, fill: "#0F172A", stroke: "#334155", "stroke-width": 1.2 }));
  }
  g.appendChild(svg("rect", { x: 2, y: group ? 5 : 1, width: 36, height: group ? 44 : 48, rx: 5,
                              fill: "#1A2436", stroke: tint(color, 0.85), "stroke-width": 1.4 }));
  for (const [x, y] of [[5.5, 4.5], [34.5, 4.5], [5.5, 45.5], [34.5, 45.5]]) {
    g.appendChild(svg("circle", { cx: x, cy: group ? y + (y > 20 ? 0 : 4) : y, r: 1, fill: "#475569" }));
  }
  const pl = svg("g", { class: "platter" });
  pl.appendChild(svg("circle", { cx: 20, cy: 19, r: 13, fill: tint(color, 0.22), stroke: tint(color, 0.9), "stroke-width": 1.2 }));
  pl.appendChild(svg("circle", { cx: 20, cy: 19, r: 8.5, fill: "none", stroke: tint(color, 0.35), "stroke-width": 0.8 }));
  pl.appendChild(svg("circle", { cx: 20, cy: 19, r: 2.6, fill: "#0B1220", stroke: tint(color, 0.9), "stroke-width": 1 }));
  g.appendChild(pl);
  g.appendChild(svg("path", { d: "M31 41 L23.5 22.5", stroke: "#CBD5E1", "stroke-width": 1.8, "stroke-linecap": "round" }));
  g.appendChild(svg("circle", { cx: 31, cy: 41, r: 2.6, fill: "#334155", stroke: "#94A3B8", "stroke-width": 0.8 }));
  const led = svg("circle", { cx: 8, cy: 41.5, r: 1.9, fill: "#334155", class: "led" });
  g.appendChild(led);
  return [g, led];
}

// 칸 안의 작은 위험도 추이 (최근 15분, 1분 단위). 높이 = 임계값 기준(0.6 주의, 0.8 위험), 빈 분은 끊는다.
function spark(values, color) {
  const g = svg("svg", { viewBox: "0 0 100 20", preserveAspectRatio: "none", class: "spark", "aria-hidden": "true" });
  const y = (v) => 19 - v * 18;
  for (const [lvl, c] of [[0.6, "rgba(245, 158, 11, 0.35)"], [0.8, "rgba(239, 68, 68, 0.4)"]]) {
    g.appendChild(svg("line", { x1: 0, x2: 100, y1: y(lvl), y2: y(lvl), stroke: c, "stroke-width": 1,
                                "stroke-dasharray": "2 3", "vector-effect": "non-scaling-stroke" }));
  }
  if (!values || !values.some((v) => v !== null)) return g;
  const step = 100 / Math.max(values.length - 1, 1);
  let line = "", area = "", start = null, last = null;
  values.forEach((v, i) => {
    if (v === null) {
      if (start !== null) area += `L${last},20 L${start},20 Z `;
      start = null; return;
    }
    const x = (i * step).toFixed(1), yy = y(v).toFixed(1);
    if (start === null) { line += `M${x},${yy} `; area += `M${x},20 L${x},${yy} `; start = x; }
    else { line += `L${x},${yy} `; area += `L${x},${yy} `; }
    last = x;
  });
  if (start !== null) area += `L${last},20 L${start},20 Z`;
  g.appendChild(svg("path", { d: area, fill: color, "fill-opacity": 0.22 }));
  g.appendChild(svg("path", { d: line, fill: "none", stroke: color, "stroke-width": 1.6, "stroke-linejoin": "round",
                              "vector-effect": "non-scaling-stroke" }));
  const lastIdx = values.map((v, i) => (v === null ? -1 : i)).filter((i) => i >= 0).pop();
  g.appendChild(svg("circle", { cx: (lastIdx * step).toFixed(1), cy: y(values[lastIdx]).toFixed(1), r: 2.2, fill: color,
                                class: lastIdx === values.length - 1 || lastIdx === values.length - 2 ? "now" : "" }));
  return g;
}

function card(c, selected, onPick, clocks) {
  const b = el("button", `card s-${c.cls}` + (c.group ? " group" : "") + (c.key === selected ? " sel" : ""));
  b.type = "button";
  b.setAttribute("aria-pressed", c.key === selected ? "true" : "false");
  b.setAttribute("aria-label", `${c.title} ${c.state} ${c.value}${c.unit || ""}`);
  const [icon, led] = hddIcon(c.color, c.group);
  b.appendChild(icon);
  b.appendChild(el("div", "serial", c.short || c.title));
  const score = el("div", "score", c.value + (c.unit || ""));
  score.style.color = c.cls === "normal" ? "#E2E8F0" : c.color;
  b.appendChild(score);
  if (!c.group && c.limit) b.appendChild(el("div", "limit" + (c.limitN >= 2 ? " out" : c.limitN === 1 ? " out1" : ""), c.limit));
  if (!c.group) b.appendChild(spark(c.spark, c.color));
  const tick = () => {
    const a = ago(c.received);
    const on = !!a && a[0] < LIVE_SECONDS;
    led.classList.toggle("on", on);
    led.setAttribute("fill", on ? "#22C55E" : (c.cls === "missing" ? "#475569" : "#334155"));
    b.title = c.tip + (a ? `\n${a[1]}` : "");
  };
  clocks.push(tick);
  const prev = SEEN.get(c.key);
  if (c.received && prev && prev !== c.received) b.classList.add("flash");
  if (c.received) SEEN.set(c.key, c.received);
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
  const all = ((data && data.sections) || []).flatMap((sec) => sec.cards).filter((c) => c.received);
  if (all.length) {
    const bar = el("div", "livebar");
    const tag = el("span", "tag"); tag.append(el("span", "beat"), el("span", null, "LIVE"));
    const text = el("span");
    const bars = el("span", "bars");
    for (let i = 0; i < 5; i++) { const b = el("span"); b.style.animationDelay = `${i * 0.13}s`; bars.appendChild(b); }
    bar.append(tag, text, bars);
    root.appendChild(bar);
    clocks.push(() => {
      const times = all.map((c) => Date.parse(c.received)).filter((t) => !isNaN(t));
      const lastSec = Math.max(0, Math.round((Date.now() - Math.max(...times)) / 1000));
      const fresh = times.filter((t) => Date.now() - t < LIVE_SECONDS * 1000).length;
      const late = lastSec >= LIVE_SECONDS;
      bar.classList.toggle("late", late);
      tag.lastChild.textContent = late ? "수신 지연" : "LIVE";
      text.replaceChildren(
        el("span", null, late ? "마지막 보고 " : "실시간 수신 중 · 마지막 보고 "),
        el("span", "strong", lastSec < 60 ? `${lastSec}초 전` : `${Math.floor(lastSec / 60)}분 전`),
        el("span", null, " · 1분 안에 보고한 디스크 "),
        el("span", "strong", `${fresh} / ${times.length}대`),
        el("span", null, " · 15초마다 SMART 수신, 5초마다 화면 갱신"));
    });
  }
  const onPick = (key, node) => {
    root.querySelectorAll(".card.sel").forEach((n) => { n.classList.remove("sel"); n.setAttribute("aria-pressed", "false"); });
    node.classList.add("sel"); node.setAttribute("aria-pressed", "true");
    setTriggerValue("selected", key);
  };
  for (const sec of (data && data.sections) || []) {
    const box = el("section", "rack");
    const head = el("div", "sec-head");
    head.append(el("span", "sec-name", sec.maker), el("span", "sec-count", `${sec.count.toLocaleString()}대`));
    const chips = el("span", "sec-chips");
    for (const ch of sec.chips) {
      const chip = el("span", "chip", `${ch.state} ${ch.n}`);
      chip.style.color = ch.color; chip.style.background = tint(ch.color, 0.16);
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


SIM_PREFIX = "SIM-"


def short_serial(serial: str) -> str:
    """칸이 작아서 시연 장비의 공통 접두어(SIM-)는 뗀다. 나머지 시리얼은 그대로 (길면 화면에서 말줄임)."""
    return serial[len(SIM_PREFIX):] if serial.startswith(SIM_PREFIX) else serial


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
    tip = f"{r.serial_number} · {r.manufacturer}\n{r.model}\n{r.state} · 위험 점수 {r.risk_score:.4f}"
    if hours is not None:
        tip += f"\n가동 {hours:,.0f}시간"
    if r.streak:
        tip += f"\n연속 경보 {r.streak}일"
    n_out = int(getattr(r, "outside_n", 0) or 0)
    if n_out:
        tip += f"\n임계 이탈 {n_out}개: {r.outside_cols}"
    return {"key": r.drive_key, "title": r.serial_number, "short": short_serial(r.serial_number),
            "model": short_model(r.manufacturer, r.model),
            "state": r.state, "cls": _STATE_CLASS[r.state], "color": color, "value": value, "unit": unit,
            "spark": spark, "received": received, "facts": facts, "tip": tip, "group": False,
            "limit": LM.label(n_out) if hasattr(r, "outside_n") else "", "limitN": n_out}


def _group_card(g) -> dict:
    return {"key": group_key(g.manufacturer, g.model), "title": short_model(g.manufacturer, g.model),
            "short": short_model(g.manufacturer, g.model),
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
