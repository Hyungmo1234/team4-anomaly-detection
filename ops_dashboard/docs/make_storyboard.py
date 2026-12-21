"""HDD 관제 대시보드 화면기획서(.pptx) 생성."""

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = sys.argv[1]
FONT = "맑은 고딕"
NAVY, TEXT, SUB, LINE, BG = "1F3A5F", "1F2937", "6B7280", "D1D5DB", "F5F7FA"
HIGH, WATCH, NORMAL, MARK = "C62828", "EF6C00", "2E7D32", "2563EB"
VERSION, DATE = "v0.1", "2026-12-21"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rgb(h):
    return RGBColor.from_string(h)


def _font(run, size, bold, color):
    f = run.font
    f.size, f.bold, f.name = Pt(size), bold, FONT
    f.color.rgb = rgb(color)
    rpr = run._r.get_or_add_rPr()
    ea = rpr.makeelement(qn("a:ea"), {"typeface": FONT})
    rpr.append(ea)


def set_text(tf, text, size=10, bold=False, color=TEXT, align=PP_ALIGN.LEFT, spacing=None):
    raw = text if isinstance(text, list) else [text]
    lines = []  # 줄바꿈(\n)은 문단을 나눠서 처리한다
    for ln in raw:
        if isinstance(ln, str):
            lines += ln.split("\n")
        elif len(ln) == 1 and isinstance(ln[0], tuple) and "\n" in ln[0][0]:
            seg, b, c = ln[0]
            lines += [((piece, b, c),) for piece in seg.split("\n")]
        else:
            lines.append(ln)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        # (텍스트, 굵게, 색) 조각 리스트도 받는다
        parts = ln if isinstance(ln, tuple) and isinstance(ln[0], tuple) else ((ln, bold, color),)
        for seg, b, c in parts:
            _font(p.add_run(), size, b, c)
            p.runs[-1].text = seg


def box(sl, x, y, w, h, fill=None, line=LINE, lw=0.75, shape=MSO_SHAPE.RECTANGLE, text=None, size=10,
        bold=False, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE, dash=None, margin=0.06, spacing=None):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
        if dash:
            s.line.dash_style = dash
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.12
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.18 if margin >= 0.2 else 0.02)
    tf.vertical_anchor = anchor
    if text is not None:
        set_text(tf, text, size, bold, color, align, spacing)
    return s


def label(sl, x, y, w, h, text, size=10, bold=False, color=TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None):
    return box(sl, x, y, w, h, line=None, text=text, size=size, bold=bold, color=color, align=align,
               anchor=anchor, margin=0.0, spacing=spacing)


def line(sl, x1, y1, x2, y2, color=LINE, width=1.0, dash=None):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = dash
    return c


def polyline(sl, pts, color, width=1.25):
    ff = sl.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]), scale=1.0)
    ff.add_line_segments([(Inches(x), Inches(y)) for x, y in pts[1:]], close=False)
    s = ff.convert_to_shape()
    s.fill.background()
    s.line.color.rgb = rgb(color)
    s.line.width = Pt(width)
    s.shadow.inherit = False
    return s


def marker(sl, n, x, y, d=0.27):
    box(sl, x, y, d, d, fill=MARK, line=None, shape=MSO_SHAPE.OVAL, text=str(n), size=10, bold=True,
        color="FFFFFF", align=PP_ALIGN.CENTER, margin=0.0)


def table(sl, x, y, w, rows, col_w, size=9, row_h=0.3, header_fill=NAVY):
    shp = sl.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    t = shp.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(header_fill if i == 0 else ("FFFFFF" if i % 2 else BG))
            c.margin_left = c.margin_right = Inches(0.07)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            color = "FFFFFF" if i == 0 else TEXT
            if isinstance(val, tuple):  # (텍스트, 색) → 색 강조
                val, color = val
            set_text(tf, val, size, bold=(i == 0 or j == 0), color=color)
    return t


# ---------------------------------------------------------------- 공통 틀

page_no = [0]


def new_slide(title, subtitle=None, screen_id="OPS-01"):
    sl = prs.slides.add_slide(BLANK)
    page_no[0] += 1
    box(sl, 0, 0, 13.333, 0.08, fill=NAVY, line=None)
    label(sl, 0.4, 0.28, 8.5, 0.5, title, size=22, bold=True, color=NAVY)
    if subtitle:
        label(sl, 0.4, 0.78, 9.0, 0.3, subtitle, size=11, color=SUB)
    meta = [["화면 ID", "화면명", "작성", "버전"], [screen_id, "실무 관제 대시보드", f"4조 · {DATE}", VERSION]]
    table(sl, 8.95, 0.25, 4.0, meta, [0.8, 1.45, 1.15, 0.6], size=8, row_h=0.26)
    line(sl, 0.4, 1.1, 12.93, 1.1, color=LINE, width=0.75)
    label(sl, 0.4, 7.1, 8, 0.25, "HDD 이상 탐지 실무 관제 대시보드 화면기획서 · 4조", size=8, color=SUB)
    label(sl, 12.0, 7.1, 0.93, 0.25, str(page_no[0]), size=8, color=SUB, align=PP_ALIGN.RIGHT)
    return sl


# ---------------------------------------------------------------- 와이어프레임

BARS_HIGH = [1, 1, 2, 1, 2, 2, 1, 3, 2, 2, 3, 2, 3, 4, 3, 3, 4, 3, 5, 4, 4, 5, 4, 6, 5, 5, 6, 6, 7, 7]
BARS_WATCH = [6, 7, 6, 8, 7, 9, 8, 8, 9, 10, 9, 11, 10, 10, 12, 11, 12, 13, 12, 14, 13, 13, 15, 14, 15, 16, 15, 17, 16, 18]

SECTIONS = {  # (y 시작, y 끝) — 와이어프레임 높이 대비 비율
    "status": (0.055, 0.115),
    "filter": (0.125, 0.19),
    "kpi": (0.205, 0.385),
    "chart": (0.40, 0.615),
    "table": (0.63, 0.835),
    "drill": (0.85, 0.99),
}
SECTION_NO = {"status": 1, "filter": 2, "kpi": 3, "chart": 4, "table": 5, "drill": 6}


def wire(sl, X, Y, W, H, focus=(), variant="all"):
    """대시보드 와이어프레임. focus에 든 영역은 파란 테두리로 강조한다."""
    fx = lambda f: X + f * W  # noqa: E731
    fy = lambda f: Y + f * H  # noqa: E731
    s = W / 7.4  # 글자 크기 배율

    box(sl, X, Y, W, H, fill="FFFFFF", line="9CA3AF", lw=1)
    box(sl, X, Y, W, 0.04 * H, fill="E5E7EB", line=None)
    for i, c in enumerate(("F87171", "FBBF24", "34D399")):
        box(sl, X + 0.08 + i * 0.12, Y + 0.012 * H, 0.07, 0.07, fill=c, line=None, shape=MSO_SHAPE.OVAL)
    box(sl, fx(0.12), Y + 0.007 * H, 0.45 * W, 0.026 * H, fill="FFFFFF", line=None,
        text="localhost:8501", size=6.5 * s, color=SUB, margin=0.05)

    L, R = 0.025, 0.975
    inner = R - L

    # 1 상태 표시
    y0, y1 = SECTIONS["status"]
    label(sl, fx(L), fy(y0), 0.5 * W, 0.04 * H, "HDD 이상 탐지 관제", size=12 * s, bold=True, color=NAVY)
    label(sl, fx(L), fy(y0 + 0.035), 0.6 * W, 0.03 * H,
          "Western Digital: 평가 진행 중 (집계 제외)", size=6.5 * s, color=SUB)
    box(sl, fx(0.66), fy(y0 + 0.005), 0.13 * W, 0.03 * H, line=WATCH, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        text="샘플 데이터", size=6.5 * s, bold=True, color=WATCH, align=PP_ALIGN.CENTER)
    label(sl, fx(0.80), fy(y0 + 0.01), 0.18 * W, 0.03 * H, "모델 기준 2026-12-21", size=6.5 * s, color=SUB,
          align=PP_ALIGN.RIGHT)

    # 2 필터 바
    y0, y1 = SECTIONS["filter"]
    names = [("제조사", "전체"), ("경보 티어", "전체"), ("연속 경보", "1일 이상"), ("기준일", "2026-09-30")]
    cw = inner / 4
    for i, (n, v) in enumerate(names):
        x = fx(L + i * cw)
        label(sl, x, fy(y0), cw * W, 0.025 * H, n, size=6 * s, color=SUB)
        box(sl, x, fy(y0 + 0.025), (cw - 0.015) * W, 0.035 * H, fill="FFFFFF", line="9CA3AF",
            shape=MSO_SHAPE.ROUNDED_RECTANGLE, text=f"{v}", size=7 * s)
        label(sl, x + (cw - 0.045) * W, fy(y0 + 0.029), 0.2, 0.03 * H, "▾", size=7 * s, color=SUB)

    # 3 KPI 카드
    y0, y1 = SECTIONS["kpi"]
    cards = [
        ("모니터링 디스크", "162,288대", "HGST · Toshiba", None),
        ("2티어 고위험", "37대", "즉시 교체·데이터 이관 권장", HIGH),
        ("1티어 주의", "412대", "백업·집중 모니터링 권장", WATCH),
        ("오경보율 · 사전 감지", "9.29 /1k", "주의 기준 12.95 · 리드타임 19.0일", None),
    ]
    for i, (t, v, sub, c) in enumerate(cards):
        x = fx(L + i * cw)
        w = (cw - 0.015) * W
        box(sl, x, fy(y0), w, 0.135 * H, fill="FFFFFF", line=LINE)
        if c:
            box(sl, x, fy(y0), 0.05, 0.135 * H, fill=c, line=None)
        label(sl, x + 0.1, fy(y0 + 0.012), w - 0.15, 0.03 * H, t, size=6.5 * s, color=SUB)
        label(sl, x + 0.1, fy(y0 + 0.04), w - 0.15, 0.05 * H, v, size=13 * s, bold=True, color=c or TEXT)
        label(sl, x + 0.1, fy(y0 + 0.098), w - 0.15, 0.03 * H, sub, size=5.8 * s, color=SUB)
    label(sl, fx(L), fy(y0 + 0.147), 0.7 * W, 0.03 * H,
          "▸ 모델 검증 성능 상세 (제조사별 Drive Recall · Precision · FA/1k · Lead Time)", size=6 * s, color=SUB)

    # 4 차트
    y0, y1 = SECTIONS["chart"]
    pw = (inner / 2 - 0.008) * W
    ph = (y1 - y0) * H
    lx, rx = fx(L), fx(L + inner / 2 + 0.008)
    for x, t in ((lx, "일별 경보 추이 (최근 30일)"), (rx, "제조사별 경보 분포" if variant != "maker" else "모델별 경보 분포 (상위 10)")):
        box(sl, x, fy(y0), pw, ph, fill="FFFFFF", line=LINE)
        label(sl, x + 0.08, fy(y0 + 0.01), pw - 0.1, 0.03 * H, t, size=7 * s, bold=True)
    base = fy(y1 - 0.025)
    top = fy(y0 + 0.055)
    unit = (base - top) / 26
    bw = (pw - 0.3) / 30
    for i, (hh, ww) in enumerate(zip(BARS_HIGH, BARS_WATCH)):
        x = lx + 0.15 + i * bw
        box(sl, x, base - ww * unit, bw * 0.7, ww * unit, fill=WATCH, line=None)
        box(sl, x, base - (ww + hh) * unit, bw * 0.7, hh * unit, fill=HIGH, line=None)
    line(sl, lx + 0.12, base, lx + pw - 0.1, base, color="9CA3AF", width=0.5)
    rows = [("Toshiba", 0.35, 0.95), ("HGST", 0.55, 0.35)] if variant != "maker" else \
        [("MG07ACA14TA", 0.3, 0.9), ("MG08ACA16TEY", 0.2, 0.55), ("MG10ACA20TE", 0.1, 0.3), ("MQ01ABF050", 0.05, 0.15)]
    rh = (base - top) / (len(rows) + 0.5)
    for i, (n, hi, wa) in enumerate(rows):
        yy = top + 0.1 + i * rh
        label(sl, rx + 0.08, yy, 0.95 * s, rh * 0.6, n, size=6 * s, color=SUB, anchor=MSO_ANCHOR.MIDDLE)
        bx = rx + 0.08 + 1.0 * s
        full = pw - 1.25 * s
        box(sl, bx, yy, full * hi * 0.6, rh * 0.6, fill=HIGH, line=None)
        box(sl, bx + full * hi * 0.6, yy, full * wa * 0.6, rh * 0.6, fill=WATCH, line=None)

    # 5 테이블
    y0, y1 = SECTIONS["table"]
    label(sl, fx(L), fy(y0), 0.3 * W, 0.03 * H, "우선 점검 대상", size=7.5 * s, bold=True)
    box(sl, fx(0.55), fy(y0 - 0.003), 0.25 * W, 0.03 * H, fill="FFFFFF", line="9CA3AF",
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, text="시리얼·모델 검색", size=6 * s, color=SUB)
    box(sl, fx(0.82), fy(y0 - 0.003), 0.155 * W, 0.03 * H, fill="FFFFFF", line="9CA3AF",
        shape=MSO_SHAPE.ROUNDED_RECTANGLE, text="CSV 다운로드", size=6 * s, align=PP_ALIGN.CENTER)
    cols = [("제조사", 0.09), ("시리얼", 0.12), ("모델", 0.17), ("위험 점수", 0.11), ("등급", 0.08),
            ("연속", 0.06), ("주요 이상 원인", 0.21), ("권장 조치", 0.16)]
    data = [
        ("HGST", "8HJ2K4LH", "HUH721212ALN604", 0.9951, "고위험", "6", "smart_197 증가 +24", "즉시 교체·이관"),
        ("Toshiba", "X880A0D2F97G", "MG07ACA14TA", 0.9123, "고위험", "4", "smart_5 증가 +8, IF 높음", "즉시 교체·이관"),
        ("Toshiba", "Y1C0A07EF97G", "MG08ACA16TEY", 0.5410, "주의", "3", "IF 이상점수 높음", "백업·모니터링"),
        ("HGST", "2TG8RZ6D", "HUH721212ALE604", 0.9861, "주의", "1", "위험 점수 상승", "백업·모니터링"),
    ]
    rh = 0.032 * H
    ty = fy(y0 + 0.035)
    box(sl, fx(L), ty, inner * W, rh, fill="E5E7EB", line=None)
    x = fx(L)
    for n, w in cols:
        label(sl, x + 0.04, ty, w * inner * W, rh, n, size=6 * s, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        x += w * inner * W
    for r, row in enumerate(data):
        yy = ty + (r + 1) * rh
        if r == 0:
            box(sl, fx(L), yy, inner * W, rh, fill="DBEAFE", line=None)
        line(sl, fx(L), yy + rh, fx(R), yy + rh, color="E5E7EB", width=0.5)
        x = fx(L)
        for (n, w), v in zip(cols, row):
            cwid = w * inner * W
            if n == "위험 점수":
                box(sl, x + 0.04, yy + rh * 0.3, cwid * 0.45 * v, rh * 0.4, fill="93C5FD", line=None)
                label(sl, x + cwid * 0.5, yy, cwid * 0.5, rh, f"{v:.4f}", size=5.8 * s, anchor=MSO_ANCHOR.MIDDLE)
            elif n == "등급":
                c = HIGH if v == "고위험" else WATCH
                box(sl, x + 0.03, yy + rh * 0.15, cwid * 0.85, rh * 0.7, fill=c, line=None,
                    shape=MSO_SHAPE.ROUNDED_RECTANGLE, text=v, size=5.8 * s, bold=True, color="FFFFFF",
                    align=PP_ALIGN.CENTER, margin=0)
            else:
                label(sl, x + 0.04, yy, cwid - 0.04, rh, v, size=5.8 * s, anchor=MSO_ANCHOR.MIDDLE)
            x += cwid

    # 6 드릴다운
    y0, y1 = SECTIONS["drill"]
    ph = (y1 - y0) * H
    for x, t in ((lx, "8HJ2K4LH 위험 점수 추이 (30일)"), (rx, "SMART 5 · 187 · 197 · 198 추이")):
        box(sl, x, fy(y0), pw, ph, fill="FFFFFF", line=LINE)
        label(sl, x + 0.08, fy(y0 + 0.008), pw - 0.1, 0.03 * H, t, size=6.5 * s, bold=True)
    gt, gb = fy(y0 + 0.045), fy(y1 - 0.012)
    gh = gb - gt
    line(sl, lx + 0.12, gt + gh * 0.18, lx + pw - 0.1, gt + gh * 0.18, color=HIGH, width=0.9, dash=MSO_LINE_DASH_STYLE.DASH)
    line(sl, lx + 0.12, gt + gh * 0.38, lx + pw - 0.1, gt + gh * 0.38, color=WATCH, width=0.9, dash=MSO_LINE_DASH_STYLE.DASH)
    vals = [0.9, 0.88, 0.92, 0.85, 0.9, 0.86, 0.8, 0.82, 0.7, 0.62, 0.5, 0.42, 0.3, 0.2, 0.12, 0.08]
    step = (pw - 0.3) / (len(vals) - 1)
    polyline(sl, [(lx + 0.15 + i * step, gt + v * gh) for i, v in enumerate(vals)], color=NAVY, width=1.25)
    mw = (pw - 0.25) / 2
    mh = gh / 2 - 0.02
    shapes = [[0.9, 0.9, 0.85, 0.7, 0.5, 0.3], [0.9, 0.9, 0.9, 0.8, 0.8, 0.6], [0.9, 0.85, 0.6, 0.4, 0.2, 0.05], [0.9, 0.9, 0.9, 0.9, 0.7, 0.6]]
    for k, pts in enumerate(shapes):
        ox = rx + 0.1 + (k % 2) * (mw + 0.05)
        oy = gt + (k // 2) * (mh + 0.04)
        box(sl, ox, oy, mw, mh, fill=BG, line=None)
        st = (mw - 0.1) / (len(pts) - 1)
        polyline(sl, [(ox + 0.05 + i * st, oy + 0.03 + v * (mh - 0.06)) for i, v in enumerate(pts)], color=NAVY, width=1)

    # 강조와 번호
    for name, (a, b) in SECTIONS.items():
        if name in focus:
            box(sl, fx(0.01), fy(a - 0.006), 0.98 * W, (b - a + 0.012) * H, line=MARK, lw=2.25,
                shape=MSO_SHAPE.ROUNDED_RECTANGLE, dash=None)
        if not focus or name in focus:
            marker(sl, SECTION_NO[name], X - 0.16, fy(a) - 0.02)


WIRE = (0.55, 1.3, 7.3, 5.7)  # 상세 슬라이드의 와이어프레임 위치
RX, RW = 8.15, 4.78


def section_title(sl, n, text, y):
    marker(sl, n, RX, y)
    label(sl, RX + 0.38, y - 0.01, RW - 0.4, 0.3, text, size=13, bold=True, color=NAVY)


def notes(sl, y, items, size=9.5, h=2.0):
    lines = [(("• ", True, MARK), (t, False, TEXT)) for t in items]
    label(sl, RX, y, RW, h, lines, size=size, spacing=4)


# ================================================================ 1 표지
sl = prs.slides.add_slide(BLANK)
page_no[0] += 1
box(sl, 0, 0, 13.333, 7.5, fill=NAVY, line=None)
box(sl, 0.8, 2.0, 0.08, 2.2, fill=WATCH, line=None)
label(sl, 1.1, 1.95, 11, 0.5, "현대 AI 인사이트 캠퍼스 1차 프로젝트 · 4조", size=14, color="CBD5E1")
label(sl, 1.1, 2.45, 11, 1.0, "HDD 이상 탐지 실무 관제 대시보드", size=36, bold=True, color="FFFFFF")
label(sl, 1.1, 3.35, 11, 0.6, "화면기획서", size=24, color="FFFFFF")
label(sl, 1.1, 4.0, 11, 0.4, "SMART 데이터 기반 HDD 고장 예측 · Backblaze 2025 Q2 ~ 2026 Q3", size=13, color="CBD5E1")
label(sl, 1.1, 6.3, 11, 0.4, f"{VERSION}  ·  {DATE}  ·  마감 2026-12-23 12:00 / 발표 13:10", size=11, color="CBD5E1")

# ================================================================ 2 개요
sl = new_slide("1. 개요", "누가, 왜, 무엇을 보는 화면인가")
blocks = [
    ("목적", ["운영자가 열자마자 \"오늘 어떤 디스크를 먼저 점검·교체해야 하는지\" 한눈에 보는 단일 페이지 관제 화면",
             "연구·시뮬레이션·업로드 탭은 만들지 않는다"]),
    ("사용자", ["데이터센터·인프라 운영자 (수만 ~ 십만 대 HDD 관리)", "모델 내부를 몰라도 등급과 권장 조치만 보고 행동할 수 있어야 한다"]),
    ("핵심 질문", ["지금 위험한 디스크는 몇 대인가?  →  KPI 카드",
                 "경보가 늘고 있나, 어디에 몰려 있나?  →  현황 차트",
                 "무엇부터, 왜 점검하나?  →  우선 점검 테이블 · 드릴다운"]),
    ("지표 원칙", ["Accuracy는 쓰지 않는다 (정상 99.8%+ 극심한 불균형)",
                 "고위험·주의 대수, Drive Recall, Drive Precision, FA/1k, 평균 사전 감지 일수(Lead Time)"]),
    ("기술 스택", ["Python 3.11+, Streamlit (layout=\"wide\"), Plotly, Pandas",
                 "streamlit run ops_dashboard/app.py 한 줄로 실행 · 기존 다중 페이지 앱과 분리된 별도 폴더"]),
]
y = 1.35
for head, items in blocks:
    box(sl, 0.55, y, 1.9, 0.95, fill=NAVY, line=None, text=head, size=13, bold=True, color="FFFFFF",
        align=PP_ALIGN.CENTER)
    box(sl, 2.45, y, 10.45, 0.95, fill=BG, line=None,
        text=[(("• ", True, MARK), (t, False, TEXT)) for t in items], size=11, margin=0.2)
    y += 1.12

# ================================================================ 3 정보 구조
sl = new_slide("2. 정보 구조와 데이터 흐름", "단일 페이지, 위에서 아래로 읽는 순서 = 운영자의 판단 순서")
flow = [("1", "상태 표시", "데이터 출처 · 기준"), ("2", "필터 바", "범위 좁히기"), ("3", "KPI 카드", "몇 대가 위험한가"),
        ("4", "현황 차트", "추세와 분포"), ("5", "우선 점검 테이블", "무엇부터 점검하나"), ("6", "상세 드릴다운", "왜 위험한가")]
x = 0.55
for n, t, d in flow:
    box(sl, x, 1.5, 1.95, 1.1, fill="FFFFFF", line=NAVY, lw=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        text=[t, d], size=11, bold=False, align=PP_ALIGN.CENTER)
    marker(sl, n, x - 0.1, 1.38)
    if n != "6":
        label(sl, x + 1.97, 1.85, 0.2, 0.4, "›", size=20, bold=True, color=SUB, align=PP_ALIGN.CENTER)
    x += 2.1
label(sl, 0.55, 2.85, 12, 0.35, "데이터 흐름", size=13, bold=True, color=NAVY)
fl = [("팀원 모델 예측 결과", "디스크-일별 risk_score\n(제조사별 노트북 산출물)", BG),
      ("build_ui_data.py", "임계값 이상 디스크만 추리고\n전체 대수는 집계", BG),
      ("data/scores.parquet\ndata/fleet_counts.parquet", "수~수십 MB 서빙 파일", BG),
      ("대시보드 app.py", "읽을 때 티어·연속일수 계산\n@st.cache_data", "DBEAFE")]
x = 0.55
for i, (t, d, f) in enumerate(fl):
    box(sl, x, 3.3, 2.75, 1.15, fill=f, line=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        text=[((t, True, TEXT),), ((d, False, SUB),)], size=10.5, align=PP_ALIGN.CENTER)
    if i < 3:
        label(sl, x + 2.78, 3.62, 0.35, 0.5, "→", size=20, bold=True, color=SUB, align=PP_ALIGN.CENTER)
    x += 3.15
box(sl, 9.95, 4.85, 2.75, 1.0, fill="FFF7ED", line=WATCH, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    text=[(("config/models.json", True, TEXT),), (("임계값 · 모델명 · 검증 성능", False, SUB),)], size=10.5,
    align=PP_ALIGN.CENTER)
line(sl, 11.32, 4.85, 11.32, 4.47, color=WATCH, width=1.5)
label(sl, 0.55, 4.85, 9.1, 2.0, [
    (("모델이 바뀌어도 화면 코드는 그대로", True, NAVY),),
    (("• ", True, MARK), ("임계값·모델 이름·검증 수치는 models.json에만 있다 → 숫자만 고치고 새로고침", False, TEXT)),
    (("• ", True, MARK), ("예측 결과가 바뀌면 build_ui_data.py를 한 번 다시 실행", False, TEXT)),
    (("• ", True, MARK), ("실제 결과가 오기 전에는 같은 스키마의 샘플 데이터로 구동 (화면에 \"샘플 데이터\" 표시)", False, TEXT)),
], size=11, spacing=5)

# ================================================================ 4 전체 레이아웃
sl = new_slide("3. 전체 화면 레이아웃", "첫 화면 = 제조사 '전체', 기준일 = 데이터 마지막 날")
wire(sl, *WIRE)
rows = [["번호", "영역", "설명"],
        ["1", "상태 표시", "데이터 출처(샘플/실제), 모델 기준일, 평가 대기 제조사 안내"],
        ["2", "필터 바", "제조사 · 경보 티어 · 연속 경보 · 기준일. 바꾸면 아래 전부 갱신"],
        ["3", "KPI 카드", "모니터링 대수 · 고위험 · 주의 · 오경보율과 사전 감지"],
        ["4", "현황 차트", "일별 경보 추이 / 제조사·모델별 분포"],
        ["5", "우선 점검 테이블", "오늘 점검할 디스크 목록 (정렬·검색·CSV)"],
        ["6", "상세 드릴다운", "선택 디스크의 30일 위험 점수 · SMART 추이"]]
table(sl, RX, 1.3, RW, rows, [0.5, 1.25, 3.03], size=9.5, row_h=0.5)
notes(sl, 5.0, ["사이드바 없이 한 페이지, 위→아래 스크롤", "화면 폭 전체 사용 (layout=\"wide\")",
                "수치는 모두 예시. 실제 값은 데이터와 models.json에서 나온다"], h=1.8)

# ================================================================ 5 상태 + 필터
sl = new_slide("4. 상태 표시 · 필터 바", "보고 있는 데이터가 무엇인지 먼저 알리고, 범위를 좁힌다")
wire(sl, *WIRE, focus=("status", "filter"))
section_title(sl, 1, "상태 표시", 1.3)
notes(sl, 1.65, ["\"샘플 데이터\" 주황 배지: 실제 예측 결과 연결 전. 연결 후 \"실제 예측 결과 · 2026 Q3\"로 바뀜",
                 "모델 기준일: models.json의 as_of",
                 "결과가 없는 제조사는 \"평가 진행 중 (집계 제외)\"로 안내"], size=9, h=1.2)
section_title(sl, 2, "필터 바", 2.95)
rows = [["항목", "선택지", "기본값", "적용 범위"],
        ["제조사", "전체 / HGST / Toshiba\n(WD는 결과 나오면 자동 추가)", "전체", "전체"],
        ["경보 티어", "전체 / 2티어 고위험 / 1티어 주의", "전체", "차트 · 테이블"],
        ["연속 경보", "1일 / 2일 / 3일 이상", "1일 이상", "KPI · 차트 · 테이블"],
        ["기준일", "테스트 기간 안의 날짜", "마지막 날", "전체"]]
table(sl, RX, 3.3, RW, rows, [0.85, 1.95, 0.8, 1.18], size=8.5, row_h=0.46)
notes(sl, 5.7, ["제조사가 '전체'여도 판정은 제조사별 임계값으로 하고 대수만 합친다",
                "기준일을 옮기면 그날 운영자가 봤을 화면을 재현 (발표 시연용)"], size=9, h=1.2)

# ================================================================ 6 KPI
sl = new_slide("5. KPI 카드", "4장의 카드로 \"지금 몇 대가 위험한가\"에 답한다")
wire(sl, *WIRE, focus=("kpi",))
section_title(sl, 3, "KPI 카드", 1.3)
rows = [["카드", "큰 숫자", "보조 문구"],
        ["모니터링 디스크", "기준일 데이터가 들어온 디스크 수\n(평가 대기 제조사 제외)", "집계 제조사 이름"],
        [("2티어 고위험", HIGH), "점수 ≥ 2티어 임계값 대수", "즉시 교체·데이터 이관 권장"],
        [("1티어 주의", WATCH), "1티어 ≤ 점수 < 2티어 대수", "백업·집중 모니터링 권장"],
        ["오경보율 · 사전 감지", "고위험 기준 FA/1k", "주의 기준 FA/1k · 평균 Lead Time"]]
table(sl, RX, 1.68, RW, rows, [1.35, 1.9, 1.53], size=8.5, row_h=0.55)
notes(sl, 4.6, ["고위험·주의 대수에는 연속 경보 필터가 적용된다",
                "오경보율·사전 감지는 models.json의 2026 Q3 검증값. 운영 중엔 정답이 없으므로 출처를 카드에 표기",
                "'전체'일 때는 제조사별 값을 디스크 수로 가중 평균. 값이 없는 제조사는 그 지표에서만 제외(\"—\" 표시)",
                "▸ 펼치면 제조사별 Drive Recall · Drive Precision · Row Precision · FA/1k · Lead Time · PR-AUC 표",
                "Accuracy는 어디에도 표시하지 않는다"], size=9, h=2.4)

# ================================================================ 7 차트
sl = new_slide("6. 현황 차트", "경보가 늘고 있는지, 어디에 몰려 있는지")
wire(sl, *WIRE, focus=("chart",), variant="maker")
section_title(sl, 4, "현황 차트 (좌우 2개)", 1.3)
rows = [["", "왼쪽: 일별 경보 추이", "오른쪽: 경보 분포"],
        ["형태", "누적 막대 (고위험 빨강 + 주의 주황)", "가로 누적 막대"],
        ["기간·기준", "기준일 포함 최근 30일", "기준일 하루"],
        ["제조사 '전체'", "전 제조사 합산", "제조사별"],
        ["특정 제조사", "그 제조사만", "모델별 상위 10개\n(왼쪽 그림)"],
        ["필터", "티어 · 연속 경보 적용", "티어 · 연속 경보 적용"]]
table(sl, RX, 1.68, RW, rows, [1.15, 1.85, 1.78], size=8.5, row_h=0.46)
notes(sl, 4.7, ["막대에 마우스를 올리면 날짜와 티어별 대수 표시",
                "경보가 없는 날도 0으로 표시해 추세가 끊기지 않게 한다",
                "색은 화면 전체에서 고위험 빨강 · 주의 주황 · 정상 초록으로 통일"], size=9, h=1.6)

# ================================================================ 8 테이블
sl = new_slide("7. 우선 점검 대상 테이블", "\"무엇부터 점검하나\" — 등급 → 연속 경보 일수 → 위험 점수 순")
wire(sl, *WIRE, focus=("table",))
section_title(sl, 5, "우선 점검 테이블", 1.3)
rows = [["컬럼", "내용"],
        ["제조사 · 시리얼 · 모델", "manufacturer, serial_number, model"],
        ["위험 점수", "0~1, 막대 + 소수 4자리"],
        ["등급", "배지: 고위험(빨강) / 주의(주황)"],
        ["연속 경보(일)", "기준일까지 끊김 없이 주의 이상인 일수"],
        ["주요 이상 원인", "모델이 준 원인이 있으면 그대로.\n없으면 규칙: 최근 7일 SMART 증가,\nIF 이상점수 ≥ 0.6 (최대 2개)"],
        ["권장 조치", "고위험: 즉시 교체·데이터 이관\n주의: 백업 확인·집중 모니터링"]]
table(sl, RX, 1.68, RW, rows, [1.55, 3.23], size=8.5, row_h=0.42)
notes(sl, 5.15, ["검색: 시리얼·모델 부분 일치 · 헤더 클릭으로 정렬 변경",
                 "CSV 다운로드: 지금 보이는 목록 그대로 (엑셀에서 한글 안 깨지게 저장)",
                 "행을 클릭하면 아래 상세 드릴다운이 그 디스크로 바뀐다"], size=9, h=1.5)

# ================================================================ 9 드릴다운
sl = new_slide("8. 상세 드릴다운", "\"왜 위험한가\" — 선택한 디스크 1대의 최근 30일")
wire(sl, *WIRE, focus=("drill",))
section_title(sl, 6, "상세 드릴다운 (좌우 2개)", 1.3)
rows = [["", "내용"],
        ["제목", "제조사 · 시리얼 · 모델 · 현재 등급"],
        ["왼쪽", "위험 점수 추이 (선)\n1티어 임계선 주황 점선 · 2티어 임계선 빨강 점선\n점 색 = 그날 등급"],
        ["오른쪽", "SMART 5 · 187 · 197 · 198 raw 추이\n2×2 작은 차트"],
        ["기본 선택", "테이블 1순위 디스크 (아무것도 안 눌러도 표시)"]]
table(sl, RX, 1.68, RW, rows, [1.1, 3.68], size=8.5, row_h=0.55)
notes(sl, 4.7, ["임계선은 그 디스크 제조사의 값으로 그린다",
                "점수가 임계선을 언제 넘었는지 = 사전 감지 시점을 바로 보여 준다",
                "SMART 값이 같이 오르면 운영자가 모델 판단을 납득할 수 있다"], size=9, h=1.6)

# ================================================================ 10 판정 규칙
sl = new_slide("9. 판정 규칙", "등급은 제조사별로 Q2 검증에서 고정한 임계값으로 매긴다")
rows = [["제조사", "선정 모델", "1티어 (주의)", "2티어 (고위험)", "상태"],
        ["HGST", "Ens_B2_Blend90_10\n(XGB+HGB 90% + IF 10%)", "0.9845", "0.9883", ("반영", NORMAL)],
        ["Toshiba", "Ens_A3_Prob2\n(XGB+HGB)", "0.3306", "0.6909", ("반영", NORMAL)],
        ["Western Digital", "—", "—", "—", ("평가 진행 중", WATCH)]]
table(sl, 0.55, 1.4, 7.6, rows, [1.5, 2.6, 1.15, 1.25, 1.1], size=10.5, row_h=0.62)
label(sl, 0.55, 4.0, 7.6, 0.3, "현재 config/models.json 기준 (2026-12-21). 팀원 추가 학습에 따라 바뀐다.", size=9, color=SUB)
rows = [["제조사", "1티어 Drive Recall", "1티어 FA/1k", "2티어 Drive Recall", "2티어 FA/1k"],
        ["HGST", "89.94%", "12.95", "86.16%", "9.29"],
        ["Toshiba", "87.11%", "125.91", "71.88%", "26.05"]]
table(sl, 0.55, 4.5, 7.6, rows, [1.5, 1.6, 1.3, 1.7, 1.5], size=10, row_h=0.45)
label(sl, 0.55, 6.0, 7.6, 0.6, "2026 Q3 전체 자연비율 테스트 결과", size=9, color=SUB)
box(sl, 8.55, 1.4, 4.35, 5.3, fill=BG, line=None, margin=0.25, anchor=MSO_ANCHOR.TOP, size=10.5, spacing=7, text=[
    (("등급", True, NAVY),),
    (("• ", True, MARK), ("점수 ≥ 2티어 → ", False, TEXT), ("고위험", True, HIGH)),
    (("• ", True, MARK), ("1티어 ≤ 점수 < 2티어 → ", False, TEXT), ("주의", True, WATCH)),
    (("• ", True, MARK), ("그 외 → ", False, TEXT), ("정상", True, NORMAL)),
    (("연속 경보 일수", True, NAVY),),
    (("• ", True, MARK), ("기준일까지 끊김 없이 주의 이상이었던 날 수", False, TEXT)),
    (("• ", True, MARK), ("하루라도 정상이면 0부터 다시 센다", False, TEXT)),
    (("전체 보기", True, NAVY),),
    (("• ", True, MARK), ("제조사마다 자기 임계값으로 판정한 뒤 대수만 합친다", False, TEXT)),
    (("임계값 고정 원칙", True, NAVY),),
    (("• ", True, MARK), ("1단계(2025 Q2~2026 Q1 학습 → Q2 검증)에서 정하고, 2단계 테스트(Q3)에 그대로 적용", False, TEXT)),
])

# ================================================================ 11 데이터 명세
sl = new_slide("10. 데이터 명세", "대시보드가 읽는 파일 3개")
rows = [["컬럼", "타입", "필수", "설명"],
        ["date", "날짜", "O", "하루 단위"],
        ["manufacturer", "문자", "O", "models.json의 이름과 같게"],
        ["serial_number · model", "문자", "O", ""],
        ["risk_score", "0~1 실수", "O", "선정 모델 최종 점수"],
        ["smart_5/187/197/198_raw", "실수", "O", "드릴다운용"],
        ["iforest_score", "실수", "선택", "원인 규칙용"],
        ["top_reason", "문자", "선택", "모델이 뽑은 원인"],
        ["failure", "0/1", "선택", "테스트 정답 (검증 비교용)"]]
label(sl, 0.55, 1.3, 6.5, 0.3, "data/scores.parquet — 디스크-일 1행", size=12, bold=True, color=NAVY)
table(sl, 0.55, 1.68, 6.5, rows, [2.2, 1.0, 0.6, 2.7], size=9, row_h=0.38)
label(sl, 7.4, 1.3, 5.5, 0.3, "data/fleet_counts.parquet — 전체 대수", size=12, bold=True, color=NAVY)
rows = [["컬럼", "설명"], ["date · manufacturer · model", "날짜 · 제조사 · 모델"], ["n_drives", "그날 데이터가 들어온 디스크 수"]]
table(sl, 7.4, 1.68, 5.5, rows, [2.4, 3.1], size=9, row_h=0.38)
label(sl, 7.4, 3.0, 5.5, 0.3, "config/models.json — 바뀌는 값", size=12, bold=True, color=NAVY)
rows = [["필드", "설명"], ["status", "ready(반영) / pending(평가 진행 중)"], ["model_name · commit", "선정 모델과 결과 커밋"],
        ["tier1 · tier2", "주의 · 고위험 임계값"], ["metrics", "티어별 Drive Recall · Precision ·\nRow Precision · FA/1k · Lead Time"]]
table(sl, 7.4, 3.38, 5.5, rows, [2.0, 3.5], size=9, row_h=0.4)
label(sl, 0.55, 5.35, 12.3, 1.5, [
    (("용량 줄이기", True, NAVY),),
    (("• ", True, MARK), ("Q3 원본 2,200만 행은 그대로 못 쓴다 → 한 번이라도 1티어 이상이 된 디스크의 일별 행만 남기고, 나머지는 대수만 집계", False, TEXT)),
    (("• ", True, MARK), ("임계값을 낮추면 새로 걸리는 디스크가 빠져 있을 수 있으므로 build_ui_data.py를 다시 실행 (올리는 건 그대로 된다)", False, TEXT)),
], size=10, spacing=4)

# ================================================================ 12 디자인
sl = new_slide("11. 디자인 가이드", "엔터프라이즈 인프라 관제 톤")
chips = [(HIGH, "고위험", "2티어 배지 · 카드 · 막대 · 2티어 임계선"), (WATCH, "주의", "1티어 배지 · 카드 · 막대 · 1티어 임계선"),
         (NORMAL, "정상", "정상 상태 · 반영 완료 표시"), (NAVY, "기본 강조", "제목 · 선 그래프"), (SUB, "보조 글자", "설명 · 출처 · 단위")]
y = 1.4
for c, n, d in chips:
    box(sl, 0.55, y, 0.9, 0.6, fill=c, line=None)
    label(sl, 1.65, y + 0.02, 2.0, 0.3, n, size=12, bold=True)
    label(sl, 1.65, y + 0.3, 2.0, 0.3, f"#{c}", size=9, color=SUB)
    label(sl, 3.5, y + 0.15, 3.2, 0.3, d, size=10)
    y += 0.85
box(sl, 7.2, 1.4, 5.7, 4.25, fill=BG, line=None, margin=0.25, anchor=MSO_ANCHOR.TOP, size=10.5, spacing=6, text=[
    (("원칙", True, NAVY),),
    (("• ", True, MARK), ("한국어 UI, 이모지·과한 장식·그라데이션 없음", False, TEXT)),
    (("• ", True, MARK), ("고위험/주의/정상 색은 화면 전체에서 같은 의미로만 쓴다", False, TEXT)),
    (("• ", True, MARK), ("색만으로 구분하지 않고 배지에 글자(고위험·주의)를 함께 쓴다", False, TEXT)),
    (("숫자 표기", True, NAVY),),
    (("• ", True, MARK), ("대수: 천 단위 쉼표 (162,288대)", False, TEXT)),
    (("• ", True, MARK), ("위험 점수: 소수 4자리 (HGST 임계값이 0.98대에 몰려 있음)", False, TEXT)),
    (("• ", True, MARK), ("비율: % 소수 1자리 · FA/1k: 소수 2자리", False, TEXT)),
    (("• ", True, MARK), ("값이 없으면 \"—\"", False, TEXT)),
])

# ================================================================ 13 운영·일정
sl = new_slide("12. 변경 절차와 일정", "팀원 학습 결과가 바뀔 때 할 일")
rows = [["바뀐 것", "할 일", "코드 수정"],
        ["임계값 · 선정 모델 · 검증 수치", "config/models.json 숫자 수정 → 브라우저 새로고침", ("없음", NORMAL)],
        ["예측 점수 (모델 재학습)", "build_ui_data.py 실행 → 서빙 파일 교체", ("없음", NORMAL)],
        ["WD 결과 완료", "models.json에 status: ready와 값 입력 + 예측 파일 변환", ("없음", NORMAL)],
        ["화면 구성 변경", "app.py / dashboard 모듈 수정", ("있음", WATCH)]]
table(sl, 0.55, 1.4, 12.3, rows, [3.2, 7.5, 1.6], size=10.5, row_h=0.5)
rows = [["일정", "할 일"],
        ["12/21 (월)", "화면기획 확정 · 서빙 파일 형식 팀 공유"],
        ["12/22 (화) 오전", "샘플 데이터로 6개 영역 완성 + 판정 로직 테스트"],
        ["12/22 (화) 오후", "HGST · Toshiba 실제 예측 결과 연결"],
        ["12/22 (화) 밤", "WD 결과 나오면 추가, 안 나오면 \"평가 진행 중\"으로 발표"],
        ["12/23 (수) 오전", "발표 시연 점검 — 기준일을 옮겨 고장 전 경보 사례 시연 · 12:00 마감"]]
table(sl, 0.55, 4.25, 12.3, rows, [2.4, 9.9], size=10.5, row_h=0.42)

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
