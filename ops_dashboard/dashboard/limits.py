"""화면용 컬럼별 임계값 이탈: '어떤 컬럼이, 몇 개가 임계를 벗어났는지'.

실시간 모드는 수집 서버가 15초 보고마다 계산해 둔 칸(outside_n, outside_cols, limits_json)을 그대로 쓴다.
파일(시연) 모드나 예전 서버처럼 그 칸이 없으면 행에 있는 SMART 값으로 여기서 계산한다.
경계 정의: scoring/column_limits.json (HGST는 IQR 경계 14개, 그 밖의 HDD·NVMe는 공통 운영 기준).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))

from scoring import column_limits as CL  # noqa: E402

COLUMNS = ("outside_n", "outside_cols", "limits_json")
INSIDE_TEXT = "범위 내"


def _row_record(row: pd.Series) -> dict:
    record = {k: (None if pd.isna(v) else v) for k, v in row.items()
              if isinstance(k, str) and k.startswith(("smart_", "nvme_")) and not isinstance(v, (list, dict))}
    if str(row.get("kind", "")).lower() == "nvme":
        record["protocol"] = "nvme"
    return record


def _local(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """행에 있는 값으로 (이탈 수, 이탈 컬럼 이름) 계산. 제조사별·컬럼별 벡터 비교라 수만 대도 빠르다."""
    n = pd.Series(0, index=frame.index, dtype=int)
    names = pd.Series("", index=frame.index, dtype=object)
    nvme = frame["kind"].astype(str).str.lower().eq("nvme") if "kind" in frame.columns else \
        pd.Series(False, index=frame.index)
    makers = frame["manufacturer"].astype(str) if "manufacturer" in frame.columns else \
        pd.Series("", index=frame.index)
    for (maker, is_nvme), idx in frame.groupby([makers, nvme]).groups.items():
        limits, _ = CL.limits_for(maker, bool(is_nvme))
        for col, (low, high) in limits.items():
            if col not in frame.columns:
                continue
            v = pd.to_numeric(frame.loc[idx, col], errors="coerce")
            out = pd.Series(False, index=idx)
            if high is not None:
                out |= v > high
            if low is not None:
                out |= v < low
            hit = out[out].index
            n.loc[hit] += 1
            tag = CL.LABELS.get(col, col)
            names.loc[hit] = [f"{x} · {tag}" if x else tag for x in names.loc[hit]]
    return n, names


def add_limits(frame: pd.DataFrame) -> pd.DataFrame:
    """outside_n·outside_cols·limits_json 칸을 채운 새 DataFrame. 서버가 계산한 값이 있는 행은 그대로 둔다."""
    out = frame.copy()
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = None
    missing = out["limits_json"].isna() | (out["limits_json"].astype(str) == "")
    if missing.any():
        n, names = _local(out.loc[missing])
        out.loc[missing, "outside_n"] = n
        out.loc[missing, "outside_cols"] = names
    out["outside_n"] = pd.to_numeric(out["outside_n"], errors="coerce").fillna(0).astype(int)
    out["outside_cols"] = out["outside_cols"].fillna("").astype(str)
    return out


def row_checks_json(row: pd.Series) -> str:
    """상세 창용 컬럼별 검사 결과(JSON). 서버 값이 없으면 그 행의 값으로 계산."""
    stored = row.get("limits_json")
    if isinstance(stored, str) and stored:
        return stored
    return CL.summary(CL.check(_row_record(row), str(row.get("manufacturer", ""))))["limits_json"]


def label(n: int) -> str:
    """칸·표에 쓰는 짧은 문구: 'SMART 3개 이탈' / '범위 내'."""
    return f"SMART {n}개 이탈" if n > 0 else INSIDE_TEXT


def detail_table(limits_json: str | None) -> pd.DataFrame:
    """상세 창 표: 항목·현재 값·하한·상한·판정. 이탈 항목을 먼저."""
    try:
        items = json.loads(limits_json or "[]")
    except (TypeError, ValueError):
        items = []
    if not items:
        return pd.DataFrame(columns=["항목", "현재 값", "하한", "상한", "판정"])
    df = pd.DataFrame(items)
    order = {CL.OVER: 0, CL.UNDER: 0, CL.INSIDE: 1}
    df = df.assign(_o=df["status"].map(order).fillna(2)).sort_values("_o", kind="stable")
    num = {c: pd.to_numeric(df[c], errors="coerce").fillna(0.0) for c in ("value", "low", "high")}   # 값 없음 → 0
    return pd.DataFrame({"항목": df["label"], "현재 값": num["value"], "하한": num["low"],
                         "상한": num["high"], "판정": df["status"]}).reset_index(drop=True)


def source_text(manufacturer: str, nvme: bool = False) -> str:
    return CL.limits_for(manufacturer, nvme)[1]
