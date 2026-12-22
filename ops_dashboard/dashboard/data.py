"""데이터 로드와 판정 계산.

임계값, 모델 이름, 검증 성능 같은 바뀌는 값은 모두 config/models.json에서 읽는다.
티어(고위험/주의)와 연속 경보 일수는 읽을 때 계산하므로, 임계값만 바꿔도 화면 전체가 바뀐다.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "models.json"
DATA_DIR = ROOT / "data"
SCORES_PATH = DATA_DIR / "scores.parquet"
FLEET_PATH = DATA_DIR / "fleet_counts.parquet"
META_PATH = DATA_DIR / "meta.json"

SMART_COLS = ["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]
SMART_LABELS = {
    "smart_5_raw": "smart_5 (재할당 섹터)",
    "smart_187_raw": "smart_187 (정정 불가 오류)",
    "smart_197_raw": "smart_197 (대기 섹터)",
    "smart_198_raw": "smart_198 (오프라인 정정 불가)",
}
REQUIRED_SCORE_COLS = ["date", "manufacturer", "serial_number", "model", "risk_score", *SMART_COLS]
REQUIRED_FLEET_COLS = ["date", "manufacturer", "model", "n_drives"]

TIER_HIGH, TIER_WATCH, TIER_NONE = 2, 1, 0
TIER_LABEL = {TIER_HIGH: "고위험", TIER_WATCH: "주의", TIER_NONE: "정상"}
ACTION = {TIER_HIGH: "즉시 교체·데이터 이관", TIER_WATCH: "백업 확인·집중 모니터링"}

ALL = "전체"
TIER_FILTERS = {ALL: (TIER_WATCH, TIER_HIGH), "2티어 고위험": (TIER_HIGH,), "1티어 주의": (TIER_WATCH,)}

# 주요 이상 원인 규칙의 기본값. models.json의 "reason_rules"로 덮어쓸 수 있다.
DEFAULT_REASON_RULES = {"lookback_days": 7, "iforest_high": 0.6, "max_reasons": 2}
# 원인 표시 우선순위 (SMART 197이 가장 강한 전조라 먼저)
REASON_ORDER = ["smart_197_raw", "smart_5_raw", "smart_187_raw", "smart_198_raw"]


# ---------------------------------------------------------------- 설정

def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    for name, cfg in ready_makers(config).items():
        if not (0 <= cfg["tier1"] <= cfg["tier2"] <= 1):
            raise ValueError(f"{name}: tier1 <= tier2 이고 둘 다 0~1이어야 합니다 (tier1={cfg['tier1']}, tier2={cfg['tier2']})")
    return config


def ready_makers(config: dict) -> dict[str, dict]:
    return {m: c for m, c in config["manufacturers"].items() if c.get("status") == "ready"}


def pending_makers(config: dict) -> dict[str, dict]:
    return {m: c for m, c in config["manufacturers"].items() if c.get("status") != "ready"}


def reason_rules(config: dict) -> dict:
    return {**DEFAULT_REASON_RULES, **config.get("reason_rules", {})}


def thresholds(config: dict) -> dict[str, tuple[float, float]]:
    return {m: (c["tier1"], c["tier2"]) for m, c in ready_makers(config).items()}


# ---------------------------------------------------------------- 파일

def load_meta(path: Path = META_PATH) -> dict:
    if not path.exists():
        return {"source": "unknown"}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _check_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name}에 필요한 컬럼이 없습니다: {missing}")


def load_scores(path: Path = SCORES_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    _check_columns(df, REQUIRED_SCORE_COLS, path.name)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("manufacturer", "serial_number", "model"):
        df[col] = df[col].astype(str)
    return df


def load_fleet(path: Path = FLEET_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    _check_columns(df, REQUIRED_FLEET_COLS, path.name)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["manufacturer"] = df["manufacturer"].astype(str)
    df["model"] = df["model"].astype(str)
    return df


def _has_data(data_dir: Path) -> bool:
    return (data_dir / SCORES_PATH.name).exists() and (data_dir / FLEET_PATH.name).exists()


def ensure_data(config: dict, data_dir: Path = DATA_DIR) -> Path:
    """서빙 파일이 있는 폴더를 돌려준다. 없으면 같은 스키마의 시연용 샘플(30대, 0.1초)을 만든다.

    data_dir에 쓸 수 없으면(읽기 전용 배포 환경 등) 임시 폴더에 샘플을 만들어 그 폴더를 돌려준다.
    """
    if _has_data(data_dir):
        return data_dir
    from dashboard.sample import generate_demo as generate

    try:
        generate(config, data_dir)
        return data_dir
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "ops_dashboard_data"
        if not _has_data(fallback):
            generate(config, fallback)
        return fallback


# ---------------------------------------------------------------- 판정

def assign_tiers(scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    """제조사별 임계값으로 티어를 매기고, 디스크별 연속 경보 일수(streak)를 계산한다.

    결과가 없는(pending) 제조사 행은 판정할 수 없으므로 뺀다.
    """
    thr = thresholds(config)
    df = scores[scores["manufacturer"].isin(thr)].copy()
    df["tier1_thr"] = df["manufacturer"].map({m: t[0] for m, t in thr.items()}).astype(float)
    df["tier2_thr"] = df["manufacturer"].map({m: t[1] for m, t in thr.items()}).astype(float)
    score = df["risk_score"].to_numpy(dtype=float)
    df["tier"] = np.where(
        score >= df["tier2_thr"].to_numpy(), TIER_HIGH,
        np.where(score >= df["tier1_thr"].to_numpy(), TIER_WATCH, TIER_NONE),
    ).astype("int8")

    df = df.sort_values(["manufacturer", "serial_number", "date"], kind="stable").reset_index(drop=True)
    df["drive_key"] = df["manufacturer"] + "|" + df["serial_number"]
    alert = (df["tier"] > TIER_NONE).astype("int32")
    prev = alert.groupby(df["drive_key"]).shift(fill_value=-1)
    block = (alert != prev).cumsum()
    df["streak"] = alert.groupby(block).cumsum().astype("int32")
    return df


def _filter(df: pd.DataFrame, maker: str, tier_filter: str, min_streak: int) -> pd.DataFrame:
    mask = df["tier"].isin(TIER_FILTERS[tier_filter]) & (df["streak"] >= min_streak)
    if maker != ALL:
        mask &= df["manufacturer"] == maker
    return df[mask]


def alerts_on(tiered: pd.DataFrame, ref_date, maker: str = ALL, tier_filter: str = ALL, min_streak: int = 1) -> pd.DataFrame:
    """기준일에 경보 상태인 디스크."""
    day = tiered[tiered["date"] == pd.Timestamp(ref_date)]
    return _filter(day, maker, tier_filter, min_streak)


def daily_alert_counts(tiered: pd.DataFrame, ref_date, days: int = 30, maker: str = ALL,
                       tier_filter: str = ALL, min_streak: int = 1) -> pd.DataFrame:
    """기준일까지 최근 N일의 일별·티어별 경보 대수. 경보가 없는 날도 0으로 채운다."""
    end = pd.Timestamp(ref_date)
    start = end - pd.Timedelta(days=days - 1)
    window = tiered[(tiered["date"] >= start) & (tiered["date"] <= end)]
    hits = _filter(window, maker, tier_filter, min_streak)
    counts = hits.groupby(["date", "tier"]).size().rename("count")
    tiers = list(TIER_FILTERS[tier_filter])
    full = pd.MultiIndex.from_product([pd.date_range(start, end), tiers], names=["date", "tier"])
    return counts.reindex(full, fill_value=0).reset_index()


def fleet_total(fleet: pd.DataFrame, ref_date, makers: list[str]) -> int:
    """기준일에 모니터링 중인 디스크 수. 기준일 데이터가 없으면 그 이전 마지막 날짜를 쓴다."""
    sub = fleet[fleet["manufacturer"].isin(makers) & (fleet["date"] <= pd.Timestamp(ref_date))]
    if sub.empty:
        return 0
    latest = sub.groupby("manufacturer")["date"].transform("max")
    return int(sub.loc[sub["date"] == latest, "n_drives"].sum())


def fleet_by_maker(fleet: pd.DataFrame, ref_date, makers: list[str]) -> dict[str, int]:
    return {m: fleet_total(fleet, ref_date, [m]) for m in makers}


def kpi_metrics(config: dict, weights: dict[str, int]) -> dict[str, dict[str, float | None]]:
    """검증 성능을 디스크 수로 가중 평균한다. 값이 없는(null) 제조사는 그 지표에서만 뺀다."""
    makers = ready_makers(config)
    out: dict[str, dict[str, float | None]] = {}
    for tier in ("tier1", "tier2"):
        keys: set[str] = set()
        for m in weights:
            keys |= set(makers[m].get("metrics", {}).get(tier, {}))
        out[tier] = {}
        for key in sorted(keys):
            vals = [(makers[m]["metrics"][tier].get(key), w) for m, w in weights.items()
                    if w > 0 and makers[m].get("metrics", {}).get(tier, {}).get(key) is not None]
            total_w = sum(w for _, w in vals)
            out[tier][key] = sum(v * w for v, w in vals) / total_w if total_w else None
    return out


# ---------------------------------------------------------------- 원인·테이블

def add_reasons(alerts: pd.DataFrame, tiered: pd.DataFrame, ref_date, rules: dict) -> pd.DataFrame:
    """주요 이상 원인을 붙인다. 모델이 준 top_reason이 있으면 그대로 쓰고, 없으면 규칙으로 만든다.

    규칙: 최근 lookback_days 동안 SMART 값이 늘었으면 "smart_197 증가 +N",
    IF 이상점수가 iforest_high 이상이면 "IF 이상점수 높음".
    """
    out = alerts.copy()
    if out.empty:
        out["reason"] = pd.Series(dtype=str)
        return out

    end = pd.Timestamp(ref_date)
    start = end - pd.Timedelta(days=int(rules["lookback_days"]))
    hist = tiered[tiered["drive_key"].isin(out["drive_key"]) & (tiered["date"] >= start) & (tiered["date"] <= end)]
    base = hist.sort_values("date").groupby("drive_key")[SMART_COLS].first()
    delta = out.set_index("drive_key")[SMART_COLS] - base.reindex(out["drive_key"]).to_numpy()

    reasons = []
    for key, row in out.set_index("drive_key").iterrows():
        given = row.get("top_reason") if "top_reason" in out.columns else None
        if isinstance(given, str) and given.strip():
            reasons.append(given.strip())
            continue
        items = []
        for col in REASON_ORDER:
            d = delta.at[key, col]
            if pd.notna(d) and d > 0:
                items.append(f"{col.replace('_raw', '')} 증가 +{int(d)}")
        if "iforest_score" in out.columns and pd.notna(row["iforest_score"]) and row["iforest_score"] >= rules["iforest_high"]:
            items.append("IF 이상점수 높음")
        items = items[: int(rules["max_reasons"])]
        reasons.append(", ".join(items) if items else "위험 점수 상승")
    out["reason"] = reasons
    return out


TABLE_COLUMNS = {
    "manufacturer": "제조사",
    "serial_number": "시리얼",
    "model": "모델",
    "risk_score": "위험 점수",
    "tier_label": "등급",
    "streak": "연속 경보(일)",
    "limit_label": "임계 이탈",
    "reason": "주요 이상 원인",
    "action": "권장 조치",
}


def priority_table(alerts_with_reasons: pd.DataFrame) -> pd.DataFrame:
    """우선 점검 순서: 고위험 먼저 → 연속 경보 일수 긴 순 → 위험 점수 높은 순."""
    df = alerts_with_reasons.sort_values(["tier", "streak", "risk_score"], ascending=False, kind="stable").copy()
    df["tier_label"] = df["tier"].map(TIER_LABEL)
    df["action"] = df["tier"].map(ACTION)
    from dashboard import limits as LM   # limits가 scoring을 불러오므로 필요할 때만
    df = LM.add_limits(df)
    df["limit_label"] = [LM.label(n) + (f" · {c}" if n else "") for n, c in zip(df["outside_n"], df["outside_cols"])]
    table = df[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)
    table.index = df["drive_key"].to_numpy()
    return table


def search_table(table: pd.DataFrame, query: str) -> pd.DataFrame:
    q = query.strip().lower()
    if not q:
        return table
    mask = table["시리얼"].str.lower().str.contains(q, regex=False) | table["모델"].str.lower().str.contains(q, regex=False)
    return table[mask]


def drive_history(tiered: pd.DataFrame, drive_key: str, ref_date, days: int = 30) -> pd.DataFrame:
    end = pd.Timestamp(ref_date)
    start = end - pd.Timedelta(days=days - 1)
    sub = tiered[(tiered["drive_key"] == drive_key) & (tiered["date"] >= start) & (tiered["date"] <= end)]
    return sub.sort_values("date")
