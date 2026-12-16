"""Backblaze 샘플로 7일 고장 확률과 고립 숲 점수를 만듭니다.

학습에 넣은 드라이브와 평가 드라이브를 나눠, 화면에서는 평가 쪽 조기 경보만 예시로 씁니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

from src.loading import compact_hdd_frame, load_dataframe, sample_by_groups
from src.presets import PRESETS, preset_path

RAW_FEATURES = (
    "smart_5_raw",
    "smart_9_raw",
    "smart_191_raw",
    "smart_192_raw",
    "smart_193_raw",
    "smart_194_raw",
    "smart_196_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_199_raw",
)
DELTA_SOURCES = ("smart_5_raw", "smart_197_raw", "smart_198_raw", "smart_194_raw", "smart_193_raw", "smart_9_raw")
SECTOR_RULES = ("smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw")
FACILITIES = ("설비 A", "설비 B", "설비 C", "설비 D", "설비 E", "설비 F")
TEMP_LIMIT_C = 50.0


def facility_name(serial: str) -> str:
    import zlib

    return FACILITIES[zlib.crc32(str(serial).encode("utf-8")) % len(FACILITIES)]


def rows_for_facility(frame: pd.DataFrame, facility: str | None, column: str = "facility") -> pd.DataFrame:
    """전체이면 그대로 두고, 설비 이름이면 그 행만 남깁니다."""
    if frame.empty or facility is None or facility in ("", "전체"):
        return frame
    return frame.loc[frame[column].astype(str) == str(facility)].copy()


def load_monitor_frame(max_rows: int = 100_000) -> pd.DataFrame:
    """고장 드라이브를 먼저 남긴 대시보드 샘플. Cloud 1GB에 맞춘 상한."""
    path = preset_path(PRESETS["backblaze"])
    frame, _note = load_dataframe(path, 0)
    frame = compact_hdd_frame(frame)
    if max_rows and len(frame) > max_rows:
        frame = sample_by_groups(frame, max_rows, "serial_number", "failed_drive")
    return frame


def rule_flag(frame: pd.DataFrame, temp_limit: float = TEMP_LIMIT_C) -> pd.Series:
    """재할당·보류·보정불가·187이 0보다 크거나 온도가 상한을 넘으면 참."""
    flagged = pd.Series(False, index=frame.index)
    for column in SECTOR_RULES:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").fillna(0)
        flagged = flagged | (values > 0)
    if "smart_194_raw" in frame.columns:
        temp = pd.to_numeric(frame["smart_194_raw"], errors="coerce")
        flagged = flagged | (temp > temp_limit)
    return flagged


def rule_reason(row: pd.Series, temp_limit: float = TEMP_LIMIT_C) -> str:
    reasons = []
    for column in SECTOR_RULES:
        if column not in row.index:
            continue
        value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
        if pd.notna(value) and value > 0:
            reasons.append(f"{column}={value:g}")
    if "smart_194_raw" in row.index:
        temp = pd.to_numeric(pd.Series([row["smart_194_raw"]]), errors="coerce").iloc[0]
        if pd.notna(temp) and temp > temp_limit:
            reasons.append(f"온도 {temp:g}°C")
    return ", ".join(reasons)


def nvme_status(record: dict, temp_limit: float = 70.0) -> tuple[str, str]:
    """NVMe는 HDD 모델을 쓰지 않는다. (등급, 이유)"""
    spare = record.get("nvme_available_spare")
    thresh = record.get("nvme_available_spare_threshold")
    media = record.get("nvme_media_errors")
    used = record.get("nvme_percentage_used")
    temp = record.get("nvme_temperature")
    warning = record.get("nvme_critical_warning")
    if warning is not None and warning > 0:
        return "위험", "critical warning"
    if spare is not None and thresh is not None and spare <= thresh:
        return "위험", f"예비 {spare:g}% <= 임계 {thresh:g}%"
    if media is not None and media > 0:
        return "위험", f"미디어 오류 {media:g}"
    reasons = []
    if used is not None and used >= 80:
        reasons.append(f"사용률 {used:g}%")
    if temp is not None and temp >= temp_limit:
        reasons.append(f"온도 {temp:g}°C")
    if reasons:
        return "주의", ", ".join(reasons)
    return "정상", ""


def add_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values(["serial_number", "date"]).drop_duplicates(["serial_number", "date"], keep="last")
    sources = [column for column in DELTA_SOURCES if column in out.columns]
    if not sources:
        return out.reset_index(drop=True)
    base = out[["serial_number", "date", *sources]].copy()
    base["date"] = base["date"] + pd.Timedelta(days=7)
    base = base.rename(columns={column: f"{column}_prev7" for column in sources})
    merged = out.merge(base, on=["serial_number", "date"], how="left")
    for column in sources:
        merged[f"{column}_d7"] = pd.to_numeric(merged[column], errors="coerce") - pd.to_numeric(
            merged[f"{column}_prev7"], errors="coerce"
        )
    return merged.reset_index(drop=True)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    columns = [column for column in RAW_FEATURES if column in frame.columns]
    columns.extend(f"{column}_d7" for column in DELTA_SOURCES if f"{column}_d7" in frame.columns)
    return columns


def _split_serials(frame: pd.DataFrame, test_size: float = 0.3, seed: int = 42) -> tuple[set, set]:
    ever = frame.groupby("serial_number", observed=True)["failure"].max()
    failed = ever[pd.to_numeric(ever, errors="coerce").fillna(0) > 0].index.astype(str).to_numpy()
    healthy = ever[pd.to_numeric(ever, errors="coerce").fillna(0) <= 0].index.astype(str).to_numpy()
    rng = np.random.default_rng(seed)

    def cut(ids: np.ndarray) -> tuple[set, set]:
        ids = ids.copy()
        rng.shuffle(ids)
        if len(ids) == 0:
            return set(), set()
        n_test = max(1, int(round(len(ids) * test_size))) if len(ids) > 1 else 1
        n_test = min(n_test, len(ids) - 1) if len(ids) > 1 else 1
        return set(ids[:n_test]), set(ids[n_test:])

    test_f, train_f = cut(failed)
    test_h, train_h = cut(healthy)
    return train_f | train_h, test_f | test_h


def _matrix(frame: pd.DataFrame, features: list[str], medians: dict[str, float]) -> np.ndarray:
    data = {}
    for column in features:
        values = pd.to_numeric(frame[column], errors="coerce") if column in frame.columns else pd.Series(np.nan, index=frame.index)
        if column.endswith("_d7"):
            values = values.fillna(0.0)
        else:
            values = values.fillna(medians.get(column, 0.0))
        data[column] = values.to_numpy(dtype=np.float64)
    return np.column_stack([data[column] for column in features]) if features else np.zeros((len(frame), 0))


@dataclass
class FleetModel:
    features: list[str]
    medians: dict[str, float]
    stds: dict[str, float]
    importances: dict[str, float]
    train_serials: set
    test_serials: set
    anomaly_cut: float
    suggested_warn: float
    suggested_danger: float
    forest: RandomForestClassifier
    iso: IsolationForest

    def score_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        matrix = _matrix(frame, self.features, self.medians)
        prob = self.forest.predict_proba(matrix)[:, 1]
        anomaly = -self.iso.score_samples(matrix)
        return pd.DataFrame({"ml_prob": prob, "anomaly_score": anomaly}, index=frame.index)


def fit_fleet(frame: pd.DataFrame) -> tuple[FleetModel, pd.DataFrame]:
    prepared = add_deltas(frame)
    prepared["serial_number"] = prepared["serial_number"].astype(str)
    prepared["facility"] = prepared["serial_number"].map(facility_name)
    prepared["rule_flag"] = rule_flag(prepared).to_numpy()
    features = feature_columns(prepared)
    train_serials, test_serials = _split_serials(prepared)
    train = prepared[prepared["serial_number"].isin(train_serials)].copy()
    target = pd.to_numeric(train["fail_within_7d"], errors="coerce").fillna(0).to_numpy()
    positive = train[target > 0]
    negative = train[target <= 0]
    if len(negative) > 20_000:
        negative = negative.sample(20_000, random_state=42)
    fit_rows = pd.concat([positive, negative], axis=0)
    medians = {}
    stds = {}
    for column in features:
        values = pd.to_numeric(fit_rows[column], errors="coerce") if column in fit_rows.columns else pd.Series(dtype=float)
        if column.endswith("_d7"):
            values = values.fillna(0.0)
        medians[column] = float(values.median()) if values.notna().any() else 0.0
        if not np.isfinite(medians[column]):
            medians[column] = 0.0
        std = float(values.fillna(medians[column]).std(ddof=0))
        stds[column] = std if np.isfinite(std) and std > 1e-8 else 1.0
    matrix = _matrix(fit_rows, features, medians)
    y = pd.to_numeric(fit_rows["fail_within_7d"], errors="coerce").fillna(0).astype(int).to_numpy()
    forest = RandomForestClassifier(
        n_estimators=40,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    forest.fit(matrix, y)
    healthy_matrix = matrix[y == 0]
    if len(healthy_matrix) > 12_000:
        rng = np.random.default_rng(42)
        healthy_matrix = healthy_matrix[rng.choice(len(healthy_matrix), 12_000, replace=False)]
    iso = IsolationForest(n_estimators=60, contamination=0.02, random_state=42, n_jobs=1)
    iso.fit(healthy_matrix if len(healthy_matrix) else matrix)
    model = FleetModel(
        features=features,
        medians=medians,
        stds=stds,
        importances={name: float(weight) for name, weight in zip(features, forest.feature_importances_)},
        train_serials=set(train_serials),
        test_serials=set(test_serials),
        anomaly_cut=0.0,
        suggested_warn=0.5,
        suggested_danger=0.7,
        forest=forest,
        iso=iso,
    )
    scores = model.score_frame(prepared)
    prepared = prepared.join(scores)
    prepared["in_test"] = prepared["serial_number"].isin(test_serials)
    healthy_scores = prepared.loc[prepared["in_test"] & (pd.to_numeric(prepared["failed_drive"], errors="coerce").fillna(0) <= 0), "anomaly_score"]
    if len(healthy_scores):
        model.anomaly_cut = float(np.quantile(healthy_scores, 0.99))
    healthy_prob = prepared.loc[prepared["in_test"] & (pd.to_numeric(prepared["failed_drive"], errors="coerce").fillna(0) <= 0), "ml_prob"]
    if len(healthy_prob):
        warn = float(np.quantile(healthy_prob, 0.98))
        danger = float(np.quantile(healthy_prob, 0.995))
        warn = round(float(np.clip(warn, 0.05, 0.9)), 2)
        danger = round(float(np.clip(max(danger, warn + 0.05), 0.1, 0.95)), 2)
        model.suggested_warn = warn
        model.suggested_danger = danger
    return model, prepared


def ml_level(prob: float, warn: float, danger: float) -> str:
    if not np.isfinite(prob):
        return "정상"
    if prob >= danger:
        return "위험"
    if prob >= warn:
        return "주의"
    return "정상"


def explain_row(model: FleetModel, row: pd.Series, limit: int = 3) -> list[dict]:
    ranked = []
    for name in model.features:
        value = pd.to_numeric(pd.Series([row.get(name, np.nan)]), errors="coerce").iloc[0]
        if name.endswith("_d7"):
            filled = 0.0 if pd.isna(value) else float(value)
        else:
            filled = model.medians.get(name, 0.0) if pd.isna(value) else float(value)
        z = (filled - model.medians.get(name, 0.0)) / model.stds.get(name, 1.0)
        score = model.importances.get(name, 0.0) * z
        ranked.append({"feature": name, "value": filled, "score": float(score)})
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:limit]


def find_early_examples(scored: pd.DataFrame, prob_cut: float, limit: int = 2) -> list[dict]:
    """평가 드라이브 중, 규칙은 정상인데 ML이 고장보다 먼저 주의가 된 예."""
    if "in_test" not in scored.columns or "ml_prob" not in scored.columns:
        return []
    test = scored[scored["in_test"]].copy()
    test["failure"] = pd.to_numeric(test["failure"], errors="coerce").fillna(0)
    ever = test.groupby("serial_number", observed=True)["failure"].max()
    failed_ids = set(ever[ever > 0].index.astype(str))
    examples = []
    subset = test[test["serial_number"].isin(failed_ids)]
    for serial, group in subset.groupby("serial_number", observed=True):
        group = group.sort_values("date")
        fail_rows = group[group["failure"] > 0]
        if fail_rows.empty:
            continue
        fail_at = pd.Timestamp(fail_rows["date"].iloc[0])
        before = group[group["date"] < fail_at]
        if before.empty:
            continue
        warned = before[(before["ml_prob"] >= prob_cut) & (~before["rule_flag"].astype(bool))]
        # 하루짜리 흔들림은 경보로 세지 않는다.
        if len(warned) < 2:
            continue
        first = warned.iloc[0]
        rule_before = before[before["rule_flag"].astype(bool)]
        if not rule_before.empty and pd.Timestamp(rule_before["date"].iloc[0]) <= pd.Timestamp(first["date"]):
            continue
        days = int((fail_at.normalize() - pd.Timestamp(first["date"]).normalize()).days)
        if days < 1:
            continue
        rule_day = None if rule_before.empty else pd.Timestamp(rule_before["date"].iloc[0])
        examples.append(
            {
                "serial": str(serial),
                "model": str(group["model"].iloc[0]) if "model" in group.columns else "",
                "facility": str(group["facility"].iloc[0]) if "facility" in group.columns else "",
                "fail_date": fail_at,
                "warn_date": pd.Timestamp(first["date"]),
                "days_ahead": days,
                "ml_prob": float(first["ml_prob"]),
                "rule_ever_before": rule_day is not None,
                "rule_date": rule_day,
                "rule_days_ahead": None if rule_day is None else int((fail_at.normalize() - rule_day.normalize()).days),
                "history_days": int(len(group)),
            }
        )
    examples.sort(key=lambda item: (item["rule_ever_before"], -item["days_ahead"], -item["ml_prob"]))
    return examples[:limit]


def level_counts(frame: pd.DataFrame, warn: float, danger: float) -> dict[str, int]:
    levels = [ml_level(float(prob), warn, danger) for prob in frame["ml_prob"]]
    return {name: levels.count(name) for name in ("정상", "주의", "위험")}
