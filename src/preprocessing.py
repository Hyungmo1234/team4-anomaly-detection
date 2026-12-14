"""결측, 형변환, 리샘플, 이동 창, 그룹 기준선, 스케일.

각 단계는 순수 함수다. 화면은 설정 딕셔너리만 만들어 넘긴다.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

STRATEGY_FROM_KO = {
    "유지": "none",
    "행 삭제": "drop",
    "평균": "mean",
    "중앙값": "median",
    "최빈값": "mode",
    "상수": "constant",
    "앞값 채우기": "ffill",
    "보간": "interpolate",
}
CAST_FROM_KO = {"유지": "keep", "수치": "numeric", "문자": "text", "날짜": "datetime"}
SCALE_FROM_KO = {"안 함": "none", "표준화": "standard", "최소-최대": "minmax", "로버스트": "robust"}
RESAMPLE_RULES = {"안 함": None, "1분": "1min", "5분": "5min", "15분": "15min", "1시간": "1h"}


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    count = df.isna().sum()
    pct = (count / max(len(df), 1) * 100).round(2)
    table = pd.DataFrame({"결측 수": count.astype(int), "결측 비율(%)": pct})
    table.index.name = "컬럼"
    return table


def _fill_series(series: pd.Series, strategy: str, constant):
    if strategy == "mean" and pd.api.types.is_numeric_dtype(series):
        return series.fillna(series.mean())
    if strategy == "median" and pd.api.types.is_numeric_dtype(series):
        return series.fillna(series.median())
    if strategy == "mode":
        modes = series.mode(dropna=True)
        if len(modes) == 0:
            return series
        return series.fillna(modes.iloc[0])
    if strategy == "constant":
        return series.fillna(0 if constant is None or pd.isna(constant) else constant)
    if strategy == "ffill":
        return series.ffill()
    if strategy == "interpolate" and pd.api.types.is_numeric_dtype(series):
        return series.interpolate(method="linear", limit_direction="both")
    if strategy == "interpolate":
        return series.ffill()
    return series


def per_group_zscore(df: pd.DataFrame, group_col: str, cols: list[str]) -> pd.DataFrame:
    """그룹 평균과 표준편차로 나눈다. 그룹 안 표준편차가 0이면 그 값은 0으로 둔다."""
    out = df.copy()
    grouped = out.groupby(group_col, dropna=False)
    for col in cols:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        mu = grouped[col].transform("mean")
        sd = grouped[col].transform("std")
        sd = sd.mask(sd.abs() < 1e-8)
        out[col] = ((out[col] - mu) / sd).fillna(0.0)
    return out


def scale_columns(df: pd.DataFrame, cols: list[str], method: str) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if method in (None, "none") or not use:
        return df
    out = df.copy()
    block = out[use].apply(pd.to_numeric, errors="coerce")
    block = block.fillna(block.median(numeric_only=True)).fillna(0.0)
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    elif method == "robust":
        scaler = RobustScaler()
    else:
        raise ValueError(f"알 수 없는 스케일: {method}")
    out[use] = scaler.fit_transform(block)
    return out


def resample_frame(df: pd.DataFrame, time_col: str, rule: str, label_cols: list[str]) -> pd.DataFrame:
    """수치는 평균, 라벨성 수치(0/1 고장 등)는 최댓값. 빈 구간은 버린다."""
    data = df.copy()
    data[time_col] = pd.to_datetime(data[time_col], errors="coerce")
    data = data.dropna(subset=[time_col]).set_index(time_col).sort_index()
    labels = [c for c in label_cols if c in data.columns and pd.api.types.is_numeric_dtype(data[c])]
    numeric = [c for c in data.columns if c not in labels and pd.api.types.is_numeric_dtype(data[c])]
    other = [c for c in data.columns if c not in numeric and c not in labels]
    parts = []
    if numeric:
        parts.append(data[numeric].resample(rule).mean())
    if labels:
        parts.append(data[labels].resample(rule).max())
    if other:
        parts.append(data[other].resample(rule).first())
    if not parts:
        return df.iloc[0:0].copy()
    out = pd.concat(parts, axis=1)
    if numeric:
        out = out.dropna(subset=numeric, how="all")
    return out.reset_index()


def add_rolling(df: pd.DataFrame, cols: list[str], window: int, use_mean: bool, use_std: bool, use_diff: bool) -> pd.DataFrame:
    out = df.copy()
    min_periods = max(2, int(window) // 2)
    for col in cols:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        if use_mean:
            out[f"{col}_rollmean_{window}"] = out[col].rolling(window, min_periods=min_periods).mean()
        if use_std:
            out[f"{col}_rollstd_{window}"] = out[col].rolling(window, min_periods=min_periods).std()
        if use_diff:
            out[f"{col}_diff"] = out[col].diff()
    return out


def group_summary(df: pd.DataFrame, group_col: str, numeric_cols: list[str]) -> pd.DataFrame:
    cols = [c for c in numeric_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    size = df.groupby(group_col, dropna=False).size().rename("개수")
    if not cols:
        return size.to_frame()
    stats = df.groupby(group_col, dropna=False)[cols].agg(["mean", "std"])
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]
    return size.to_frame().join(stats)


def default_prepare(df: pd.DataFrame, skip_cols: list[str] | None = None) -> pd.DataFrame:
    """전처리 화면을 건너뛰었을 때 모델이 죽지 않게 수치 결측만 중앙값으로 채운다."""
    skip = set(skip_cols or [])
    out = df.copy()
    for col in out.columns:
        if col in skip or not out[col].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].fillna(out[col].median())
        else:
            modes = out[col].mode(dropna=True)
            if len(modes):
                out[col] = out[col].fillna(modes.iloc[0])
    return out


def recommended_config(df: pd.DataFrame, profile: dict) -> dict:
    columns = {}
    time_col = profile.get("time_col")
    for col in df.columns:
        series = df[col]
        if series.isna().any() and pd.api.types.is_numeric_dtype(series):
            strategy = "interpolate" if time_col else "median"
        elif series.isna().any():
            strategy = "mode"
        else:
            strategy = "none"
        columns[col] = {"keep": True, "strategy": strategy, "constant": 0, "cast": "keep"}
    one_hot = []
    labels = set(profile.get("label_cols") or [])
    for col in profile.get("categorical_cols") or []:
        if col in df.columns and col not in labels and int(df[col].nunique(dropna=True)) <= 12:
            one_hot.append(col)
    return {
        "columns": columns,
        "time_col": time_col,
        "label_cols": list(profile.get("label_cols") or []),
        "drop_duplicates": False,
        "resample_rule": None,
        "rolling": {},
        "one_hot": one_hot,
        "group_z": None,
        "scale": {"method": "none", "columns": []},
    }


def preprocess(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str]]:
    """설정 순서: 형변환 → 결측 채움 → 결측 행 삭제 → 열 삭제 → 중복 → 리샘플 → 이동 창 → 원-핫 → 그룹 Z → 스케일."""
    log: list[str] = []
    out = df.copy()
    n0 = len(out)
    miss0 = int(out.isna().sum().sum())
    time_col = config.get("time_col")
    if time_col and time_col in out.columns:
        out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
        out = out.sort_values(time_col)

    columns = config.get("columns") or {}
    for name, spec in columns.items():
        if name not in out.columns or not spec.get("keep", True):
            continue
        cast = spec.get("cast", "keep")
        if cast == "numeric":
            out[name] = pd.to_numeric(out[name], errors="coerce")
        elif cast == "text":
            out[name] = out[name].astype("object")
        elif cast == "datetime":
            out[name] = pd.to_datetime(out[name], errors="coerce")

    drop_rows = []
    for name, spec in columns.items():
        if name not in out.columns or not spec.get("keep", True):
            continue
        strategy = spec.get("strategy", "none")
        if strategy == "drop":
            drop_rows.append(name)
        elif strategy not in (None, "none"):
            out[name] = _fill_series(out[name], strategy, spec.get("constant"))
    if drop_rows:
        before = len(out)
        out = out.dropna(subset=drop_rows)
        log.append(f"결측 행 삭제 {before - len(out)}행 ({', '.join(drop_rows)})")

    drop_names = [name for name, spec in columns.items() if name in out.columns and not spec.get("keep", True)]
    if drop_names:
        out = out.drop(columns=drop_names)
        log.append("제외한 열: " + ", ".join(map(str, drop_names)))

    if config.get("drop_duplicates"):
        before = len(out)
        out = out.drop_duplicates()
        log.append(f"중복 행 삭제 {before - len(out)}행")

    rule = config.get("resample_rule")
    if rule and time_col and time_col in out.columns:
        out = resample_frame(out, time_col, rule, config.get("label_cols") or [])
        log.append(f"{rule} 간격으로 다시 모았습니다. 행 {len(out):,}")

    rolling = config.get("rolling") or {}
    roll_cols = [c for c in (rolling.get("columns") or []) if c in out.columns]
    window = int(rolling.get("window") or 0)
    if roll_cols and window >= 2 and any(bool(rolling.get(k)) for k in ("mean", "std", "diff")):
        before_cols = set(out.columns)
        out = add_rolling(out, roll_cols, window, bool(rolling.get("mean")), bool(rolling.get("std")), bool(rolling.get("diff")))
        new_cols = [c for c in out.columns if c not in before_cols]
        before = len(out)
        if new_cols:
            out = out.dropna(subset=new_cols)
        log.append(f"이동 창 {window}: 새 열 {len(new_cols)}개, 앞부분 {before - len(out)}행 제외")

    one_hot = []
    for col in config.get("one_hot") or []:
        if col not in out.columns:
            continue
        nunq = int(out[col].nunique(dropna=True))
        if nunq > 20:
            log.append(f"{col}는 값이 {nunq}종류라 원-핫을 건너뛰었습니다.")
            continue
        one_hot.append(col)
    if one_hot:
        out = pd.get_dummies(out, columns=one_hot, dtype=float)
        log.append("원-핫: " + ", ".join(one_hot))

    group_z = config.get("group_z") or None
    if group_z and group_z.get("column") in out.columns:
        cols = [c for c in (group_z.get("columns") or []) if c in out.columns]
        if cols:
            out = per_group_zscore(out, group_z["column"], cols)
            log.append(f"{group_z['column']} 그룹별 Z-score {len(cols)}열")

    scale = config.get("scale") or {}
    method = scale.get("method") or "none"
    scale_cols = [c for c in (scale.get("columns") or []) if c in out.columns]
    if method != "none" and scale_cols:
        out = scale_columns(out, scale_cols, method)
        log.append(f"{method} 스케일 {len(scale_cols)}열")

    miss1 = int(out.isna().sum().sum())
    log.insert(0, f"행 {n0:,} → {len(out):,}, 결측 셀 {miss0:,} → {miss1:,}")
    return out.reset_index(drop=True), log
