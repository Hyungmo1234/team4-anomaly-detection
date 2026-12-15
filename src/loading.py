"""CSV를 읽고, 시간·식별자·라벨 후보를 가려 낸다.

화면 없이 테스트할 수 있게 Streamlit에 의존하지 않는다.
"""

from __future__ import annotations

import gzip
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_RE = re.compile(
    r"(failure|pre_failure|label|target|anomaly|fault|maintenance|downtime|remaining|rul)",
    re.I,
)
ID_RE = re.compile(r"(^id$|_id$|uuid|serial|product[\s_]?id|^udi$)", re.I)
TIME_NAME_RE = re.compile(
    r"(timestamp|datetime|타임스탬프|^date$|_date$|^time$|_time$|일시|시각|날짜)",
    re.I,
)
DATE_VALUE_RE = re.compile(
    r"^\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?$"
)


def _as_bytes(source) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "getvalue"):
        return source.getvalue()
    if hasattr(source, "read"):
        data = source.read()
        if isinstance(data, str):
            return data.encode("utf-8")
        return data
    return Path(source).read_bytes()


def _detect_encoding(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for enc in ("utf-8", "cp949", "euc-kr"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin1"


def _detect_sep(raw: bytes, encoding: str) -> str:
    sample = raw[:4000].decode(encoding, errors="replace")
    line = sample.splitlines()[0] if sample.splitlines() else ""
    counts = {",": line.count(","), ";": line.count(";"), "\t": line.count("\t")}
    sep, n = max(counts.items(), key=lambda item: item[1])
    return sep if n else ","


def _maybe_decompress(raw: bytes) -> bytes:
    if raw.startswith(b"\x1f\x8b"):
        try:
            return gzip.decompress(raw)
        except OSError as exc:
            raise ValueError("압축 CSV를 풀지 못했습니다.") from exc
    return raw


def read_csv_any(source) -> pd.DataFrame:
    raw = _maybe_decompress(_as_bytes(source))
    if not raw or not raw.strip():
        raise ValueError("파일이 비어 있습니다.")
    encoding = _detect_encoding(raw)
    sep = _detect_sep(raw, encoding)
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding=encoding)
    except Exception as exc:
        raise ValueError(f"CSV를 해석하지 못했습니다 ({exc})") from exc
    if df.empty or len(df.columns) == 0:
        raise ValueError("CSV에 데이터가 없습니다.")
    df = df.loc[:, [c for c in df.columns if str(c).strip() and not str(c).startswith("Unnamed")]]
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] == 0:
        raise ValueError("사용할 컬럼이 없습니다.")
    return df


def _sample_looks_like_dates(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(30)
    if sample.empty:
        return False
    return float(sample.map(lambda v: bool(DATE_VALUE_RE.match(v.strip()))).mean()) >= 0.8


def _should_try_datetime(name: str, series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return False
    if TIME_NAME_RE.search(str(name)):
        return True
    return _sample_looks_like_dates(series)


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in list(out.columns):
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            continue
        if not _should_try_datetime(col, out[col]):
            continue
        parsed = pd.to_datetime(out[col], errors="coerce")
        if float(parsed.notna().mean()) >= 0.8:
            out[col] = parsed
    return out


def guess_time_column(df: pd.DataFrame) -> str | None:
    named = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and TIME_NAME_RE.search(str(c))]
    if named:
        return str(named[0])
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)
    return None


def sample_by_groups(
    df: pd.DataFrame,
    n: int,
    group_col: str,
    protect_col: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """그룹을 쪼개지 않고 n행 안쪽에 맞춘다. protect 양성이 있는 그룹을 먼저 남긴다."""
    if n <= 0 or len(df) <= n or group_col not in df.columns:
        return df.reset_index(drop=True)
    sizes = df.groupby(group_col, observed=True).size()
    protected: set = set()
    if protect_col and protect_col in df.columns:
        flag = df.groupby(group_col, observed=True)[protect_col].max()
        protected = set(flag[pd.to_numeric(flag, errors="coerce").fillna(0) > 0].index)
    rng = np.random.default_rng(seed)
    first = [group for group in sizes.index if group in protected]
    rest = [group for group in sizes.index if group not in protected]
    rng.shuffle(rest)
    chosen: list = []
    total = 0
    for group in list(first) + list(rest):
        size = int(sizes.loc[group])
        if total + size > n:
            continue
        chosen.append(group)
        total += size
    if not chosen:
        return df.iloc[0:0].reset_index(drop=True)
    return df[df[group_col].isin(chosen)].reset_index(drop=True)


def compact_hdd_frame(df: pd.DataFrame) -> pd.DataFrame:
    """SMART 표만 줄인다. 다른 샘플의 dtype은 그대로 둔다."""
    out = df
    for col in out.columns:
        if pd.api.types.is_float_dtype(out[col]):
            out[col] = out[col].astype("float32")
        elif pd.api.types.is_integer_dtype(out[col]) and not pd.api.types.is_bool_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], downcast="integer")
    for col in ("model", "serial_number"):
        if col in out.columns:
            out[col] = out[col].astype("category")
    return out


def even_sample(df: pd.DataFrame, n: int, time_col: str | None = None) -> pd.DataFrame:
    """시간 순서를 유지한 채 균등 간격으로 n행을 뽑는다. 양 끝 행은 남긴다."""
    if n <= 0 or len(df) <= n:
        return df.reset_index(drop=True)
    out = df
    if time_col and time_col in out.columns:
        out = out.sort_values(time_col)
    idx = np.linspace(0, len(out) - 1, n)
    idx = np.unique(np.round(idx).astype(int))
    return out.iloc[idx].reset_index(drop=True)


def load_dataframe(source, max_rows: int = 0) -> tuple[pd.DataFrame, str]:
    df = parse_datetimes(read_csv_any(source))
    note = ""
    n0 = len(df)
    time_col = guess_time_column(df)
    if max_rows and n0 > max_rows:
        df = even_sample(df, int(max_rows), time_col)
        note = f"원본 {n0:,}행 중 {len(df):,}행을 시간 순서대로 균등 추출했습니다."
    elif time_col:
        df = df.sort_values(time_col)
    return df.reset_index(drop=True), note


def _is_categorical(series: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_datetime64_any_dtype(series)


def profile_dataframe(df: pd.DataFrame) -> dict:
    n = len(df)
    n_cols = len(df.columns)
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / max(n * n_cols, 1)) * 100
    time_col = guess_time_column(df)
    rows = []
    id_cols: list[str] = []
    label_cols: list[str] = []
    numeric_features: list[str] = []
    categorical_cols: list[str] = []
    low_card_cols: list[str] = []
    group_candidates: list[str] = []

    for col in df.columns:
        series = df[col]
        nunq = int(series.nunique(dropna=True))
        miss = int(series.isna().sum())
        ratio = nunq / max(n, 1)
        name = str(col)
        if pd.api.types.is_datetime64_any_dtype(series) and time_col == name:
            role = "시간"
        elif ID_RE.search(name) and nunq > 100 and ratio > 0.5:
            role = "식별자"
            id_cols.append(name)
        elif (not ID_RE.search(name)) and _is_categorical(series) and nunq > 100 and ratio > 0.9:
            role = "식별자"
            id_cols.append(name)
        elif LABEL_RE.search(name) and nunq <= max(30, int(0.2 * n)):
            role = "라벨 후보"
            label_cols.append(name)
        elif _is_categorical(series):
            role = "범주"
            categorical_cols.append(name)
            if 2 <= nunq <= 30:
                low_card_cols.append(name)
                group_candidates.append(name)
        elif pd.api.types.is_numeric_dtype(series):
            role = "수치"
            if name != time_col:
                numeric_features.append(name)
            if 2 <= nunq <= 12 and name != time_col:
                low_card_cols.append(name)
                role = "수치(값 종류 적음)"
                if name not in label_cols:
                    group_candidates.append(name)
        else:
            role = "기타"
        rows.append(
            {
                "컬럼": name,
                "타입": str(series.dtype),
                "결측 수": miss,
                "결측 %": round(miss / max(n, 1) * 100, 2),
                "고유값": nunq,
                "구분": role,
            }
        )

    # 라벨로 보인 열은 기본 수치 피처에서 뺀다. 이진 센서는 이름에 키워드가 없으면 피처로 남는다.
    numeric_features = [c for c in numeric_features if c not in label_cols and c not in id_cols]
    group_candidates = [c for c in group_candidates if c not in label_cols and c not in id_cols and c != time_col]

    tmin = tmax = step = None
    if time_col:
        ordered = pd.to_datetime(df[time_col], errors="coerce").dropna().sort_values()
        if len(ordered):
            tmin = ordered.iloc[0]
            tmax = ordered.iloc[-1]
            step = time_step_text(ordered)

    return {
        "n_rows": n,
        "n_cols": n_cols,
        "n_duplicates": int(df.duplicated().sum()),
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "time_col": time_col,
        "time_min": tmin,
        "time_max": tmax,
        "time_step": step,
        "id_cols": id_cols,
        "label_cols": label_cols,
        "numeric_features": numeric_features,
        "categorical_cols": categorical_cols,
        "low_card_cols": low_card_cols,
        "group_candidates": group_candidates,
        "column_table": pd.DataFrame(rows),
    }


def format_step(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}초"
    if seconds < 5400:
        return f"{seconds / 60:.1f}분"
    if seconds < 20 * 3600:
        return f"{seconds / 3600:.1f}시간"
    return f"{seconds / 86400:.1f}일"


def time_step_text(series: pd.Series) -> str | None:
    delta = pd.to_datetime(series).sort_values().diff().dt.total_seconds().median()
    if delta is None or not np.isfinite(delta) or delta <= 0:
        return None
    return format_step(float(delta))


def within_group_step(df: pd.DataFrame, time_col: str, group_col: str) -> str | None:
    """같은 시각에 여러 장비가 있으면 전체 행 간격은 0이 된다. 장비 안의 간격을 쓴다."""
    if time_col not in df.columns or group_col not in df.columns or len(df) < 2:
        return None
    ids = df[group_col].drop_duplicates()
    if len(ids) > 300:
        ids = ids.sample(300, random_state=42)
    part = df.loc[df[group_col].isin(set(ids)), [group_col, time_col]].sort_values([group_col, time_col])
    delta = part.groupby(group_col, observed=True)[time_col].diff().dt.total_seconds()
    delta = delta[(delta > 0) & np.isfinite(delta)]
    if delta.empty:
        return None
    return format_step(float(delta.median()))


def numeric_describe(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    use = [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])][:20]
    if not use:
        return pd.DataFrame()
    desc = df[use].describe().T
    keep = [c for c in ("mean", "std", "min", "50%", "max") if c in desc.columns]
    desc = desc[keep].rename(
        columns={"mean": "평균", "std": "표준편차", "min": "최소", "50%": "중앙값", "max": "최대"}
    )
    return desc.round(3)


def dtype_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = {"수치": 0, "범주": 0, "시간": 0}
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            counts["시간"] += 1
        elif pd.api.types.is_numeric_dtype(df[col]):
            counts["수치"] += 1
        else:
            counts["범주"] += 1
    return {k: v for k, v in counts.items() if v}


def feature_options(df: pd.DataFrame, profile: dict, preset, extra_ban: list[str] | None = None) -> list[str]:
    ban = set(profile.get("label_cols") or [])
    ban.update(profile.get("id_cols") or [])
    if profile.get("time_col"):
        ban.add(profile["time_col"])
    if preset is not None:
        ban.update(preset.leak_columns)
    if extra_ban:
        ban.update(extra_ban)
    options = []
    for col in df.columns:
        if col in ban:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            options.append(str(col))
    return options
