"""MetroPT-3 원본을 분 단위 평균 CSV로 만든다.

원본은 약 10초 간격이다. 고장 라벨은 원본 시각에 붙인 뒤 구간 최댓값으로 모은다.
1분 파일이 45MB 이하면 그 파일을 샘플로 두고, 더 크면 5분, 그래도 크면
고장 전후와 정상 앞부분을 남긴다.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metro_labels import ANALOG_COLUMNS, DIGITAL_COLUMNS, label_timestamps
RAW = ROOT / "data" / "raw" / "metropt3.zip"
GENERATED = ROOT / "data" / "generated"
SAMPLE = ROOT / "data" / "samples" / "metropt3_sample.csv.gz"
URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
LIMIT = 45 * 1024 * 1024
SENSORS = list(ANALOG_COLUMNS) + list(DIGITAL_COLUMNS)


def _ensure_zip() -> None:
    if RAW.exists() and RAW.stat().st_size > 1_000_000 and RAW.read_bytes()[:2] == b"PK":
        print(f"zip 재사용 {RAW} bytes={RAW.stat().st_size}", flush=True)
        return
    import urllib.request

    RAW.parent.mkdir(parents=True, exist_ok=True)
    print("UCI에서 MetroPT-3를 받습니다.", flush=True)
    urllib.request.urlretrieve(URL, RAW)
    if RAW.read_bytes()[:2] != b"PK":
        raise RuntimeError("MetroPT-3 파일이 zip이 아닙니다.")


def _csv_member(archive: zipfile.ZipFile) -> str:
    names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if not names:
        raise RuntimeError(f"csv가 없습니다: {archive.namelist()[:20]}")
    return max(names, key=lambda name: archive.getinfo(name).file_size)


def _aggregate(member_path: str) -> tuple[pd.DataFrame, float]:
    sums = []
    counts = []
    labels = []
    step = None
    reader = pd.read_csv(member_path, chunksize=250_000)
    for i, chunk in enumerate(reader):
        chunk = chunk.loc[:, [c for c in chunk.columns if c and not str(c).startswith("Unnamed")]]
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp"])
        if step is None and len(chunk) >= 2:
            step = float(chunk["timestamp"].diff().dt.total_seconds().median())
        marked = label_timestamps(chunk["timestamp"], pre_hours=24)
        chunk["failure"] = marked["failure"].to_numpy()
        chunk["pre_failure"] = marked["pre_failure"].to_numpy()
        chunk["minute"] = chunk["timestamp"].dt.floor("min")
        for col in SENSORS:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
        grouped = chunk.groupby("minute", sort=False)
        total = grouped[SENSORS].sum(min_count=1)
        total["_n"] = grouped.size()
        # size는 결측 포함 행 수다. 센서 합은 min_count=1이라 전부 결측인 분은 NaN이다.
        sums.append(total)
        lab = grouped[["failure", "pre_failure"]].max()
        labels.append(lab)
        print(f"chunk {i} rows={len(chunk)}", flush=True)
    numeric = pd.concat(sums).groupby(level=0).sum(min_count=1)
    lab = pd.concat(labels).groupby(level=0).max()
    count = numeric["_n"]
    means = numeric.drop(columns=["_n"]).div(count, axis=0)
    out = means.join(lab)
    out = out.dropna(subset=list(ANALOG_COLUMNS), how="all")
    out.index.name = "timestamp"
    out = out.reset_index()
    out.loc[out["failure"] >= 1, "pre_failure"] = 0
    out["failure"] = out["failure"].fillna(0).astype(int)
    out["pre_failure"] = out["pre_failure"].fillna(0).astype(int)
    comp = out["COMP"]
    out["comp_state"] = np.where(comp.fillna(0) >= 0.5, "unloaded", "loaded")
    for col in SENSORS:
        out[col] = out[col].astype(float).round(4)
    return out, step or float("nan")


def _windowed(frame: pd.DataFrame) -> pd.DataFrame:
    from src.metro_labels import failure_windows

    clock = pd.to_datetime(frame["timestamp"])
    mask = pd.Series(False, index=frame.index)
    for window in failure_windows():
        mask |= (clock >= window.start - pd.Timedelta(hours=48)) & (clock <= window.end + pd.Timedelta(hours=6))
    start = clock.min()
    mask |= (clock >= start) & (clock < start + pd.Timedelta(days=3))
    return frame.loc[mask].reset_index(drop=True)


def _write(frame: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        frame.to_csv(path, index=False, compression="gzip")
    else:
        frame.to_csv(path, index=False)
    return path.stat().st_size


def main() -> None:
    _ensure_zip()
    GENERATED.mkdir(parents=True, exist_ok=True)
    extract_path = GENERATED / "MetroPT3.csv"
    with zipfile.ZipFile(RAW) as archive:
        member = _csv_member(archive)
        if not extract_path.exists() or extract_path.stat().st_size < 1_000_000:
            print(f"extract {member}", flush=True)
            with archive.open(member) as src, extract_path.open("wb") as dst:
                dst.write(src.read())
    frame, step = _aggregate(str(extract_path))
    one_min = GENERATED / "metropt3_1min.csv"
    size = _write(frame, one_min)
    print(
        f"step_seconds={step} min={frame['timestamp'].min()} max={frame['timestamp'].max()} "
        f"rows={len(frame)} failure={int(frame['failure'].sum())} pre={int(frame['pre_failure'].sum())} "
        f"1min_bytes={size}",
        flush=True,
    )
    if size <= LIMIT:
        _write(frame, SAMPLE)
        chosen = "1min"
    else:
        five = frame.copy()
        five["timestamp"] = pd.to_datetime(five["timestamp"])
        five = five.set_index("timestamp")
        numeric = [c for c in SENSORS if c in five.columns]
        reduced = five[numeric].resample("5min").mean()
        labels = five[["failure", "pre_failure"]].resample("5min").max()
        state = five[["comp_state"]].resample("5min").first()
        reduced = reduced.join(labels).join(state).dropna(subset=list(ANALOG_COLUMNS), how="all").reset_index()
        reduced.loc[reduced["failure"] >= 1, "pre_failure"] = 0
        reduced["failure"] = reduced["failure"].fillna(0).astype(int)
        reduced["pre_failure"] = reduced["pre_failure"].fillna(0).astype(int)
        for col in numeric:
            reduced[col] = reduced[col].astype(float).round(4)
        size5 = _write(reduced, GENERATED / "metropt3_5min.csv")
        print(f"5min_bytes={size5} rows={len(reduced)}", flush=True)
        if size5 <= LIMIT:
            _write(reduced, SAMPLE)
            chosen = "5min"
        else:
            windowed = _windowed(frame)
            _write(windowed, SAMPLE)
            chosen = "windowed-1min"
            print(f"windowed_bytes={SAMPLE.stat().st_size} rows={len(windowed)}", flush=True)
    if extract_path.exists():
        extract_path.unlink()
    print(f"sample={SAMPLE} chosen={chosen} bytes={SAMPLE.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
