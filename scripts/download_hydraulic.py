"""유압 시스템 센서 파형을 사이클 통계 CSV로 만든다."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "hydraulic.zip"
OUT = ROOT / "data" / "samples" / "hydraulic_features.csv.gz"
URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
SENSORS = (
    "PS1",
    "PS2",
    "PS3",
    "PS4",
    "PS5",
    "PS6",
    "EPS1",
    "FS1",
    "FS2",
    "TS1",
    "TS2",
    "TS3",
    "TS4",
    "VS1",
    "CE",
    "CP",
    "SE",
)


def _ensure_zip() -> None:
    if RAW.exists() and RAW.stat().st_size > 1_000_000 and RAW.read_bytes()[:2] == b"PK":
        return
    import urllib.request

    RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, RAW)
    if RAW.read_bytes()[:2] != b"PK":
        raise RuntimeError("유압 zip이 아닙니다.")


def _member(names: list[str], stem: str) -> str:
    matches = [name for name in names if Path(name).name.lower() == f"{stem.lower()}.txt"]
    if not matches:
        raise RuntimeError(f"{stem}.txt 가 zip에 없습니다.")
    return matches[0]


def main() -> None:
    _ensure_zip()
    frames = []
    with zipfile.ZipFile(RAW) as archive:
        names = archive.namelist()
        profile_name = _member(names, "profile")
        with archive.open(profile_name) as handle:
            profile = pd.read_csv(
                handle,
                sep="\t",
                header=None,
                names=["cooler", "valve", "pump", "accumulator", "stable"],
            )
        for sensor in SENSORS:
            member = _member(names, sensor)
            with archive.open(member) as handle:
                values = np.loadtxt(handle, dtype=np.float32)
            if values.ndim == 1:
                values = values.reshape(1, -1)
            frames.append(
                pd.DataFrame(
                    {
                        f"{sensor}_mean": values.mean(axis=1),
                        f"{sensor}_std": values.std(axis=1),
                        f"{sensor}_min": values.min(axis=1),
                        f"{sensor}_max": values.max(axis=1),
                    }
                )
            )
            print(f"{sensor} rows={values.shape[0]} points={values.shape[1]}", flush=True)
    stats = pd.concat(frames, axis=1)
    if len(stats) != len(profile):
        raise RuntimeError(f"센서 행 {len(stats)}과 profile 행 {len(profile)}이 다릅니다.")
    out = pd.concat([stats.reset_index(drop=True), profile.reset_index(drop=True)], axis=1)
    for col in out.columns:
        if col not in profile.columns:
            out[col] = out[col].astype(float).round(5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, compression="gzip")
    print(f"hydraulic rows={len(out)} cols={out.shape[1]} bytes={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
