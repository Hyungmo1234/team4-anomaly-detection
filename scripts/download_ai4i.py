"""AI4I 2020 zip을 풀어 샘플 CSV로 둔다. 이미 PK zip이 있으면 다시 받지 않는다."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "ai4i.zip"
OUT = ROOT / "data" / "samples" / "ai4i2020.csv.gz"
URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"


def _ensure_zip() -> None:
    if RAW.exists() and RAW.read_bytes()[:2] == b"PK":
        return
    import urllib.request

    RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, RAW)
    if RAW.read_bytes()[:2] != b"PK":
        raise RuntimeError("AI4I 파일이 zip이 아닙니다. UCI 페이지가 HTML을 돌려줬을 수 있습니다.")


def main() -> None:
    _ensure_zip()
    with zipfile.ZipFile(RAW) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            raise RuntimeError(f"zip 안에 csv가 없습니다: {archive.namelist()}")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(names[0]) as src, OUT.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    frame = pd.read_csv(OUT, encoding="utf-8-sig")
    frame.to_csv(OUT, index=False, compression="gzip")
    print(f"ai4i rows={len(frame)} cols={list(frame.columns)} bytes={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
