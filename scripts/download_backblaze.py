"""Backblaze Toshiba 2024 Q3 대시보드 샘플. 릴리스 gzip을 그대로 받는다."""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = (
    "https://github.com/Hyungmo1234/team4-anomaly-detection/releases/download/"
    "data-backblaze-toshiba-q3-2024/toshiba_q3_2024_dashboard_sample.csv.gz"
)


def main() -> None:
    dest = Path(__file__).resolve().parents[1] / "data" / "samples" / "toshiba_q3_2024_dashboard_sample.csv.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, dest)
    print(dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
