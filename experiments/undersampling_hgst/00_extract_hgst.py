"""
00단계: Backblaze 분기 원본 zip → HGST 전용 csv.gz 추출

팀 전처리 규칙(슬랙/노션 지침)을 그대로 적용한다.
  1) SSD 모델 행 제외 (HGST는 전부 HDD라 실제로는 영향 없음)
  2) 57개 SMART ID 열 삭제 → keep_columns.json 의 83개 열만 남김
  3) 제조사가 HGST인 행만 남김
     - 팀 제조사 분류표에서 'Other'로 빠졌던 HGST HMS5C4040ALE640/BLE640도
       모델명이 'HGST '로 시작하므로 여기서 HGST로 합친다.

원본 zip은 수 GB라 팀 드라이브 커넥터로 못 받아서, Backblaze 공식 주소에서 받는다.
  https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_Q3_2025.zip

사용 예:
  python 00_extract_hgst.py data_Q3_2025.zip ../../data/hgst/2025_Q3_HGST.csv.gz
"""
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KEEP = json.loads((HERE / "keep_columns.json").read_text(encoding="utf-8"))


def extract(zip_path: str, out_path: str) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    z = zipfile.ZipFile(zip_path)
    # zip 안에는 하루 1개씩 CSV가 들어 있다 (예: 2025-07-01.csv). 날짜순으로 처리.
    names = sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
    rows = fails = 0
    header = True
    for n in names:
        with z.open(n) as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
        df = df[df["model"].str.startswith("HGST")]  # HGST만 (HMS5C 포함)
        # 분기마다 열 구성이 조금씩 다를 수 있어, 없는 열은 빈 값으로 채워 열 순서를 통일한다.
        for c in KEEP:
            if c not in df.columns:
                df[c] = pd.NA
        df = df[KEEP]
        df.to_csv(out, mode="a", header=header, index=False, compression="gzip")
        header = False
        rows += len(df)
        fails += int((df["failure"] == "1").sum())
    print(f"{out.name}: {len(names)} days, {rows:,} rows, {fails} failures")


if __name__ == "__main__":
    extract(sys.argv[1], sys.argv[2])
