"""
00단계: 학습/검증용 HGST 데이터 만들기 (분기 원본 다운로드 → 팀 전처리 → HGST만 추출)

이 스크립트가 실험에 쓰는 data/hgst/{분기}_HGST.csv.gz 를 만드는 유일한 경로다.
(손으로 따로 가공한 파일은 쓰지 않는다.)

팀 전처리 규칙 (슬랙/노션 지침, 기존 bb_q2_2025/process.py와 동일한 로직)
  1) 분기 원본 zip 다운로드: Backblaze 공식 Drive Stats
       https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{Q}_{YYYY}.zip
     (팀 드라이브의 분기 파일은 1GB가 넘어 커넥터로 못 받아서 원본에서 직접 받는다)
  2) SSD 모델 행 제거           → SSD_models.csv 목록 기준
  3) SMART 57개 ID 열 삭제      → keep_columns.json 의 83개 열만 남김
                                  (기본 11개 열 + 36개 ID의 normalized/raw)
  4) 제조사 분류                → model_manufacturer.csv 기준, 목록에 없으면 'Other'
  5) HMS5C 합치기               → 'Other'로 빠지던 HGST HMS5C4040ALE640/BLE640처럼
                                  모델명이 'HGST'로 시작하면 HGST로 합친다
  6) 제조사가 HGST인 행만 분기별 csv.gz 로 저장
분기 간 결합(Q2+Q3 학습 데이터 합치기)은 common.load_quarters()가 학습 시점에 한다.

사용 예 (저장소 루트에서):
  python experiments/undersampling_hgst/00_prepare_hgst.py --quarters 2025_Q2 2025_Q3 2025_Q4
  → data/raw/data_Q2_2025.zip ... (다운로드, git 제외)
  → data/hgst/2025_Q2_HGST.csv.gz ... (결과, git 제외)
  → experiments/undersampling_hgst/results/prep_stats.json (분기별 행·디스크·고장 수)
"""
import argparse
import json
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KEEP = json.loads((HERE / "keep_columns.json").read_text(encoding="utf-8"))
SSD = set(pd.read_csv(HERE / "SSD_models.csv")["model"])
_mm = pd.read_csv(HERE / "model_manufacturer.csv")
MAKER = dict(zip(_mm["model"], _mm["manufacturer"]))
URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{q}_{y}.zip"


def maker_of(model: str) -> str:
    """4)+5) 제조사 분류. 목록에 없는 모델은 Other, 단 'HGST'로 시작하면 HGST로 합친다."""
    m = MAKER.get(model, "Other")
    if m == "Other" and model.startswith("HGST"):
        m = "HGST"
    return m


def download(quarter: str, raw_dir: Path) -> Path:
    """1) 분기 zip 다운로드 (이미 있으면 건너뜀). quarter 예: '2025_Q3'"""
    y, q = quarter.split("_")
    dst = raw_dir / f"data_{q}_{y}.zip"
    if dst.exists() and zipfile.is_zipfile(dst):
        return dst
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    print(f"[download] {URL.format(q=q, y=y)}", flush=True)
    urllib.request.urlretrieve(URL.format(q=q, y=y), tmp)
    tmp.replace(dst)
    return dst


def prepare_quarter(quarter: str, raw_dir: Path, out_dir: Path) -> dict:
    """분기 하나: 다운로드 → 하루치 CSV마다 2)~6) 적용 → HGST csv.gz 저장"""
    zpath = download(quarter, raw_dir)
    out = out_dir / f"{quarter}_HGST.csv.gz"
    out_dir.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    z = zipfile.ZipFile(zpath)
    # zip 안에는 하루 1개씩 CSV가 있다 (예: 2025-07-01.csv). 날짜순으로 처리.
    names = sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
    st = {"days": len(names), "rows_in": 0, "ssd_removed": 0, "rows_hgst": 0,
          "hms5c_merged_rows": 0, "failures": 0, "drives": set()}
    header = True
    for n in names:
        with z.open(n) as f:
            df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
        st["rows_in"] += len(df)
        is_ssd = df["model"].isin(SSD)                       # 2) SSD 제거
        st["ssd_removed"] += int(is_ssd.sum())
        df = df[~is_ssd]
        for c in KEEP:                                       # 분기마다 열 구성이 달라도
            if c not in df.columns:                          # 없는 열은 빈 값으로 채워
                df[c] = pd.NA                                # 열 순서를 통일한다
        df = df[KEEP].copy()                                 # 3) 57개 ID 열 삭제
        df["manufacturer"] = df["model"].map(maker_of)       # 4)+5) 제조사 분류·HMS5C 합치기
        st["hms5c_merged_rows"] += int(df["model"].str.startswith("HGST HMS5C").sum())
        df = df[df["manufacturer"] == "HGST"]                # 6) HGST만
        df.to_csv(out, mode="a", header=header, index=False, compression="gzip")
        header = False
        st["rows_hgst"] += len(df)
        st["failures"] += int((df["failure"] == "1").sum())
        st["drives"].update(df["serial_number"])
    st["drives"] = len(st["drives"])
    st["output"] = str(out.relative_to(ROOT))
    print(f"[done] {quarter}: {st}", flush=True)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarters", nargs="+", default=["2025_Q2", "2025_Q3", "2025_Q4"])
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "hgst"))
    a = ap.parse_args()
    raw, out = Path(a.raw_dir), Path(a.out_dir)
    # 분기마다 독립이라 프로세스를 나눠 동시에 처리 (분기당 수 분)
    with ProcessPoolExecutor(max_workers=len(a.quarters)) as ex:
        stats = dict(zip(a.quarters, ex.map(prepare_quarter, a.quarters,
                                            [raw] * len(a.quarters), [out] * len(a.quarters))))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "prep_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
