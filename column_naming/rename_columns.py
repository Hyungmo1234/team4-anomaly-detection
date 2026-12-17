"""
SMART 컬럼 이름 바꾸기: smart_N_raw / smart_N_normalized  <->  이미지 명칭 기반 이름

배경
  팀 슬랙(2026-12-17 10:13, 전한범): "smartid columns의 이름들도 위 이미지에서의 명칭으로 변경"
  이미지: Backblaze_Q3_2026_SMART_ID_제조사별_비교표시.png (09:33)
  매핑 표: 같은 폴더의 smart_column_map.csv / smart_column_map.json
    - 이미지의 Backblaze 열 명칭을 쓰고, Backblaze 열이 "공식 확인 불가"인 18·22·90·174·254번은
      이미지의 제조사 열에 있는 HDD 명칭을 쓴다.
    - 이미지에 없는 smart_201 과 SMART 가 아닌 컬럼(date, serial_number, model, failure ...)은 바꾸지 않는다.

원래 이름 기억
  매핑 표에 original_raw / original_normalized 가 그대로 남아 있고, --to original 로 언제든 되돌릴 수 있다.
  기존 실험 스크립트(experiments/undersampling_hgst)는 원래 이름을 쓰므로 건드리지 않았다.

사용 예 (저장소 루트에서)
  python column_naming/rename_columns.py --to new      -i data/hgst/2025_Q4_HGST.csv.gz -o /tmp/q4_named.csv.gz
  python column_naming/rename_columns.py --to original -i /tmp/q4_named.csv.gz        -o /tmp/q4_back.csv.gz

  # 파이썬에서
  import sys; sys.path.insert(0, "column_naming")
  from rename_columns import rename_df
  df_named = rename_df(df, "new")
  df_orig  = rename_df(df_named, "original")

입력 파일은 절대 덮어쓰지 않는다(출력 경로가 입력과 같으면 오류). 지원 형식: .csv, .csv.gz, .parquet
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_MAP = HERE / "smart_column_map.csv"


def load_map(map_path=DEFAULT_MAP):
    """매핑 표를 읽어 (원래->새 이름, 새->원래 이름) 두 딕셔너리를 돌려준다."""
    map_path = Path(map_path)
    if map_path.suffix == ".json":
        rows = json.loads(map_path.read_text(encoding="utf-8"))["columns"]
    else:
        # utf-8-sig: 엑셀용 BOM 이 있어도 smart_id 헤더를 제대로 읽는다
        with open(map_path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    to_new, to_orig = {}, {}
    for r in rows:
        for kind in ("raw", "normalized"):
            o, n = r[f"original_{kind}"], r[f"new_{kind}"]
            if o == n:
                continue  # 이미지에 없는 ID(201)처럼 이름을 유지하는 경우
            if n in to_orig and to_orig[n] != o:
                raise ValueError(f"새 이름 중복: {n}")
            to_new[o] = n
            to_orig[n] = o
    return to_new, to_orig


def rename_df(df, direction, map_path=DEFAULT_MAP, inplace=False):
    """DataFrame 의 컬럼 이름을 바꾼다.

    direction: "new"(smart_N_* -> 이미지 명칭) 또는 "original"(이미지 명칭 -> smart_N_*)
    매핑에 없는 컬럼은 그대로 둔다. 기본은 복사본을 돌려준다.
    """
    if direction not in ("new", "original"):
        raise ValueError('direction 은 "new" 또는 "original" 이어야 합니다')
    to_new, to_orig = load_map(map_path)
    mapping = to_new if direction == "new" else to_orig
    # 바꾼 뒤 이름이 이미 있는 다른 컬럼과 겹치면 데이터가 섞이므로 미리 막는다
    after = [mapping.get(c, c) for c in df.columns]
    if len(after) != len(set(after)):
        dup = sorted({c for c in after if after.count(c) > 1})
        raise ValueError(f"이름 변경 후 컬럼 이름이 겹칩니다: {dup}")
    return df.rename(columns=mapping, inplace=inplace) if inplace else df.rename(columns=mapping)


def _read(path):
    p = str(path).lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    if p.endswith(".csv") or p.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"지원하지 않는 형식입니다: {path} (.csv, .csv.gz, .parquet)")


def _write(df, path):
    p = str(path).lower()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if p.endswith(".parquet"):
        df.to_parquet(path, index=False)
    elif p.endswith(".csv"):
        df.to_csv(path, index=False)
    elif p.endswith(".csv.gz"):
        df.to_csv(path, index=False, compression="gzip")
    else:
        raise ValueError(f"지원하지 않는 형식입니다: {path} (.csv, .csv.gz, .parquet)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="SMART 컬럼 이름을 이미지 명칭 <-> 원래 이름으로 바꿉니다")
    ap.add_argument("--to", required=True, choices=["new", "original"], help="new: 이미지 명칭으로, original: 원래 이름으로")
    ap.add_argument("-i", "--input", required=True, help="입력 파일 (.csv, .csv.gz, .parquet)")
    ap.add_argument("-o", "--output", required=True, help="출력 파일 (입력과 다른 경로)")
    ap.add_argument("--map", default=str(DEFAULT_MAP), help="매핑 표 경로 (기본: 같은 폴더의 smart_column_map.csv)")
    a = ap.parse_args(argv)

    src, dst = Path(a.input).resolve(), Path(a.output).resolve()
    if src == dst:
        sys.exit("오류: 출력 경로가 입력 파일과 같습니다. 원본은 바꾸지 않으므로 다른 출력 경로를 주세요.")
    if not src.exists():
        sys.exit(f"오류: 입력 파일이 없습니다: {src}")

    df = _read(src)
    before = list(df.columns)
    out = rename_df(df, a.to, a.map)
    _write(out, dst)
    changed = sum(1 for b, c in zip(before, out.columns) if b != c)
    print(f"{a.to}: {src.name} -> {dst}  (행 {len(out):,}, 컬럼 {len(out.columns)}, 이름 바뀐 컬럼 {changed})")


if __name__ == "__main__":
    main()
