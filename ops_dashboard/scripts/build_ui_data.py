"""팀 모델 예측 결과 → 대시보드 서빙 파일 변환.

입력: 디스크-일 1행짜리 예측 결과 파일 (parquet 또는 csv, 제조사별로 여러 개 가능)
  필수 컬럼: date, serial_number, model, risk_score, smart_5_raw, smart_187_raw, smart_197_raw, smart_198_raw
  manufacturer 컬럼이 없으면 파일 이름 앞에 "제조사=" 를 붙여 지정한다.
  선택 컬럼: iforest_score, top_reason, failure, smart_9_raw(가동 시간)
  컬럼 이름이 다르면 --rename 으로 바꾼다 (예: --rename y_score=risk_score).

출력 (ops_dashboard/data/):
  scores.parquet        한 번이라도 1티어 이상이 된 디스크의 전체 일별 행
                        (--demo N이면 경보 디스크 + 정상 디스크를 섞어 N대만, 정상 디스크 행까지 모두)
  fleet_counts.parquet  날짜·제조사·모델별 디스크 수 (전체 모니터링 대수용)
  meta.json             source=real

예:
  py -3 ops_dashboard/scripts/build_ui_data.py HGST=path/hgst_q3_pred.parquet Toshiba=path/toshiba_q3_pred.parquet
  py -3 ops_dashboard/scripts/build_ui_data.py preds_all.parquet --margin 0.05
  py -3 ops_dashboard/scripts/build_ui_data.py HGST=hgst.parquet Toshiba=toshiba.parquet --demo 30

임계값을 나중에 낮출 계획이면 --margin 으로 여유를 둔다 (1티어 - margin 이상이면 남긴다).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import data as D  # noqa: E402
from dashboard.disks import select_demo_drives  # noqa: E402

OPTIONAL = ["iforest_score", "top_reason", "failure", "smart_9_raw"]


def read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_input(spec: str, rename: dict[str, str]) -> pd.DataFrame:
    maker = None
    if "=" in spec and not Path(spec).exists():
        maker, spec = spec.split("=", 1)
    df = read_any(Path(spec)).rename(columns=rename)
    if maker:
        df["manufacturer"] = maker
    keep = [c for c in D.REQUIRED_SCORE_COLS + OPTIONAL if c in df.columns]
    missing = [c for c in D.REQUIRED_SCORE_COLS if c not in df.columns]
    if missing:
        sys.exit(f"{spec}: 필요한 컬럼이 없습니다 {missing}. --rename 이나 '제조사=파일' 형식을 쓰세요.")
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="예측 결과 파일. 'HGST=경로' 형식으로 제조사 지정 가능")
    p.add_argument("--rename", nargs="*", default=[], help="원래이름=새이름")
    p.add_argument("--margin", type=float, default=0.0, help="1티어보다 이만큼 낮은 점수까지 남긴다")
    p.add_argument("--out", type=Path, default=D.DATA_DIR)
    p.add_argument("--demo", type=int, default=0, metavar="N",
                   help="시연용으로 디스크 N대만 남긴다 (정상 디스크 포함, 전체 디스크 현황에서 개별 타일)")
    p.add_argument("--seed", type=int, default=0, help="--demo에서 정상 디스크를 고를 때 쓰는 시드")
    args = p.parse_args()

    config = D.load_config()
    thr = D.thresholds(config)
    rename = dict(r.split("=", 1) for r in args.rename)

    kept, fleets = [], []
    for spec in args.inputs:
        df = load_input(spec, rename)
        unknown = set(df["manufacturer"].unique()) - set(config["manufacturers"])
        if unknown:
            sys.exit(f"{spec}: models.json에 없는 제조사 이름 {sorted(unknown)}. 이름을 맞추세요.")
        if args.demo:
            # 여러 파일이면 파일마다 N대씩이 아니라 전체 N대를 나눠 고르도록 비율로 나눈다
            n = max(1, round(args.demo / len(args.inputs)))
            df = select_demo_drives(df, n, thr, seed=args.seed)
        fleets.append(df.groupby(["date", "manufacturer", "model"])["serial_number"].nunique()
                      .rename("n_drives").reset_index())
        cutoff = df["manufacturer"].map({m: t[0] - args.margin for m, t in thr.items()})
        hit = df.loc[df["risk_score"] >= cutoff, ["manufacturer", "serial_number"]].drop_duplicates()
        # 시연 세트는 정상 디스크도 개별 타일로 보여야 하므로 고른 디스크를 모두 남긴다
        sub = df if args.demo else df.merge(hit, on=["manufacturer", "serial_number"])
        kept.append(sub)
        print(f"{spec}: {len(df):,}행 → 경보 디스크 {len(hit):,}대, {len(sub):,}행 남김")

    scores = pd.concat(kept, ignore_index=True)
    fleet = pd.concat(fleets, ignore_index=True).groupby(["date", "manufacturer", "model"], as_index=False)["n_drives"].sum()
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(args.out / "scores.parquet", index=False)
    fleet.to_parquet(args.out / "fleet_counts.parquet", index=False)
    meta = {
        "source": "real",
        "set": "demo" if args.demo else "full",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": args.inputs,
        "margin": args.margin,
        "thresholds_at_build": thr,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    size = (args.out / "scores.parquet").stat().st_size / 1e6
    print(f"완료: scores.parquet {len(scores):,}행 ({size:.1f} MB), fleet_counts {len(fleet):,}행 → {args.out}")


if __name__ == "__main__":
    main()
