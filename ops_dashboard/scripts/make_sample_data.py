"""샘플 서빙 데이터를 다시 만든다.

    py -3 ops_dashboard/scripts/make_sample_data.py           전체 규모 샘플 (약 16만 대)
    py -3 ops_dashboard/scripts/make_sample_data.py --demo    시연용 30대 세트 (전체 디스크 현황에서 전부 개별 타일)

실제 서빙 파일(data/scores.parquet 등)을 덮어쓰므로, 실제 데이터가 들어 있으면 --force가 필요하다.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import data as D  # noqa: E402
from dashboard.sample import generate, generate_demo  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=None, help="기본: 전체 규모 42, 시연 세트 7")
    p.add_argument("--force", action="store_true", help="실제 데이터가 있어도 샘플로 덮어쓴다")
    p.add_argument("--demo", action="store_true", help="시연용 30대 세트를 만든다")
    args = p.parse_args()

    if D.load_meta().get("source") == "real" and not args.force:
        sys.exit("data/에 실제 예측 결과가 있습니다. 샘플로 덮어쓰려면 --force를 붙이세요.")
    if args.demo:
        generate_demo(D.load_config(), D.DATA_DIR, seed=7 if args.seed is None else args.seed)
    else:
        generate(D.load_config(), D.DATA_DIR, seed=42 if args.seed is None else args.seed)
    scores = D.load_scores()
    print(f"샘플 생성 완료: {len(scores):,}행, 디스크 {scores['serial_number'].nunique():,}대 → {D.DATA_DIR}")


if __name__ == "__main__":
    main()
