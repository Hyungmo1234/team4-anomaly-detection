import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
INPUT_FILES = [
    DATASET_DIR / "2025_Q2-Q4_Western_Digital_preprocessed_renamed.csv",
    DATASET_DIR / "2026_Q1-Q3_Western_Digital_preprocessed_renamed.csv",
]
DROP_COLUMNS = {
    "HDD Runtime_Bad_Block",
    "HDD Reported Uncorrectable Errors",
    "HDD High_Fly_Writes",
    "HDD Airflow_Temperature_Cel",
    "HDD Hardware_ECC_Recovered",
}


def drop_columns(input_path: Path) -> Path:
    output_path = input_path.with_name(f"{input_path.stem}_columns_removed.csv")
    with input_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, None)
        if not header:
            raise ValueError(f"CSV 헤더가 비어 있습니다: {input_path}")

        missing = DROP_COLUMNS.difference(header)
        if missing:
            raise ValueError(f"삭제 대상 열을 찾을 수 없습니다: {input_path.name}, {sorted(missing)}")

        indices = [index for index, column in enumerate(header) if column not in DROP_COLUMNS]
        temp_file = NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output_path.parent, suffix=".tmp", delete=False
        )
        temp_path = Path(temp_file.name)
        try:
            with temp_file as destination:
                writer = csv.writer(destination)
                writer.writerow([header[index] for index in indices])
                for row in reader:
                    if len(row) != len(header):
                        raise ValueError(f"{input_path.name} {reader.line_num}행의 열 개수가 다릅니다.")
                    writer.writerow([row[index] for index in indices])
            temp_path.replace(output_path)
        finally:
            temp_path.unlink(missing_ok=True)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Western Digital 통합 CSV에서 지정한 SMART 열을 제거합니다.")
    parser.add_argument("input_csv", nargs="*", type=Path, help="열을 제거할 CSV 경로")
    args = parser.parse_args()
    for input_path in args.input_csv or INPUT_FILES:
        output_path = drop_columns(input_path)
        print(f"저장 완료: {output_path}", flush=True)


if __name__ == "__main__":
    main()
