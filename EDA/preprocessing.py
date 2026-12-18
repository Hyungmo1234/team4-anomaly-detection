import argparse
import csv
import re
from pathlib import Path
from tempfile import NamedTemporaryFile


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
DEFAULT_INPUT = DATASET_DIR / "2025_Q2_Western_Digital.csv"

DROP_IDS = {
    13, 15, 16, 17, 23, 24, 27, 71, 82,
    160, 161, 163, 164, 165, 166, 167, 168, 169,
    170, 171, 172, 173, 175, 176, 177, 178, 179, 180, 181, 182,
    202, 206, 210, 211, 212, 218, 220, 222, 223, 224, 225, 226,
    230, 231, 232, 233, 234, 235, 244, 245, 246, 247, 248,
    250, 251, 252, 255,
}


def preprocess_csv(input_path: Path) -> Path:
    output_path = input_path.with_name(f"{input_path.stem}_preprocessed.csv")
    dropped_raw_columns = {f"smart_{smart_id}_raw" for smart_id in DROP_IDS}

    # Create the temporary file beside the output so it inherits the dataset folder's permissions.
    temp_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output_path.parent, suffix=".tmp", delete=False
    )
    temp_path = Path(temp_file.name)
    try:
        with (
            temp_file as destination,
            input_path.open(encoding="utf-8-sig", newline="") as source,
        ):
            reader = csv.reader(source, strict=True)
            writer = csv.writer(destination)
            header = next(reader, None)
            if not header:
                raise ValueError(f"CSV 헤더가 비어 있습니다: {input_path}")

            kept_indices = [
                index
                for index, column in enumerate(header)
                if column not in dropped_raw_columns
                and not re.fullmatch(r"smart_\d+_normalized", column)
            ]
            writer.writerow([header[index] for index in kept_indices])

            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{input_path.name} {reader.line_num}행의 열 개수가 다릅니다.")
                writer.writerow([row[index] for index in kept_indices])

        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Western Digital CSV의 SMART 열을 정리합니다.")
    parser.add_argument("input_csv", nargs="?", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    output_path = preprocess_csv(args.input_csv)
    print(f"저장 완료: {output_path}")


if __name__ == "__main__":
    main()
