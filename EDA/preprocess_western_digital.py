import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"
INPUT_DIR = DATASET_DIR / "first_preprocessed"
OUTPUT_DIR = DATASET_DIR / "second_preprocessed"
INPUT_PATTERN = "*_Western_Digital_preprocessed.csv"

DROP_IDS = {18, 174, 201, 254}
SMART_NAMES = {
    1: "HDD Raw_Read_Error_Rate",
    2: "HDD Throughput_Performance",
    3: "HDD Spin_Up_Time",
    4: "HDD Start_Stop_Count",
    5: "HDD Reallocated Sectors Count",
    7: "HDD Seek_Error_Rate",
    8: "HDD Seek_Time_Performance",
    9: "HDD Power_On_Hours",
    10: "HDD Spin_Retry_Count",
    11: "HDD Calibration_Retry_Count",
    12: "HDD Power_Cycle_Count",
    22: "HDD Internal Environment status",
    90: "HDD NAND Health",
    183: "HDD Runtime_Bad_Block",
    184: "HDD End-to-End_Error",
    187: "HDD Reported Uncorrectable Errors",
    188: "HDD Command Timeout",
    189: "HDD High_Fly_Writes",
    190: "HDD Airflow_Temperature_Cel",
    191: "HDD G-Sense_Error_Rate",
    192: "HDD Power-Off_Retract_Count",
    193: "HDD Load_Cycle_Count",
    194: "HDD Temperature_Celsius",
    195: "HDD Hardware_ECC_Recovered",
    196: "HDD Reallocated_Event_Count",
    197: "HDD Current Pending Sector Count",
    198: "HDD Uncorrectable Sector Count",
    199: "HDD UDMA_CRC_Error_Count",
    200: "HDD Multi_Zone_Error_Rate",
    240: "HDD Head_Flying_Hours",
    241: "HDD Total_LBAs_Written",
    242: "HDD Total_LBAs_Read",
}


def preprocess_western_digital(input_path: Path) -> Path:
    output_dir = OUTPUT_DIR if input_path.resolve().parent == INPUT_DIR else input_path.parent
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"{input_path.stem}_renamed.csv"
    drop_columns = {
        f"smart_{smart_id}_{kind}"
        for smart_id in DROP_IDS
        for kind in ("raw", "normalized")
    }
    rename_columns = {f"smart_{smart_id}_raw": name for smart_id, name in SMART_NAMES.items()}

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

            kept_indices = [index for index, column in enumerate(header) if column not in drop_columns]
            renamed_header = [rename_columns.get(header[index], header[index]) for index in kept_indices]
            if len(set(renamed_header)) != len(renamed_header):
                raise ValueError(f"이름을 바꾼 뒤 중복된 열이 생깁니다: {input_path}")
            writer.writerow(renamed_header)

            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"{input_path.name} {reader.line_num}행의 열 개수가 다릅니다.")
                writer.writerow([row[index] for index in kept_indices])

        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Western Digital의 SMART 열을 삭제하고 이름을 바꿉니다.")
    parser.add_argument("input_csv", nargs="*", type=Path, help="공통 전처리를 마친 CSV 경로")
    args = parser.parse_args()

    input_paths = args.input_csv or sorted(INPUT_DIR.glob(INPUT_PATTERN))
    if not input_paths:
        parser.error(f"입력 파일을 찾을 수 없습니다: {INPUT_DIR / INPUT_PATTERN}")

    for input_path in input_paths:
        output_path = preprocess_western_digital(input_path)
        print(f"저장 완료: {output_path}", flush=True)


if __name__ == "__main__":
    main()
