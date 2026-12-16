"""앱에 실어 둔 예시 데이터 정의.

파일은 data/samples/ 에 있다. 생성하는 방법은 scripts/download_all.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.metro_labels import ANALOG_COLUMNS, LITERATURE_NOTE, UCI_NOTE

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "samples"


@dataclass(frozen=True)
class Preset:
    id: str
    name: str
    filename: str
    summary: str
    detail: str
    feature_rule: str
    default_features: tuple[str, ...] = ()
    suggested_group: str | None = None
    suggested_target: str | None = None
    anomaly_label: str | None = None
    leak_columns: tuple[str, ...] = ()
    has_windows: bool = False
    split_by: str = "time"
    group_column: str | None = None
    emphasize_pr: bool = False
    citations: tuple[tuple[str, str], ...] = ()


PRESETS: dict[str, Preset] = {
    "backblaze": Preset(
        id="backblaze",
        name="Backblaze HDD (Toshiba, 2024 Q3)",
        filename="toshiba_q3_2024_dashboard_sample.csv.gz",
        summary=(
            "과제 데이터. Backblaze Drive Stats, Toshiba, 2024년 3분기. "
            "하루 한 행이고, 7일 안 고장(fail_within_7d)을 맞춥니다."
        ),
        detail=(
            "전체 Toshiba 표는 8,389,134행, 94,149대, 69열입니다. "
            "이 샘플은 435,263행, 5,053대(고장 364대 전체 일별 기록 + 정상 5%, 시드 42)입니다. "
            "failure=1은 고장난 드라이브의 마지막 날에만 붙습니다. "
            "비어 있는 SMART 열은 그 모델이 속성을 보고하지 않는다는 뜻이라, "
            "Toshiba에서 전부 비던 128개 열은 빼고 69열만 남겼습니다. SMART 187·188은 그 안에 없습니다. "
            "지도학습 기본 타깃은 fail_within_7d(약 0.64% 양성)입니다. "
            "피처 기본값은 샘플에 있는 SMART raw입니다. failure, failed_drive, fail_within_7d, "
            "serial_number, date는 피처에서 뺍니다. 학습과 평가는 serial_number 단위로 나눕니다. "
            "화면 기본은 메모리(1GB)를 위해 10만 행입니다. 0이면 샘플 전체를 읽습니다."
        ),
        feature_rule="list",
        default_features=(
            "smart_5_raw",
            "smart_9_raw",
            "smart_191_raw",
            "smart_192_raw",
            "smart_193_raw",
            "smart_194_raw",
            "smart_196_raw",
            "smart_197_raw",
            "smart_198_raw",
            "smart_199_raw",
        ),
        suggested_group="serial_number",
        suggested_target="fail_within_7d",
        anomaly_label="fail_within_7d",
        leak_columns=("failure", "failed_drive", "fail_within_7d", "serial_number", "date"),
        split_by="group",
        group_column="serial_number",
        emphasize_pr=True,
        citations=(
            (
                "Data: Backblaze Drive Stats",
                "https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data",
            ),
            (
                "전체 데이터 릴리스",
                "https://github.com/Hyungmo1234/team4-anomaly-detection/releases/tag/data-backblaze-toshiba-q3-2024",
            ),
        ),
    ),
    "metropt3": Preset(
        id="metropt3",
        name="MetroPT-3 공기압축기",
        filename="metropt3_sample.csv.gz",
        summary="지하철 공기 생산 장치. 라벨은 없고, 보고된 공기 누출 4건으로 failure를 만들었습니다.",
        detail=(
            "UCI 791. 2020년 2월부터 여름까지 약 10초마다 기록된 압축기 센서입니다. "
            "저장소의 샘플은 스크립트가 만든 분 단위 평균이고, failure는 공식 고장 구간, "
            "pre_failure는 각 고장 시작 24시간 전입니다. COMP가 1이면 흡입 밸브가 열려 "
            "무부하이거나 정지인 상태라, comp_state는 unloaded / loaded 입니다. "
            f"{UCI_NOTE} {LITERATURE_NOTE}"
        ),
        feature_rule="list",
        default_features=ANALOG_COLUMNS,
        suggested_group="comp_state",
        suggested_target="pre_failure",
        anomaly_label="failure",
        leak_columns=("failure", "pre_failure"),
        has_windows=True,
    ),
    "hydraulic": Preset(
        id="hydraulic",
        name="유압 시스템 상태",
        filename="hydraulic_features.csv.gz",
        summary="사이클 2,205개의 센서를 평균·표준편차·최소·최대로 모은 표. 타깃 4개와 stable.",
        detail=(
            "UCI 447. 60초 사이클마다 압력, 유량, 온도, 진동을 측정합니다. "
            "이 CSV는 센서 파형 한 줄을 사이클 통계로 줄인 것입니다. "
            "cooler(3 고장 근접, 20 효율 저하, 100 정상), valve(100/90/80/73), "
            "pump(0 누설 없음, 1 약함, 2 심함), accumulator(130/115/100/90), stable(0/1). "
            "등급이 여러 개라 지도학습은 분류로 다루는 것이 맞습니다."
        ),
        feature_rule="mean_std",
        suggested_group="stable",
        suggested_target="cooler",
        anomaly_label=None,
        leak_columns=("cooler", "valve", "pump", "accumulator", "stable"),
    ),
    "ai4i": Preset(
        id="ai4i",
        name="AI4I 2020 예지보전",
        filename="ai4i2020.csv.gz",
        summary="합성 제조 설비 1만 행. Machine failure와 고장 모드 TWF/HDF/PWF/OSF/RNF.",
        detail=(
            "UCI 601. 공기 온도, 공정 온도, 회전수, 토크, 공구 마모로 기계 고장을 맞춥니다. "
            "TWF, HDF, PWF, OSF, RNF는 Machine failure를 만든 고장 모드라 "
            "타깃이 Machine failure일 때 피처로 쓰면 답이 새어 나갑니다. "
            "Type(L/M/H)은 전처리에서 원-핫하면 피처가 됩니다."
        ),
        feature_rule="list",
        default_features=(
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ),
        suggested_group="Type",
        suggested_target="Machine failure",
        anomaly_label="Machine failure",
        leak_columns=("Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF", "UDI", "Product ID"),
    ),
    "generic": Preset(
        id="generic",
        name="합성 IoT 예시",
        filename="generic_iot_sample.csv.gz",
        summary="업로드 연습용 합성 데이터. Kaggle 제조 모니터링 CSV와 비슷한 열 이름입니다.",
        detail=(
            "Kaggle 원본이 아닙니다. 로그인 없이 올리기·날짜·설비 ID·여러 타깃 열을 "
            "시험하려고 만든 2,400행입니다. 온도·진동이 높아지는 구간이 anomaly_flag=1 이고, "
            "predicted_remaining_life는 회귀 타깃으로 쓸 수 있습니다."
        ),
        feature_rule="all_numeric",
        suggested_group="machine_id",
        suggested_target="anomaly_flag",
        anomaly_label="anomaly_flag",
        leak_columns=(
            "anomaly_flag",
            "failure_type",
            "maintenance_required",
            "downtime_risk",
            "predicted_remaining_life",
        ),
    ),
}


def get_preset(preset_id: str | None) -> Preset | None:
    if not preset_id:
        return None
    return PRESETS.get(preset_id)


def preset_path(preset: Preset) -> Path:
    return SAMPLE_DIR / preset.filename


def group_split_column(preset: Preset | None, columns) -> str | None:
    """시간 열보다 우선하는 그룹 분할. 해당 데이터셋만 드라이브 단위로 나눈다."""
    if preset is None or preset.split_by != "group" or not preset.group_column:
        return None
    if preset.group_column not in set(columns):
        return None
    return preset.group_column


def resolve_default_features(preset: Preset | None, columns) -> list[str]:
    cols = [str(c) for c in columns]
    if preset is None or preset.feature_rule == "all_numeric":
        return cols
    if preset.feature_rule == "list":
        return [c for c in preset.default_features if c in cols]
    if preset.feature_rule == "mean_std":
        picked = [c for c in cols if c.endswith("_mean") or c.endswith("_std")]
        return picked or cols
    return cols
