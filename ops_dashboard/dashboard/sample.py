"""실제 예측 결과와 같은 스키마의 샘플 데이터 생성.

실제 서빙 파일이 오기 전에 화면을 바로 띄우기 위한 가짜 데이터다.
meta.json에 source="sample"을 남겨 화면에 "샘플 데이터"로 표시되게 한다.

점수는 제조사와 무관한 잠재값 z(0~1)로 만든 뒤, models.json의 제조사별 임계값에 맞춰
z=0.6 → 1티어, z=0.8 → 2티어가 되도록 변환한다. 그래서 임계값이 바뀌어도 샘플이 그럴듯하게 유지된다.
"""

from __future__ import annotations

import json
import string
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# 제조사별 샘플 규모. n_drives는 2026 Q3 테스트 실제 대수, n_fail은 실제 고장 대수.
# n_false(오탐 디스크)는 실제보다 줄였다 (Toshiba 실제 1티어 오탐 약 3.8만 대 → 샘플 3,000대).
SAMPLE_FLEET = {
    "HGST": {
        "n_drives": 25_387, "n_fail": 159, "n_false": 1_030,
        "models": {"HGST HUH721212ALN604": 0.45, "HGST HUH721212ALE604": 0.30,
                   "HGST HUH728080ALE600": 0.15, "HGST HMS5C4040BLE640": 0.10},
    },
    "Toshiba": {
        "n_drives": 136_901, "n_fail": 256, "n_false": 3_000,
        "models": {"TOSHIBA MG07ACA14TA": 0.55, "TOSHIBA MG08ACA16TEY": 0.25,
                   "TOSHIBA MG10ACA20TE": 0.12, "TOSHIBA MQ01ABF050": 0.08},
    },
    "Western Digital": {
        "n_drives": 96_173, "n_fail": 167, "n_false": 600,
        "models": {"WDC WUH721816ALE6L4": 0.5, "WDC WUH722222ALE6L4": 0.3, "WDC WUH721414ALE6L4": 0.2},
    },
}
START, END = "2026-07-01", "2026-09-30"
Z_TIER1, Z_TIER2 = 0.6, 0.8


def latent_to_score(z: np.ndarray, t1: float, t2: float) -> np.ndarray:
    z = np.clip(z, 0.0, 1.0)
    low = z / Z_TIER1 * t1 * 0.999
    mid = t1 + (z - Z_TIER1) / (Z_TIER2 - Z_TIER1) * (t2 - t1)
    high = t2 + (z - Z_TIER2) / (1 - Z_TIER2) * (1 - t2)
    return np.where(z < Z_TIER1, low, np.where(z < Z_TIER2, mid, high))


def _serials(rng: np.random.Generator, n: int, length: int) -> list[str]:
    chars = np.array(list(string.ascii_uppercase + string.digits))
    seen: set[str] = set()
    out = []
    while len(out) < n:
        s = "".join(rng.choice(chars, length))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _drive_rows(rng, dates, failing: bool):
    """한 디스크의 일별 잠재 점수, SMART, IF 점수, 고장 라벨."""
    n = len(dates)
    z = rng.beta(2, 9, n) * 0.9
    smart = np.zeros((n, 4))
    end = n
    failure = np.zeros(n, dtype=int)
    if failing:
        fail_idx = int(rng.integers(15, n + 25))  # 기간 뒤에 고장 나는 디스크도 있다 (기준일에 아직 경보 중)
        lead = int(rng.integers(5, 36))
        onset = max(0, fail_idx - lead)
        missed = rng.random() < 0.12  # 일부는 모델이 놓친다
        idx = np.arange(n)
        prog = np.clip((idx - onset) / max(lead, 1), 0, 1)
        if not missed:
            z = np.where(idx >= onset, Z_TIER1 - 0.05 + 0.45 * prog + rng.normal(0, 0.04, n), z)
        weights = np.array([0.6, 0.2, 1.0, 0.5])  # smart 5, 187, 197, 198
        for k, w in enumerate(weights):
            inc = rng.poisson(w * 3 * prog ** 2) * (idx >= onset)
            smart[:, k] = np.cumsum(inc)
        if fail_idx < n:
            end = fail_idx + 1
            failure[fail_idx] = 1
    else:
        for _ in range(int(rng.integers(1, 4))):  # 오탐: 짧은 급등 구간 1~3번
            s = int(rng.integers(0, n))
            ln = int(rng.integers(1, 7))
            z[s:s + ln] = rng.uniform(Z_TIER1 + 0.01, 0.95, len(z[s:s + ln]))
        if rng.random() < 0.3:
            smart[:, 0] = rng.integers(1, 8)  # 원래 조금 있는 재할당 섹터
    iforest = np.clip(z * 0.85 + rng.normal(0, 0.06, n), 0, 1)
    return z[:end], smart[:end], iforest[:end], failure[:end]


def generate(config: dict, out_dir: Path, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END)
    makers = config["manufacturers"]
    frames, fleet_rows = [], []

    for maker, spec in SAMPLE_FLEET.items():
        cfg = makers.get(maker, {})
        # 결과가 없는 제조사도 임계값 자리를 채워 점수 모양만 만든다 (화면에서는 판정 제외)
        t1, t2 = cfg.get("tier1", 0.5), cfg.get("tier2", 0.8)
        model_names = list(spec["models"])
        shares = np.array(list(spec["models"].values()))
        n_alert = spec["n_fail"] + spec["n_false"]
        serials = _serials(rng, n_alert, 8 if maker == "HGST" else 12)
        models = rng.choice(model_names, n_alert, p=shares)
        fails_by_model_day = np.zeros((len(model_names), len(dates)))

        for i in range(n_alert):
            failing = i < spec["n_fail"]
            z, smart, iforest, failure = _drive_rows(rng, dates, failing)
            m = len(z)
            frames.append(pd.DataFrame({
                "date": dates[:m],
                "manufacturer": maker,
                "serial_number": serials[i],
                "model": models[i],
                "risk_score": latent_to_score(z, t1, t2).round(6),
                "smart_5_raw": smart[:, 0], "smart_187_raw": smart[:, 1],
                "smart_197_raw": smart[:, 2], "smart_198_raw": smart[:, 3],
                "iforest_score": iforest.round(4),
                "failure": failure,
            }))
            if failure.any():
                fails_by_model_day[model_names.index(models[i]), m:] += 1

        for j, name in enumerate(model_names):
            base = round(spec["n_drives"] * shares[j])
            for d, day in enumerate(dates):
                fleet_rows.append((day, maker, name, int(base - fails_by_model_day[j, d])))

    out_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.concat(frames, ignore_index=True)
    fleet = pd.DataFrame(fleet_rows, columns=["date", "manufacturer", "model", "n_drives"])
    scores.to_parquet(out_dir / "scores.parquet", index=False)
    fleet.to_parquet(out_dir / "fleet_counts.parquet", index=False)
    _write_meta(out_dir, {})


def _write_meta(out_dir: Path, extra: dict) -> None:
    meta = {
        "source": "sample",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": "샘플 데이터. 실제 예측 결과가 아님. scripts/build_ui_data.py로 실제 파일을 만들면 대체된다.",
        "period": [START, END],
        **extra,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 시연용 30대 세트
# 전체 디스크 현황(OPS-02)에서 모든 디스크를 개별 타일로 보여 주기 위한 소규모 세트.
# 정상 디스크도 일별 행을 모두 가진다. 기준일(END)의 상태가 항상 같도록 디스크마다 종류를 정해 둔다.
DEMO_KINDS = {
    "HGST": ["high", "watch", "watch", "missing"] + ["normal"] * 12,
    "Toshiba": ["high", "watch", "watch", "watch", "missing"] + ["normal"] * 9,
}
HIGH_RAMP_DAYS = 14   # 고위험 디스크: 기준일까지 14일 동안 점수가 오른다
MISSING_DAYS = {"HGST": 2, "Toshiba": 1}  # 미수신 디스크: 기준일 며칠 전부터 데이터가 끊겼나


def _demo_latent(rng, n: int, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """종류별 잠재 점수 z와 SMART(5, 187, 197, 198) 누적값."""
    z = np.minimum(rng.beta(2, 9, n) * 0.9, Z_TIER1 - 0.1)
    smart = np.zeros((n, 4))
    idx = np.arange(n)
    if kind == "high":
        onset = n - HIGH_RAMP_DAYS
        prog = np.clip((idx - onset) / (HIGH_RAMP_DAYS - 1), 0, 1)
        z = np.where(idx >= onset, Z_TIER1 - 0.05 + 0.4 * prog, z)
        for k, w in enumerate((0.6, 0.2, 1.0, 0.5)):
            smart[:, k] = np.cumsum(rng.poisson(w * 3 * prog ** 2) * (idx >= onset))
    elif kind == "watch":
        days = int(rng.integers(1, 5))
        top = rng.uniform(Z_TIER1 + 0.04, Z_TIER2 - 0.02)  # 디스크마다 다른 점수로 끝나게
        z[n - days:] = np.linspace(Z_TIER1 + 0.01, top, days)
        if rng.random() < 0.5:
            smart[n - days:, 0] = int(rng.integers(1, 5))
    return z, smart


def generate_demo(config: dict, out_dir: Path, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END)
    makers = config["manufacturers"]
    frames = []
    for maker, kinds in DEMO_KINDS.items():
        cfg = makers.get(maker, {})
        t1, t2 = cfg.get("tier1", 0.5), cfg.get("tier2", 0.8)
        spec = SAMPLE_FLEET[maker]
        model_names = list(spec["models"])
        shares = np.array(list(spec["models"].values()))
        serials = _serials(rng, len(kinds), 8 if maker == "HGST" else 12)
        for serial, kind in zip(serials, kinds):
            z, smart = _demo_latent(rng, len(dates), kind)
            m = len(dates) - (MISSING_DAYS[maker] if kind == "missing" else 0)
            hours0 = int(rng.integers(8_000, 45_000))
            frames.append(pd.DataFrame({
                "date": dates[:m],
                "manufacturer": maker,
                "serial_number": serial,
                "model": rng.choice(model_names, p=shares),
                "risk_score": latent_to_score(z[:m], t1, t2).round(6),
                "smart_5_raw": smart[:m, 0], "smart_187_raw": smart[:m, 1],
                "smart_197_raw": smart[:m, 2], "smart_198_raw": smart[:m, 3],
                "smart_9_raw": (hours0 + 24 * np.arange(m)).astype(float),
                "iforest_score": np.clip(z[:m] * 0.85 + rng.normal(0, 0.06, m), 0, 1).round(4),
                "failure": 0,
            }))
    scores = pd.concat(frames, ignore_index=True)
    fleet = (scores.groupby(["date", "manufacturer", "model"])["serial_number"].nunique()
             .rename("n_drives").reset_index())
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out_dir / "scores.parquet", index=False)
    fleet.to_parquet(out_dir / "fleet_counts.parquet", index=False)
    _write_meta(out_dir, {"set": "demo", "note": "시연용 30대 샘플 세트. 실제 예측 결과가 아님."})
