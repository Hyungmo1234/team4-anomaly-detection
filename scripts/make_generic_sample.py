"""업로드 연습용 합성 CSV. Kaggle 원본이 아니다."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "samples" / "generic_iot_sample.csv.gz"


def main() -> None:
    rng = np.random.default_rng(42)
    n = 2400
    timestamp = pd.date_range("2024-01-01", periods=n, freq="10min")
    machine_id = np.array(["M-01", "M-02", "M-03"])[np.arange(n) % 3]
    operating_mode = np.where(rng.random(n) < 0.75, "auto", "manual")
    temperature = rng.normal(60, 1.5, n)
    vibration = rng.normal(0.4, 0.04, n)
    pressure = rng.normal(5.0, 0.15, n)
    current = rng.normal(12.0, 0.3, n)
    anomaly_flag = np.zeros(n, dtype=int)
    for start, stop in ((400, 520), (1100, 1220), (1900, 2100)):
        length = stop - start
        temperature[start:stop] += np.linspace(2, 14, length)
        vibration[start:stop] += np.linspace(0.1, 1.4, length)
        current[start:stop] += np.linspace(0.2, 2.5, length)
        anomaly_flag[start:stop] = 1
    failure_type = np.where(anomaly_flag == 1, "overheat", "none")
    maintenance_required = anomaly_flag.copy()
    downtime_risk = np.clip((temperature - 55) / 25, 0, 1)
    remaining = np.where(anomaly_flag == 1, rng.uniform(4, 28, n), rng.uniform(90, 220, n))
    temperature[rng.choice(n, 30, replace=False)] = np.nan
    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "machine_id": machine_id,
            "operating_mode": operating_mode,
            "temperature": np.round(temperature, 3),
            "vibration": np.round(vibration, 4),
            "pressure": np.round(pressure, 3),
            "current": np.round(current, 3),
            "anomaly_flag": anomaly_flag,
            "failure_type": failure_type,
            "maintenance_required": maintenance_required,
            "downtime_risk": np.round(downtime_risk, 4),
            "predicted_remaining_life": np.round(remaining, 2),
        }
    )
    frame = pd.concat([frame, frame.iloc[[10]]], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT, index=False, compression="gzip")
    print(f"generic rows={len(frame)} anomaly={int(anomaly_flag.sum())} path={OUT} bytes={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
