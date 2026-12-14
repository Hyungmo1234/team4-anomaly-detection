import numpy as np
import pandas as pd

from src.explain import interpret_anomaly
from src.leaderboard import mark_best
from src.metrics import anomaly_mask, first_persistent_true, lead_times
from src.metro_labels import FailureWindow, label_timestamps


def test_label_timestamps_windows():
    times = pd.to_datetime(
        [
            "2020-04-17 23:00:00",
            "2020-04-18 00:00:00",
            "2020-04-18 12:00:00",
            "2020-04-18 23:59:00",
            "2020-04-19 00:00:00",
            "2020-04-19 12:00:00",
            "2020-07-14 14:30:00",
            "2020-07-15 16:00:00",
        ]
    )
    labels = label_timestamps(times, pre_hours=24)
    got = list(zip(labels["failure"], labels["pre_failure"]))
    assert got[0] == (0, 1)
    assert got[1] == (1, 0)
    assert got[2] == (1, 0)
    assert got[3] == (1, 0)
    assert got[4] == (0, 0)
    assert got[5] == (0, 0)
    assert got[6] == (0, 1)
    assert got[7] == (1, 0)


def test_lead_time_cases():
    times = pd.date_range("2020-01-01", periods=80, freq="h")
    start = times[48]
    window = FailureWindow("고장", start, start + pd.Timedelta(hours=2))
    scores = np.zeros(len(times))
    scores[38:48] = 1
    rows = lead_times(times, scores, 0.5, [window], lookback_hours=48, persist=1)
    assert rows[0]["crossed"] and not rows[0]["censored"]
    assert abs(rows[0]["lead_hours"] - 10) < 1e-6

    rows = lead_times(times, np.ones(len(times)), 0.5, [window], 48, 1)
    assert rows[0]["censored"]
    assert abs(rows[0]["lead_hours"] - 48) < 1e-6

    rows = lead_times(times, np.zeros(len(times)), 0.5, [window], 48, 3)
    assert not rows[0]["crossed"]

    spike = np.zeros(len(times))
    spike[40] = 1
    rows = lead_times(times, spike, 0.5, [window], 48, 3)
    assert not rows[0]["crossed"]
    run = np.zeros(len(times))
    run[40:43] = 1
    rows = lead_times(times, run, 0.5, [window], 48, 3)
    assert rows[0]["crossed"]
    assert abs(rows[0]["lead_hours"] - 8) < 1e-6


def test_persistent_and_mask():
    assert first_persistent_true(np.array([1, 0, 1, 1, 1]), 3) == 2
    assert anomaly_mask(pd.Series([0, 0, 1, "normal"])).tolist() == [False, False, True, False]


def test_mark_best_rules():
    rows = [
        {"구분": "분류", "F1": 0.2, "PR-AUC": 0.9, "R2": None, "RMSE": None},
        {"구분": "분류", "F1": 0.8, "PR-AUC": 0.1, "R2": None, "RMSE": None},
        {"구분": "회귀", "F1": None, "PR-AUC": None, "R2": 0.5, "RMSE": 2.0},
        {"구분": "회귀", "F1": None, "PR-AUC": None, "R2": 0.5, "RMSE": 1.0},
        {"구분": "비지도", "F1": 0.9, "PR-AUC": None, "R2": None, "RMSE": None},
    ]
    mark_best(rows)
    assert rows[1]["최고"] == "●"
    assert rows[0]["최고"] == ""
    assert rows[3]["최고"] == "●"
    assert rows[4]["최고"] == ""


def test_interpret_direction():
    class Batch:
        feature_names = ["hot", "cold"]
        baseline_mean = np.array([0.0, 0.0])
        baseline_std = np.array([1.0, 1.0])
        y_bin = None

    class Result:
        error = None
        scores = np.array([0.0, 5.0])
        threshold = 1.0
        metrics = {}
        name = "테스트"

    text = interpret_anomaly(Batch(), Result(), np.array([[0.0, 0.0], [3.0, -3.0]]))
    assert "hot" in text and "높" in text
    assert "cold" in text and "낮" in text
