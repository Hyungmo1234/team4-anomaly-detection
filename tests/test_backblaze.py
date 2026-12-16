import numpy as np
import pandas as pd

from src.charts import hdd_failures_by_model, hdd_smart_before_failure
from src.loading import feature_options, profile_dataframe, sample_by_groups, within_group_step
from src.presets import PRESETS, SAMPLE_DIR, get_preset, resolve_default_features
from src.supervised import make_split, run_supervised
from src.unsupervised import split_positions

SMART = PRESETS["backblaze"].default_features


def _frame():
    rows = []
    for serial, failed in (("A", 1), ("B", 0), ("C", 0), ("D", 1)):
        for day in range(12):
            rows.append(
                {
                    "date": pd.Timestamp("2024-07-01") + pd.Timedelta(days=day),
                    "serial_number": serial,
                    "model": "TOSHIBA MG08",
                    "failure": 1 if failed and day == 11 else 0,
                    "smart_5_raw": day + (20 if failed else 0),
                    "smart_197_raw": day if failed else 0,
                    "smart_198_raw": 1 if failed and day > 8 else 0,
                    "failed_drive": failed,
                    "fail_within_7d": 1 if failed and day >= 5 else 0,
                }
            )
    return pd.DataFrame(rows)


def test_sample_keeps_failed_drives_whole():
    frame = _frame()
    out = sample_by_groups(frame, 30, "serial_number", "failed_drive", seed=42)
    counts = out.groupby("serial_number").size()
    assert set(counts.index) == {"A", "D"}
    assert counts.loc["A"] == 12
    assert counts.loc["D"] == 12
    thin = sample_by_groups(frame, 15, "serial_number", "failed_drive", seed=42)
    thin_counts = thin.groupby("serial_number").size()
    assert set(thin_counts.index) == {"A"}
    assert int(thin_counts.loc["A"]) == 12


def test_group_split_does_not_share_serials():
    frame = _frame()
    groups = frame["serial_number"].to_numpy()
    y = frame["fail_within_7d"].to_numpy()
    times = frame["date"].to_numpy()
    train, test, protocol = make_split(len(frame), y, times, 0.25, "classification", groups=groups)
    assert "그룹" in protocol
    assert set(groups[train]).isdisjoint(set(groups[test]))
    fit_pos, eval_pos, time_cut, anomaly_protocol, _warnings = split_positions(
        len(frame), y, times, 0.25, False, groups=groups
    )
    assert time_cut is None
    assert "그룹" in anomaly_protocol
    assert set(groups[fit_pos]).isdisjoint(set(groups[eval_pos]))
    time_train, time_test, time_protocol = make_split(len(frame), y, times, 0.25, "classification")
    assert "시간" in time_protocol
    assert len(time_train) == 36


def test_leaky_columns_are_not_features_and_target_defaults():
    preset = get_preset("backblaze")
    frame = _frame()
    for col in SMART:
        if col not in frame.columns:
            frame[col] = 0
    profile = profile_dataframe(frame)
    options = feature_options(frame, profile, preset)
    assert set(options) == set(SMART)
    assert resolve_default_features(preset, options) == list(SMART)
    for banned in ("failure", "failed_drive", "fail_within_7d", "serial_number", "date"):
        assert banned not in options
    assert preset.suggested_target == "fail_within_7d"
    assert preset.anomaly_label == "fail_within_7d"
    assert "Backblaze Drive Stats" in preset.citations[0][0]


def test_supervised_split_is_by_drive():
    frame = _frame()
    for col in SMART:
        if col not in frame.columns:
            frame[col] = np.float32(frame.get("smart_5_raw", 0))
    batch = run_supervised(
        frame,
        ["smart_5_raw", "smart_197_raw", "smart_198_raw"],
        "fail_within_7d",
        ["dummy"],
        {},
        time_col="date",
        group_col="serial_number",
        task="classification",
        test_size=0.25,
    )
    assert "그룹" in batch.protocol
    serials = frame["serial_number"].to_numpy()
    assert set(serials[batch.row_pos[batch.train_pos]]).isdisjoint(set(serials[batch.row_pos[batch.test_pos]]))


def test_overview_charts():
    model = hdd_failures_by_model(_frame())
    trend = hdd_smart_before_failure(_frame(), healthy_cap=2)
    assert model.data
    assert trend.data
    assert "비율" in trend.layout.title.text
    assert within_group_step(_frame(), "date", "serial_number") == "1.0일"


def test_hdd_is_the_default_sample():
    from src.ui_shell import DEFAULT_MAX_ROWS, DEFAULT_PRESET_ID, load_preset_cached

    assert DEFAULT_PRESET_ID == "backblaze"
    assert DEFAULT_MAX_ROWS == 100_000
    assert next(iter(PRESETS)) == "backblaze"
    assert PRESETS["backblaze"].name == "Backblaze HDD (Toshiba, 2024 Q3)"
    df, note = load_preset_cached(DEFAULT_PRESET_ID, DEFAULT_MAX_ROWS)
    assert len(df) <= DEFAULT_MAX_ROWS
    assert "드라이브" in note
    failed = df.groupby("serial_number", observed=True)["failure"].max()
    assert int((pd.to_numeric(failed, errors="coerce").fillna(0) > 0).sum()) == 364


def test_backblaze_file_contract():
    path = SAMPLE_DIR / "toshiba_q3_2024_dashboard_sample.csv.gz"
    assert path.exists()
    assert path.stat().st_size < 100 * 1024 * 1024
    from src.loading import load_dataframe

    df, _note = load_dataframe(path, 0)
    assert len(df) == 435263
    assert int(df["serial_number"].nunique()) == 5053
    failed = df.groupby("serial_number", observed=True)["failure"].max()
    assert int((pd.to_numeric(failed, errors="coerce").fillna(0) > 0).sum()) == 364
    rate = float(pd.to_numeric(df["fail_within_7d"], errors="coerce").mean())
    assert 0.004 < rate < 0.012
    for col in ("date", "serial_number", "model", "failure", "failed_drive", "fail_within_7d", *SMART):
        assert col in df.columns
    trend = hdd_smart_before_failure(df)
    failed_share = [float(y) for trace in trend.data if "고장" in str(trace.name) for y in trace.y]
    assert max(failed_share) > 20
