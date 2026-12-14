import numpy as np
import pandas as pd

from src.preprocessing import preprocess


def _base(columns):
    return {
        "columns": columns,
        "time_col": "timestamp" if "timestamp" in columns else None,
        "label_cols": ["failure"] if "failure" in columns else [],
        "drop_duplicates": False,
        "resample_rule": None,
        "rolling": {},
        "one_hot": [],
        "group_z": None,
        "scale": {"method": "none", "columns": []},
    }


def test_interpolate_rolling_scale_and_group_z():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=6, freq="min"),
            "a": [0.0, np.nan, 2.0, 3.0, 4.0, 5.0],
            "g": ["x", "x", "x", "y", "y", "y"],
        }
    )
    columns = {
        "timestamp": {"keep": True, "strategy": "none", "constant": 0, "cast": "keep"},
        "a": {"keep": True, "strategy": "interpolate", "constant": 0, "cast": "keep"},
        "g": {"keep": True, "strategy": "none", "constant": 0, "cast": "keep"},
    }
    plain, _log = preprocess(frame, _base(columns))
    assert abs(plain.loc[1, "a"] - 1) < 1e-6
    config = _base(columns)
    config["rolling"] = {"columns": ["a"], "window": 3, "mean": True, "std": False, "diff": True}
    out, _log = preprocess(frame, config)
    assert "a_rollmean_3" in out.columns
    assert "a_diff" in out.columns

    scale_config = _base(columns)
    scale_config["rolling"] = {}
    scale_config["scale"] = {"method": "standard", "columns": ["a"]}
    scaled, _log = preprocess(frame.dropna(), scale_config)
    assert abs(scaled["a"].mean()) < 1e-6

    z_config = _base(columns)
    z_config["rolling"] = {}
    z_config["group_z"] = {"column": "g", "columns": ["a"]}
    zed, _log = preprocess(frame.dropna(), z_config)
    assert abs(zed.groupby("g")["a"].mean().abs().max()) < 1e-6


def test_resample_and_drop():
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2020-01-01 00:00:10", "2020-01-01 00:00:40", "2020-01-01 00:01:10"]
            ),
            "a": [1.0, 3.0, 10.0],
            "failure": [0, 1, 0],
        }
    )
    columns = {
        name: {"keep": True, "strategy": "none", "constant": 0, "cast": "keep"} for name in frame.columns
    }
    config = _base(columns)
    config["resample_rule"] = "1min"
    out, _log = preprocess(frame, config)
    assert len(out) == 2
    assert int(out["failure"].max()) == 1

    dirty = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    drop_cols = {"a": {"keep": True, "strategy": "drop", "constant": 0, "cast": "keep"}}
    dropped, _log = preprocess(dirty, _base(drop_cols))
    assert len(dropped) == 2
