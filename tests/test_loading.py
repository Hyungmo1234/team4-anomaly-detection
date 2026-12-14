import gzip

import pandas as pd

from src.loading import even_sample, load_dataframe, profile_dataframe


def test_profile_roles():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=120, freq="h"),
            "machine_id": ["M-01", "M-02", "M-03"] * 40,
            "uuid": [f"u-{i}" for i in range(120)],
            "failure": [0] * 100 + [1] * 20,
            "sensor": range(120),
        }
    )
    profile = profile_dataframe(df)
    assert profile["time_col"] == "timestamp"
    assert "machine_id" not in profile["id_cols"]
    assert "uuid" in profile["id_cols"]
    assert "failure" in profile["label_cols"]
    assert "sensor" in profile["numeric_features"]
    assert "machine_id" in profile["group_candidates"]


def test_gzip_csv():
    raw = gzip.compress("날짜,센서\n2024-01-01 00:00:00,1.5\n".encode("utf-8"))
    df, note = load_dataframe(raw, 0)
    assert list(df.columns) == ["날짜", "센서"]
    assert note == ""


def test_semicolon_and_cp949():
    raw = "날짜;센서\n2024-01-01 00:00:00;1.5\n2024-01-01 01:00:00;2.5\n".encode("cp949")
    df, note = load_dataframe(raw, 0)
    assert "날짜" in df.columns
    assert str(df["날짜"].dtype).startswith("datetime64")
    assert note == ""


def test_even_sample_keeps_ends():
    df = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=10, freq="h"), "a": range(10)})
    out = even_sample(df, 4, "timestamp")
    assert out.iloc[0]["a"] == 0
    assert out.iloc[-1]["a"] == 9
    assert len(out) <= 4
