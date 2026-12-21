import json

import numpy as np
import pandas as pd
import pytest

from dashboard import data as D
from dashboard.sample import latent_to_score

CONFIG = {
    "as_of": "2026-12-21",
    "test_period": "2026 Q3",
    "manufacturers": {
        "A": {"status": "ready", "tier1": 0.5, "tier2": 0.8,
              "metrics": {"tier1": {"fa_per_1k": 10.0, "lead_time_days": None},
                          "tier2": {"fa_per_1k": 4.0, "lead_time_days": 20.0}}},
        "B": {"status": "ready", "tier1": 0.9, "tier2": 0.95,
              "metrics": {"tier1": {"fa_per_1k": 100.0, "lead_time_days": 18.0},
                          "tier2": {"fa_per_1k": 20.0, "lead_time_days": 16.0}}},
        "W": {"status": "pending"},
    },
}


def frame(rows):
    df = pd.DataFrame(rows, columns=["date", "manufacturer", "serial_number", "model", "risk_score"])
    df["date"] = pd.to_datetime(df["date"])
    for c in D.SMART_COLS:
        df[c] = 0.0
    return df


@pytest.fixture
def tiered():
    rows = []
    days = pd.date_range("2026-09-01", periods=6)
    a1 = [0.1, 0.6, 0.7, 0.2, 0.85, 0.9]   # 주의, 주의, 끊김, 고위험, 고위험
    b1 = [0.92, 0.93, 0.96, 0.97, 0.99, 0.5]  # B 임계값으로 판정
    w1 = [0.99] * 6                          # pending → 빠져야 함
    for d, a, b, w in zip(days, a1, b1, w1):
        rows += [(d, "A", "a1", "mA", a), (d, "B", "b1", "mB", b), (d, "W", "w1", "mW", w)]
    return D.assign_tiers(frame(rows), CONFIG)


def test_tiers_use_each_makers_thresholds(tiered):
    a = tiered[tiered["serial_number"] == "a1"]["tier"].tolist()
    b = tiered[tiered["serial_number"] == "b1"]["tier"].tolist()
    assert a == [0, 1, 1, 0, 2, 2]
    assert b == [1, 1, 2, 2, 2, 0]


def test_pending_maker_is_excluded(tiered):
    assert "W" not in set(tiered["manufacturer"])


def test_streak_counts_consecutive_alert_days_and_resets(tiered):
    assert tiered[tiered["serial_number"] == "a1"]["streak"].tolist() == [0, 1, 2, 0, 1, 2]
    assert tiered[tiered["serial_number"] == "b1"]["streak"].tolist() == [1, 2, 3, 4, 5, 0]


def test_streak_does_not_carry_over_between_drives():
    rows = [("2026-09-01", "A", "x", "m", 0.9), ("2026-09-02", "A", "x", "m", 0.9),
            ("2026-09-01", "A", "y", "m", 0.9)]
    t = D.assign_tiers(frame(rows), CONFIG)
    assert t.set_index(["serial_number", "date"])["streak"].tolist() == [1, 2, 1]


def test_alert_filters(tiered):
    day = "2026-09-05"
    assert set(D.alerts_on(tiered, day)["serial_number"]) == {"a1", "b1"}
    assert set(D.alerts_on(tiered, day, maker="A")["serial_number"]) == {"a1"}
    assert set(D.alerts_on(tiered, day, min_streak=2)["serial_number"]) == {"b1"}
    assert D.alerts_on(tiered, "2026-09-03", tier_filter="1티어 주의")["serial_number"].tolist() == ["a1"]


def test_daily_counts_fill_missing_days_with_zero(tiered):
    counts = D.daily_alert_counts(tiered, "2026-09-06", days=10)
    assert len(counts) == 10 * 2
    assert counts[counts["date"] < "2026-09-01"]["count"].sum() == 0
    last = counts[counts["date"] == "2026-09-06"].set_index("tier")["count"]
    assert last[D.TIER_HIGH] == 1 and last[D.TIER_WATCH] == 0


def test_fleet_total_uses_latest_date_not_after_ref():
    fleet = pd.DataFrame({"date": pd.to_datetime(["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-01"]),
                          "manufacturer": ["A", "A", "A", "B"], "model": "m", "n_drives": [10, 11, 99, 5]})
    assert D.fleet_total(fleet, "2026-09-02", ["A", "B"]) == 11 + 5
    assert D.fleet_total(fleet, "2026-08-01", ["A"]) == 0


def test_kpi_weighted_average_skips_missing_values():
    m = D.kpi_metrics(CONFIG, {"A": 300, "B": 100})
    assert m["tier1"]["fa_per_1k"] == pytest.approx((10 * 300 + 100 * 100) / 400)
    assert m["tier1"]["lead_time_days"] == pytest.approx(18.0)  # A가 null이라 B만
    assert D.kpi_metrics(CONFIG, {"A": 0})["tier2"]["fa_per_1k"] is None


def test_reasons_from_smart_increase_iforest_and_given_reason():
    rows = [("2026-09-01", "A", "s", "m", 0.9), ("2026-09-08", "A", "s", "m", 0.9),
            ("2026-09-08", "A", "t", "m", 0.9), ("2026-09-08", "A", "u", "m", 0.9)]
    df = frame(rows)
    df.loc[1, "smart_197_raw"] = 12
    df["iforest_score"] = [0.1, 0.7, 0.1, 0.1]
    df["top_reason"] = [None, None, None, "모델 원인"]
    t = D.assign_tiers(df, CONFIG)
    out = D.add_reasons(D.alerts_on(t, "2026-09-08"), t, "2026-09-08", D.DEFAULT_REASON_RULES)
    reasons = out.set_index("serial_number")["reason"]
    assert reasons["s"] == "smart_197 증가 +12, IF 이상점수 높음"
    assert reasons["t"] == "위험 점수 상승"
    assert reasons["u"] == "모델 원인"


def test_priority_order_high_then_streak_then_score(tiered):
    t = tiered.copy()
    alerts = D.add_reasons(D.alerts_on(t, "2026-09-05"), t, "2026-09-05", D.DEFAULT_REASON_RULES)
    table = D.priority_table(alerts)
    assert table["시리얼"].tolist() == ["b1", "a1"]  # 둘 다 고위험, b1 연속 5일 > a1 1일
    assert table["권장 조치"].iloc[0] == D.ACTION[D.TIER_HIGH]


def test_search_matches_serial_or_model(tiered):
    table = D.priority_table(D.add_reasons(D.alerts_on(tiered, "2026-09-05"), tiered, "2026-09-05",
                                           D.DEFAULT_REASON_RULES))
    assert D.search_table(table, "B1")["시리얼"].tolist() == ["b1"]
    assert D.search_table(table, "ma")["시리얼"].tolist() == ["a1"]
    assert len(D.search_table(table, "  ")) == 2


def test_config_rejects_bad_thresholds(tmp_path):
    bad = {"manufacturers": {"A": {"status": "ready", "tier1": 0.9, "tier2": 0.5}}}
    p = tmp_path / "m.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        D.load_config(p)


def test_real_config_is_valid():
    config = D.load_config()
    assert D.ready_makers(config)


def test_latent_mapping_hits_thresholds():
    s = latent_to_score(np.array([0.0, 0.59, 0.6, 0.8, 1.0]), 0.9845, 0.9883)
    assert s[1] < 0.9845 <= s[2]
    assert s[3] == pytest.approx(0.9883)
    assert s[4] == pytest.approx(1.0)


def test_sample_data_matches_schema(tmp_path):
    from dashboard.sample import generate

    generate(D.load_config(), tmp_path, seed=1)
    scores = D.load_scores(tmp_path / "scores.parquet")
    fleet = D.load_fleet(tmp_path / "fleet_counts.parquet")
    assert scores["risk_score"].between(0, 1).all()
    assert (fleet["n_drives"] > 0).all()
    assert D.load_meta(tmp_path / "meta.json")["source"] == "sample"
