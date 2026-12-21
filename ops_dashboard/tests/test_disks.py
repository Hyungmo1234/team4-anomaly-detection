import pandas as pd
import pytest

from dashboard import data as D
from dashboard import disks as K

CONFIG = {
    "manufacturers": {
        "A": {"status": "ready", "tier1": 0.5, "tier2": 0.8},
        "B": {"status": "ready", "tier1": 0.9, "tier2": 0.95},
    },
}
REF = pd.Timestamp("2026-09-10")


def frame(rows):
    df = pd.DataFrame(rows, columns=["date", "manufacturer", "serial_number", "model", "risk_score"])
    df["date"] = pd.to_datetime(df["date"])
    for c in D.SMART_COLS:
        df[c] = 0.0
    return df


def days(n, end=REF):
    return pd.date_range(end=end, periods=n)


@pytest.fixture
def tiered():
    rows = []
    for d in days(5):
        rows += [(d, "A", "high", "mA", 0.9), (d, "A", "watch", "mA", 0.6), (d, "A", "ok", "mA", 0.1),
                 (d, "B", "bwatch", "mB", 0.92), (d, "B", "bok", "mB", 0.5)]
    for d in days(3, REF - pd.Timedelta(days=2)):  # 기준일 2일 전까지만 들어온 디스크
        rows.append((d, "A", "gone", "mA", 0.2))
    for d in days(3, REF - pd.Timedelta(days=20)):  # 오래전에 빠진 디스크 → 맵에서 제외
        rows.append((d, "B", "retired", "mB", 0.2))
    return D.assign_tiers(frame(rows), CONFIG)


def test_states_use_tier_on_ref_and_mark_recently_missing(tiered):
    st = K.disk_states(tiered, REF).set_index("serial_number")
    assert st.loc["high", "state"] == K.STATE_HIGH
    assert st.loc["watch", "state"] == K.STATE_WATCH
    assert st.loc["ok", "state"] == K.STATE_NORMAL
    assert st.loc["bwatch", "state"] == K.STATE_WATCH  # B 임계값 0.9로 판정
    assert st.loc["gone", "state"] == K.STATE_MISSING
    assert st.loc["gone", "days_missing"] == 2
    assert st.loc["gone", "streak"] == 0
    assert "retired" not in st.index


def test_states_sorted_by_state_then_score(tiered):
    st = K.disk_states(tiered, REF)
    assert st["serial_number"].tolist() == ["high", "bwatch", "watch", "gone", "bok", "ok"]


def test_states_filter_by_maker(tiered):
    assert set(K.disk_states(tiered, REF, maker="B")["serial_number"]) == {"bwatch", "bok"}


def test_state_counts_include_every_state(tiered):
    counts = K.state_counts(K.disk_states(tiered, REF))
    assert counts == {K.STATE_HIGH: 1, K.STATE_WATCH: 2, K.STATE_MISSING: 1, K.STATE_NORMAL: 2}
    assert K.state_counts(K.disk_states(tiered, REF).iloc[0:0])[K.STATE_HIGH] == 0


def test_power_on_hours_only_when_column_exists(tiered):
    assert K.disk_states(tiered, REF)["power_on_hours"].isna().all()
    t = tiered.copy()
    t["smart_9_raw"] = 1234.0
    assert (K.disk_states(t, REF)["power_on_hours"] == 1234.0).all()


def test_sparklines_cover_last_days_with_gaps(tiered):
    sp = K.sparklines(tiered, ["A|high", "A|gone"], REF, days=4)
    assert list(sp.columns) == list(days(4))
    assert sp.loc["A|high"].tolist() == [0.9] * 4
    assert sp.loc["A|gone"].isna().tolist() == [False, False, True, True]


def test_small_fleet_shows_every_disk_individually(tiered):
    st = K.disk_states(tiered, REF)
    layout = K.map_layout(st, fleet_n=6, groups=None, limit=200)
    assert len(layout.tiles) == len(st)
    assert layout.groups.empty and layout.hidden == 0


def test_large_fleet_groups_normal_disks_by_model(tiered):
    st = K.disk_states(tiered, REF)
    fleet = pd.DataFrame({"date": [REF, REF], "manufacturer": ["A", "B"], "model": ["mA", "mB"],
                          "n_drives": [1000, 500]})
    groups = K.normal_groups(fleet, st, REF, ["A", "B"])
    # 기준일에 데이터가 있는 디스크 중 경보 디스크만 빼면 정상 대수
    assert groups.set_index("model")["n_normal"].to_dict() == {"mA": 1000 - 2, "mB": 500 - 1}
    layout = K.map_layout(st, fleet_n=1500, groups=groups, limit=200)
    assert set(layout.tiles["state"]) == {K.STATE_HIGH, K.STATE_WATCH, K.STATE_MISSING}
    assert len(layout.groups) == 2


def test_individual_tiles_are_capped(tiered):
    st = K.disk_states(tiered, REF)
    layout = K.map_layout(st, fleet_n=6, groups=None, limit=3)
    # 6대 > 상한 3대 → 정상은 묶이고, 경보·미수신 4대 중 3대만 개별 타일
    assert len(layout.tiles) == 3 and layout.hidden == 1
    assert layout.tiles["serial_number"].tolist() == ["high", "bwatch", "watch"]


def test_filter_and_sort_tiles(tiered):
    st = K.disk_states(tiered, REF)
    assert set(K.filter_states(st, K.STATE_WATCH, "")["serial_number"]) == {"watch", "bwatch"}
    assert K.filter_states(st, K.ALL_STATES, "GON")["serial_number"].tolist() == ["gone"]
    assert K.sort_states(st, K.SORT_SERIAL)["serial_number"].tolist()[0] == "bok"
    assert K.sort_states(st, K.SORT_SCORE)["serial_number"].tolist()[0] == "bwatch"  # 0.92 > 0.9


def test_select_demo_drives_keeps_alerting_and_normal_disks():
    rows = []
    for d in days(3):
        for i in range(20):
            rows.append((d, "A", f"n{i:02d}", "mA", 0.1))
        rows += [(d, "A", "alert1", "mA", 0.9), (d, "A", "alert2", "mA", 0.6)]
    df = frame(rows)
    picked = K.select_demo_drives(df, n=8, thresholds={"A": (0.5, 0.8)}, seed=0)
    serials = set(picked["serial_number"])
    assert len(serials) == 8
    assert {"alert1", "alert2"} <= serials
    assert len(picked) == 8 * 3  # 고른 디스크의 일별 행은 모두 남긴다


def test_demo_sample_has_30_disks_in_every_state(tmp_path):
    from dashboard.sample import END, generate_demo

    config = D.load_config()
    generate_demo(config, tmp_path, seed=1)
    scores = D.load_scores(tmp_path / "scores.parquet")
    fleet = D.load_fleet(tmp_path / "fleet_counts.parquet")
    meta = D.load_meta(tmp_path / "meta.json")
    assert meta["source"] == "sample" and meta["set"] == "demo"
    assert "smart_9_raw" in scores.columns
    tiered = D.assign_tiers(scores, config)
    states = K.disk_states(tiered, END)
    assert len(states) == 30
    assert K.state_counts(states) == {K.STATE_HIGH: 2, K.STATE_WATCH: 5, K.STATE_MISSING: 2, K.STATE_NORMAL: 21}
    # 모니터링 대수 = 기준일에 데이터가 들어온 디스크 수 (미수신 제외)
    assert D.fleet_total(fleet, END, list(D.ready_makers(config))) == 28


def test_relative_score_puts_thresholds_on_the_same_height():
    # 제조사마다 임계값이 달라도 1티어 = 0.6, 2티어 = 0.8 높이에 오게 맞춘다
    assert K.relative_score(0.9845, 0.9845, 0.9883) == pytest.approx(0.6)
    assert K.relative_score(0.6909, 0.3306, 0.6909) == pytest.approx(0.8)
    assert K.relative_score(1.0, 0.3, 0.7) == pytest.approx(1.0)
    assert K.relative_score(0.0, 0.3, 0.7) == pytest.approx(0.0)
    assert K.relative_score(0.5, 0.3, 0.3) == pytest.approx(0.8 + 0.2 * (0.2 / 0.7))  # tier1 == tier2


def test_group_when_rows_cover_fewer_disks_than_fleet(tiered):
    # 경보 디스크만 남긴 서빙 파일: 모니터링 50대인데 기준일 행은 5대 → 소규모여도 묶어야 정상 대수가 맞다
    st = K.disk_states(tiered, REF)
    assert K.needs_grouping(st, fleet_n=50)
    assert not K.needs_grouping(st, fleet_n=5)
    assert K.needs_grouping(st, fleet_n=300)


def test_select_demo_drives_handles_tiny_n():
    df = frame([(REF, "A", "a", "mA", 0.9), (REF, "A", "b", "mA", 0.1)])
    assert set(K.select_demo_drives(df, n=0, thresholds={"A": (0.5, 0.8)})["serial_number"]) == {"a"}
