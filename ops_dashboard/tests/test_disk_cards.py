"""카드 지도 데이터(dashboard/disk_cards.py)."""

import pandas as pd

from dashboard import disk_cards as DC
from dashboard import disks as K


def _tiles():
    return pd.DataFrame({
        "drive_key": ["WD|A", "WD|B", "HGST|C"], "manufacturer": ["WD", "WD", "HGST"],
        "serial_number": ["A", "B", "<b>C</b>"], "model": ["WDC WUH721816ALE6L4", "WDC X", "HGST HUH721212ALE604"],
        "state": [K.STATE_HIGH, K.STATE_NORMAL, K.STATE_MISSING], "risk_score": [0.9, 0.0, 0.3], "streak": [2, 0, 0],
        "days_missing": [0, 0, 3], "power_on_hours": [100.0, float("nan"), 5.0],
        "last_date": pd.Timestamp("2026-12-22"), "tier1_thr": [0.4, 0.4, 0.24], "tier2_thr": [0.8, 0.8, 0.63]})


def test_payload_groups_by_maker_with_chips_and_sparks():
    sparks = pd.DataFrame([[0.2, None, 0.9]], index=["WD|A"])
    groups = pd.DataFrame({"manufacturer": ["WD"], "model": ["WDC Z"], "n_normal": [7]})
    data = DC.payload(_tiles(), sparks, groups, {"WD|A": "2026-12-22T06:00:00Z"}, "WD|B", minute=True)
    assert [s["maker"] for s in data["sections"]] == ["HGST", "WD"]
    wd = data["sections"][1]
    assert wd["count"] == 2 + 7
    assert wd["chips"] == [{"state": K.STATE_HIGH, "n": 1, "color": DC.STATE_COLORS[K.STATE_HIGH]}]
    a = wd["cards"][0]
    assert a["value"] == "0.9000" and a["received"] == "2026-12-22T06:00:00Z" and a["facts"] == ["연속 2일"]
    assert a["spark"][1] is None and 0 < a["spark"][0] < 0.6 and a["spark"][2] > 0.8
    assert wd["cards"][-1]["group"] and wd["cards"][-1]["key"] == "group|WD|WDC Z"
    hg = data["sections"][0]["cards"][0]
    assert hg["value"] == "미수신 3일" and hg["title"] == "<b>C</b>"     # 글자 그대로 (JS가 textContent로 넣음)
    assert data["selected"] == "WD|B"


def test_received_times_only_when_column_exists():
    t = pd.DataFrame({"drive_key": ["A", "A"], "received_at": ["2026-12-22T00:00:00Z", "2026-12-22T00:00:15Z"]})
    assert DC.received_times(t) == {"A": "2026-12-22T00:00:15Z"}
    assert DC.received_times(t.drop(columns="received_at")) == {}
