"""1분 단위 그래프 데이터(dashboard/minutes.py)."""

import sqlite3
from types import SimpleNamespace

import pandas as pd

from dashboard import charts as C
from dashboard import data as D
from dashboard import live as L
from dashboard import minutes as M

NOW = pd.Timestamp("2026-12-22 15:30")


def _readings(device_id: str, start: str, scores: list[float]) -> pd.DataFrame:
    times = pd.date_range(start, periods=len(scores), freq="15s")
    return pd.DataFrame({"device_id": device_id, "time": times, "risk_score": scores,
                         "smart_5_raw": 0, "smart_187_raw": 0, "smart_197_raw": range(len(scores)), "smart_198_raw": 0})


def test_to_minutes_keeps_last_report_of_each_minute():
    out = M.to_minutes(_readings("A", "2026-12-22 15:00:00", [0.1, 0.2, 0.3, 0.4, 0.9]))
    assert list(out["date"]) == [pd.Timestamp("2026-12-22 15:00"), pd.Timestamp("2026-12-22 15:01")]
    assert list(out["risk_score"]) == [0.4, 0.9]
    assert list(out["smart_197_raw"]) == [3, 4]


def test_add_tiers_uses_each_rows_thresholds():
    out = M.add_tiers(pd.DataFrame({"risk_score": [0.1, 0.5, 0.9, 0.5]}), [0.4, 0.4, 0.4, 0.6], [0.8, 0.8, 0.8, 0.9])
    assert list(out["tier"]) == [D.TIER_NONE, D.TIER_WATCH, D.TIER_HIGH, D.TIER_NONE]


def _fleet() -> pd.DataFrame:
    rows = pd.DataFrame({
        "drive_key": ["WD|1", "WD|1", "HGST|2"], "manufacturer": ["WD", "WD", "HGST"],
        "date": [NOW - pd.Timedelta(minutes=2), NOW - pd.Timedelta(minutes=1), NOW - pd.Timedelta(minutes=1)],
        "risk_score": [0.5, 0.9, 0.3]})
    return M.add_tiers(rows, [0.4, 0.4, 0.24], [0.8, 0.8, 0.63])


def test_alert_counts_fill_every_minute(monkeypatch):
    monkeypatch.setattr(M, "now_kst", lambda: NOW)
    counts = M.alert_counts(_fleet(), window=pd.Timedelta(minutes=3))
    pivot = counts.pivot(index="date", columns="tier", values="count")
    assert len(pivot) == 4                                     # 15:27 ~ 15:30, 비어 있는 분도 0
    assert pivot.loc[NOW - pd.Timedelta(minutes=2)].tolist() == [1, 0]
    assert pivot.loc[NOW - pd.Timedelta(minutes=1)].tolist() == [1, 1]   # 주의 1(HGST), 고위험 1(WD)
    wd_only = M.alert_counts(_fleet(), maker="WD", tier_filter="2티어 고위험", window=pd.Timedelta(minutes=3))
    assert int(wd_only["count"].sum()) == 1


def test_sparklines_are_minutes_with_gaps(monkeypatch):
    monkeypatch.setattr(M, "now_kst", lambda: NOW)
    sparks = M.sparklines(_fleet(), ["WD|1", "HGST|2", "X|9"], minutes=3)
    assert list(sparks.columns) == list(pd.date_range(end=NOW, periods=3, freq="min"))
    assert sparks.loc["WD|1"].tolist()[:2] == [0.5, 0.9]
    assert sparks.loc["X|9"].isna().all()


def test_fleet_minutes_from_local_db(tmp_path, monkeypatch):
    db = tmp_path / "f.sqlite"
    cols = ", ".join(L.READING_COLS)
    with sqlite3.connect(db) as conn:
        conn.execute(f"CREATE TABLE readings (id INTEGER PRIMARY KEY, device_id TEXT, {cols})")
        for i, sec in enumerate([0, 15, 30, 45, 60]):
            at = (pd.Timestamp("2026-12-22 06:20:00") + pd.Timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
            conn.execute(f"INSERT INTO readings (device_id, {cols}) VALUES ('PC|S', ?, ?, '2026-12-22', ?, 0.4, 0.8,"
                         " '', '', 40, 0, 0, ?, 0)", (at, at, 0.2 * i, i))
        conn.execute(f"INSERT INTO readings (device_id, {cols}) VALUES ('OLD|S', '2026-12-22T00:00:00Z', '',"
                     " '2026-12-22', 0.9, 0.4, 0.8, '', '', 40, 0, 0, 0, 0)")
    monkeypatch.setenv("FLEET_DB", str(db))
    monkeypatch.setattr(M, "now_kst", lambda: NOW)
    tiered = pd.DataFrame({"drive_key": ["WD|S", "WD|O"], "device_id": ["PC|S", "OLD|S"], "manufacturer": "WD",
                           "date": pd.Timestamp("2026-12-22"), "tier1_thr": 0.4, "tier2_thr": 0.8})
    ctx = SimpleNamespace(tiered=tiered, meta={"source": "live"})
    fm = M.fleet_minutes(ctx)
    assert list(fm["drive_key"]) == ["WD|S", "WD|S"]          # 1시간보다 오래된 OLD|S는 빠짐
    assert fm["risk_score"].round(2).tolist() == [0.6, 0.8]
    assert list(fm["tier"]) == [D.TIER_WATCH, D.TIER_HIGH]


def test_charts_minute_axis_format():
    counts = pd.DataFrame({"date": [NOW], "tier": [D.TIER_HIGH], "count": [1]})
    assert C.daily_trend(counts, minute=True).layout.xaxis.tickformat == "%H:%M"
    assert C.daily_trend(counts).layout.xaxis.tickformat == "%m-%d"
    hist = M.add_tiers(pd.DataFrame({"date": [NOW], "risk_score": [0.5], "smart_5_raw": 0, "smart_187_raw": 0,
                                     "smart_197_raw": 0, "smart_198_raw": 0}), 0.4, 0.8)
    assert C.score_history(hist, 0.4, 0.8, minute=True).layout.xaxis.tickformat == "%H:%M"
    assert "%H:%M" in C.smart_history(hist, minute=True).data[0].hovertemplate


def test_remote_minutes_uses_one_call_and_falls_back_only_on_404(monkeypatch):
    import io
    import json as _json
    import urllib.error

    calls = []
    rows = [{"id": 1, "device_id": "PC|S", "received_at": "2026-12-22T06:20:00Z", "collected_at": "2026-12-22T06:20:00Z",
             "risk_score": 0.5, "smart_5_raw": 0, "smart_187_raw": 0, "smart_197_raw": 0, "smart_198_raw": 0}]

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def ok(req, timeout):
        calls.append(req.full_url)
        return _Resp(_json.dumps({"readings": rows}).encode())

    monkeypatch.setattr(L.urllib.request, "urlopen", ok)
    df = L.fetch_remote_minutes("https://c.example", 1)
    assert calls == ["https://c.example/minutes?hours=1"] and list(df["device_id"]) == ["PC|S"]

    def status(code):
        def fail(req, timeout):
            raise urllib.error.HTTPError(req.full_url, code, "x", {}, None)
        return fail

    monkeypatch.setattr(L.urllib.request, "urlopen", status(404))
    assert L.fetch_remote_minutes("https://c.example", 1) is None          # 예전 서버 → 디스크마다
    monkeypatch.setattr(L.urllib.request, "urlopen", status(502))
    assert L.fetch_remote_minutes("https://c.example", 1).empty            # 서버 오류 → 더 부르지 않음
