"""실시간 모드 변환(dashboard/live.py): 수집 서버 scores 테이블 → 화면 데이터."""

import sqlite3

import pandas as pd
import pytest

from dashboard import data as D
from dashboard import live as L

TODAY = pd.Timestamp("2026-12-22")


def _row(**kw):
    base = {"device_id": "PC|S", "day": "2026-12-22", "received_at": "2026-12-22T00:00:00Z", "hostname": "PC",
            "facility": "", "source": "real", "grp": "건강 점수", "maker": None, "model": "NVMe X", "serial": "S",
            "kind": "health", "risk_score": 0.1, "tier1": 0.4, "tier2": 0.8, "reason": "이상 없음",
            "note": "SSD/NVMe", "nvme_power_on_hours": 600.0, "smart_5_raw": None, "smart_187_raw": None,
            "smart_197_raw": None, "smart_198_raw": None, "smart_9_raw": None}
    return {**base, **kw}


def _raw():
    rows = [_row()]
    for day, score in (("2025-12-19", 0.1), ("2025-12-20", 0.7)):
        rows.append(_row(device_id="R|H1", day=day, source="replay", grp="HGST", maker="HGST", model="HGST HUH",
                         serial="H1", kind="model", risk_score=score, tier1=0.24, tier2=0.63, note="HGST 학습 모델",
                         smart_9_raw=5000.0, received_at=f"2026-12-22T00:0{len(rows)}:00Z"))
    return pd.DataFrame(rows)


def test_replay_days_end_today_and_keep_original_date_in_note():
    scores, _ = L.to_frames(_raw(), TODAY)
    replay = scores[scores["source"] == "replay"].sort_values("date")
    assert list(replay["date"]) == [pd.Timestamp("2026-12-21"), TODAY]
    assert replay["note"].iloc[-1].endswith("재생 기록일 2025-12-20")


def test_frames_fit_dashboard_schema_and_tiers():
    scores, fleet = L.to_frames(_raw(), TODAY)
    assert set(D.REQUIRED_SCORE_COLS) <= set(scores.columns)
    assert scores.loc[scores["source"] == "real", "smart_9_raw"].iloc[0] == 600   # NVMe 가동 시간
    config = L.live_config(scores, TODAY)
    assert config["manufacturers"]["HGST"]["tier1"] == pytest.approx(0.24)
    assert config["manufacturers"]["건강 점수"]["tier2"] == pytest.approx(0.8)
    assert config["manufacturers"]["Toshiba"]["status"] == "pending"
    tiered = D.assign_tiers(scores, config)
    today = tiered[tiered["date"] == TODAY].set_index("manufacturer")["tier"]
    assert today["HGST"] == D.TIER_HIGH and today["건강 점수"] == D.TIER_NONE
    assert fleet.loc[fleet["date"] == TODAY, "n_drives"].sum() == 2


def test_missing_db_or_table_is_empty(tmp_path):
    assert L.read_scores(tmp_path / "none.sqlite").empty
    path = tmp_path / "empty.sqlite"
    sqlite3.connect(path).close()
    assert L.read_scores(path).empty
    assert L.to_frames(pd.DataFrame(), TODAY)[0].empty


def test_meta_counts_real_and_replay():
    scores, _ = L.to_frames(_raw(), TODAY)
    meta = L.live_meta(scores, L.DEFAULT_DB)
    assert (meta["n_real"], meta["n_replay"]) == (1, 1) and meta["last_received"]


def test_live_flag():
    assert L.live_requested(["app.py", "--live"]) and not L.live_requested(["app.py"])


def test_broken_day_row_is_dropped():
    raw = _raw()
    raw.loc[len(raw)] = {**_row(device_id="X|Y", serial="Y"), "day": "2025-13-45"}
    scores, _ = L.to_frames(raw, TODAY)
    assert "Y" not in set(scores["serial_number"])


def test_read_readings_since_and_missing_table(tmp_path):
    import sqlite3

    from dashboard import live as L

    db = tmp_path / "f.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE scores (x)")
    conn.commit()
    conn.close()
    assert L.read_readings(db, "D").empty                       # 예전 DB: readings 표 없음

    conn = sqlite3.connect(db)
    cols = ", ".join(L.READING_COLS)
    conn.execute(f"CREATE TABLE readings (id INTEGER PRIMARY KEY, device_id TEXT, {cols})")
    for i, at in enumerate(["2026-12-22T00:00:00Z", "2026-12-22T00:00:15Z", "2026-12-22T00:00:30Z"]):
        conn.execute(f"INSERT INTO readings (device_id, {cols}) VALUES ('D', ?, '2026-12-22', ?, 0.3, 0.6, '정상', '', 40,"
                     " 0, 0, 0, 0)", (at, i / 10))
    conn.commit()
    conn.close()
    all_rows = L.read_readings(db, "D")
    assert list(all_rows["risk_score"]) == [0.0, 0.1, 0.2]
    assert all_rows["time"].iloc[0] == pd.Timestamp("2026-12-22 09:00:00")   # 한국 시각
    recent = L.read_readings(db, "D", since=pd.Timestamp("2026-12-22 09:00:10"))
    assert len(recent) == 2


def test_remote_readings_via_collector_endpoint(tmp_path, monkeypatch):
    """원격 모드: 수집 서버 /readings 응답을 같은 형식으로 바꾸고, 실패하면 빈 표."""
    import io
    import json as _json

    from dashboard import live as L

    rows = [{"id": i, "received_at": f"2026-12-22T00:00:{i * 15:02d}Z", "day": "2026-12-22", "risk_score": i / 10,
             "tier1": 0.3, "tier2": 0.6, "level": "정상", "reason": "", "temperature": 40, "smart_5_raw": 0,
             "smart_187_raw": 0, "smart_197_raw": 0, "smart_198_raw": 0} for i in range(3)]
    seen = {}

    def fake_open(req, timeout):
        seen["url"] = req.full_url
        return io.BytesIO(_json.dumps({"readings": rows}).encode())

    monkeypatch.setattr(L.urllib.request, "urlopen", lambda req, timeout: _Ctx(fake_open(req, timeout)))
    df = L.fetch_remote_readings("https://c.example", "PC|S 1", since=pd.Timestamp("2026-12-22 09:00:10"), limit=10)
    assert seen["url"] == "https://c.example/readings/PC%7CS%201?limit=10"
    assert list(df["risk_score"]) == [0.1, 0.2] and df["time"].iloc[0] == pd.Timestamp("2026-12-22 09:00:15")

    def boom(req, timeout):
        raise OSError("down")

    monkeypatch.setattr(L.urllib.request, "urlopen", boom)
    assert L.fetch_remote_readings("https://c.example", "PC|S").empty


class _Ctx:
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self.f

    def __exit__(self, *a):
        return False
