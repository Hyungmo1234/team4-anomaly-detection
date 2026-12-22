"""실시간 점수 계산(scoring/) 테스트: 피처가 학습 코드와 같게 계산되는지, 디스크 종류별로 맞는 점수를 고르는지."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scoring import features as F
from scoring import health as H
from scoring import registry as R
from scoring.score import score_history

ROOT = Path(__file__).resolve().parents[1]


def _daily(n=40, serial="S1", start="2025-10-01", seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"date": pd.date_range(start, periods=n), "serial_number": serial})
    df["smart_5_raw"] = np.cumsum(rng.poisson(0.3, n)).astype(float)
    df["smart_197_raw"] = np.where(np.arange(n) > 25, np.arange(n) - 25, 0).astype(float)
    df["smart_9_raw"] = 1000 + 24 * np.arange(n, dtype=float)
    df.loc[3, "smart_5_raw"] = np.nan  # 결측도 학습 코드와 같게 다뤄야 한다
    df["smart_1_normalized"] = 100.0
    return df


def test_derived_features_match_training_code():
    sys.path.insert(0, str(ROOT / "experiments" / "undersampling_hgst"))
    import common  # 학습에 쓴 피처 생성 코드

    df = pd.concat([_daily(serial="A"), _daily(serial="B", seed=1)], ignore_index=True)
    expected, names = common.add_extended_features(df.copy())
    wanted = [n for n in names if n.startswith(("smart_5_raw", "smart_197_raw", "smart_9_raw"))]
    for serial in ("A", "B"):
        mine = F.build_features(df[df["serial_number"] == serial].reset_index(drop=True), wanted)
        theirs = expected[expected["serial_number"] == serial][wanted].reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, theirs.astype("float32"), check_dtype=False)


def test_missing_base_columns_become_nan():
    out = F.build_features(_daily(n=5), ["smart_1_normalized", "smart_242_raw", "smart_242_raw_d7"])
    assert out["smart_1_normalized"].eq(100).all()
    assert out["smart_242_raw"].isna().all() and out["smart_242_raw_d7"].isna().all()


def test_flatten_attributes_to_backblaze_columns():
    attrs = [{"id": 5, "normalized": 100, "raw": 3}, {"id": 9, "normalized": 98, "raw": 1234}]
    row = F.flatten_attributes(attrs)
    assert row == {"smart_5_normalized": 100, "smart_5_raw": 3, "smart_9_normalized": 98, "smart_9_raw": 1234}


@pytest.mark.parametrize("model, maker", [
    ("HGST HUH721212ALN604", "HGST"), ("HUH728080ALE600", "HGST"), ("TOSHIBA MG07ACA14TA", "Toshiba"),
    ("MG08ACA16TEY", "Toshiba"), ("WDC WUH721816ALE6L4", "WD"), ("ST16000NM001G", "Seagate"),
    ("Samsung SSD 980 PRO 1TB", None), ("", None),
])
def test_maker_from_model_name(model, maker):
    assert R.maker_of(model) == maker


def test_ssd_detection():
    assert R.is_ssd({"protocol": "nvme"})
    assert R.is_ssd({"protocol": "sata", "rotation_rate": 0})
    assert R.is_ssd({"protocol": "sata", "media_kind": "SSD"})
    assert not R.is_ssd({"protocol": "sata", "rotation_rate": 7200})


def test_nvme_health_score_reasons():
    ok = H.health_score({"protocol": "nvme", "nvme_available_spare": 100, "nvme_available_spare_threshold": 10,
                         "nvme_percentage_used": 3, "nvme_media_errors": 0, "nvme_temperature": 40,
                         "nvme_critical_warning": 0})
    assert ok.score < 0.1 and ok.reason == "이상 없음"
    worn = H.health_score({"protocol": "nvme", "nvme_percentage_used": 100})
    assert worn.score >= 0.8 and "수명" in worn.reason
    errors = H.health_score({"protocol": "nvme", "nvme_media_errors": 4})
    assert errors.score >= 0.8 and "미디어 오류" in errors.reason
    spare = H.health_score({"protocol": "nvme", "nvme_available_spare": 8, "nvme_available_spare_threshold": 10})
    assert spare.score == 1.0
    assert H.health_score({"protocol": "nvme", "nvme_critical_warning": 4}).score == 1.0


def test_sata_rule_score():
    assert H.health_score({"protocol": "sata", "smart_197_raw": 8}).score >= 0.6
    assert H.health_score({"protocol": "sata", "smart_status": "FAILED"}).score == 1.0
    assert H.health_score({"protocol": "sata", "smart_5_raw": 0, "smart_194_raw": 35}).score < 0.1


class _FakeModel:
    """마지막 행의 smart_197_raw가 클수록 위험한 가짜 모델."""

    def predict_proba(self, X):
        p = np.clip(np.nan_to_num(X[:, 0]) / 10, 0, 1)
        return np.column_stack([1 - p, p])


def _registry(tmp_path):
    return R.Registry(models={"HGST": R.ModelSpec(maker="HGST", name="fake", features=["smart_197_raw"],
                                                  tier1=0.3, tier2=0.6, loader=lambda: _FakeModel())},
                      pending={"Toshiba": "팀원 모델 파일 대기"}, health_tier1=0.4, health_tier2=0.8)


def test_hdd_with_model_gets_model_score(tmp_path):
    hist = [{"day": f"2025-10-{d:02d}", "model": "HGST HUH721212ALN604", "protocol": "sata",
             "rotation_rate": 7200, "attributes": [{"id": 197, "normalized": 100, "raw": d}]} for d in range(1, 8)]
    s = score_history(hist, _registry(tmp_path))
    assert s.kind == "model" and s.group == "HGST" and s.risk_score == pytest.approx(0.7)
    assert (s.tier1, s.tier2) == (0.3, 0.6)


def test_ssd_and_unknown_hdd_get_health_score(tmp_path):
    reg = _registry(tmp_path)
    ssd = score_history([{"day": "2026-12-22", "model": "Samsung SSD", "protocol": "nvme",
                          "nvme_percentage_used": 2}], reg)
    assert ssd.kind == "health" and ssd.group == R.HEALTH_GROUP and "모델 대상 아님" in ssd.note
    tosh = score_history([{"day": "2026-12-22", "model": "TOSHIBA MG07ACA14TA", "protocol": "sata",
                           "rotation_rate": 7200, "smart_197_raw": 0}], reg)
    assert tosh.kind == "health" and "모델 파일" in tosh.note
    assert tosh.group == "Toshiba"            # 모델 대기 제조사 HDD는 제조사별로 묶는다 (임계값은 규칙 점수)
    assert (ssd.tier1, ssd.tier2) == (0.4, 0.8)


def test_real_registry_has_hgst_model():
    reg = R.load_registry()
    assert "HGST" in reg.models
    spec = reg.models["HGST"]
    assert len(spec.features) == 98 and spec.tier1 < spec.tier2
    assert set(reg.pending) >= {"Toshiba", "WD", "Seagate"}


# ---------------------------------------------------------------- 수집 서버 연동

def _hdd_payload(raw197: int, serial="HG-1"):
    return {"device": {"name": "/dev/sdb", "type": "sat", "protocol": "ATA"}, "model_name": "HGST HUH721212ALN604",
            "serial_number": serial, "rotation_rate": 7200, "smart_status": {"passed": True},
            "ata_smart_attributes": {"table": [{"id": 197, "value": 100, "raw": {"value": raw197}},
                                               {"id": 9, "value": 98, "raw": {"value": 1000}}]}}


def _nvme_payload():
    return {"device": {"name": "/dev/nvme0", "type": "nvme", "protocol": "NVMe"}, "model_name": "Test NVMe 512GB",
            "serial_number": "NV-1", "nvme_smart_health_information_log": {
                "critical_warning": 0, "temperature": 45, "available_spare": 100, "available_spare_threshold": 10,
                "percentage_used": 70, "media_errors": 0, "power_on_hours": 900}}


def test_collector_scores_each_report(tmp_path):
    from fastapi.testclient import TestClient

    from collector.server import create_app

    client = TestClient(create_app(str(tmp_path / "f.sqlite"), registry=_registry(tmp_path)))
    for day in range(1, 6):   # 재생: 하루씩 sim_date를 붙여 보낸다
        res = client.post("/report", json={"hostname": "REPLAY-01", "sim_date": f"2025-11-0{day}",
                                           "devices": [_hdd_payload(day)]}).json()
        assert res["score_errors"] == [] and res["scores"][0]["kind"] == "model"
    real = client.post("/report", json={"hostname": "LAPTOP-1", "devices": [_nvme_payload()]}).json()
    assert real["scores"][0]["group"] == R.HEALTH_GROUP

    latest = {row["hostname"]: row for row in client.get("/scores").json()["scores"]}
    assert latest["REPLAY-01"]["day"] == "2025-11-05" and latest["REPLAY-01"]["risk_score"] == pytest.approx(0.5)
    assert latest["REPLAY-01"]["source"] == "replay" and latest["LAPTOP-1"]["source"] == "real"
    assert "수명 사용률 70%" in latest["LAPTOP-1"]["reason"]


def test_same_day_reports_keep_one_score_row(tmp_path):
    import sqlite3

    from fastapi.testclient import TestClient

    from collector.server import create_app

    db = tmp_path / "f.sqlite"
    client = TestClient(create_app(str(db), registry=_registry(tmp_path)))
    for raw in (1, 2, 9):
        client.post("/report", json={"hostname": "PC", "collected_at": "2026-12-22T01:00:00Z", "devices": [_hdd_payload(raw)]})
    rows = sqlite3.connect(db).execute("SELECT day, risk_score FROM scores").fetchall()
    assert rows == [("2026-12-22", pytest.approx(0.9))]


def test_score_failure_still_stores_report(tmp_path):
    from fastapi.testclient import TestClient

    from collector.server import create_app

    reg = _registry(tmp_path)
    reg.models["HGST"].loader = lambda: (_ for _ in ()).throw(OSError("모델 파일 손상"))
    client = TestClient(create_app(str(tmp_path / "f.sqlite"), registry=reg))
    res = client.post("/report", json={"hostname": "PC", "devices": [_hdd_payload(1)]}).json()
    assert res["stored"] == 1 and "모델 파일 손상" in res["score_errors"][0]["error"]


# ---------------------------------------------------------------- 리뷰 회귀 테스트

def test_ever_feature_uses_whole_history(tmp_path):
    """_ever는 첫 기록부터 본다: 40일이 넘어도 1일째 값이 남아야 한다."""
    import sqlite3

    from collector.live_scores import _history, init_scores

    conn = sqlite3.connect(tmp_path / "f.sqlite")
    init_scores(conn)
    for d in range(70):
        day = (pd.Timestamp("2025-10-01") + pd.Timedelta(days=d)).date().isoformat()
        rec = {"model": "HGST X", "protocol": "sata", "smart_197_raw": 5 if d == 0 else 0}
        conn.execute("INSERT INTO daily (device_id, day, record_json) VALUES ('D', ?, ?)",
                     (day, __import__("json").dumps(rec)))
    hist = _history(conn, "D", "2025-12-10")   # 그날 앞까지 확정된 기록
    assert len(hist) == 70
    feats = F.build_features(pd.DataFrame(hist), ["smart_197_raw_ever"])
    assert feats["smart_197_raw_ever"].iloc[-1] == 1


def test_late_report_is_scored_without_future_rows(tmp_path):
    from fastapi.testclient import TestClient

    from collector.server import create_app

    client = TestClient(create_app(str(tmp_path / "f.sqlite"), registry=_registry(tmp_path)))
    client.post("/report", json={"hostname": "R", "sim_date": "2025-11-05", "devices": [_hdd_payload(9)]})
    res = client.post("/report", json={"hostname": "R", "sim_date": "2025-11-01", "devices": [_hdd_payload(2)]}).json()
    assert res["scores"][0]["day"] == "2025-11-01" and res["scores"][0]["risk_score"] == pytest.approx(0.2)


@pytest.mark.parametrize("bad", ["2025-13-45", "2025-01-01\nx", "2999-01-01", "어제"])
def test_bad_sim_date_falls_back_to_collected_day(bad):
    from collector.live_scores import report_day

    assert report_day(bad, "2026-12-21T16:00:00Z") == "2026-12-22"


def test_nan_fields_do_not_make_false_alerts():
    nan = float("nan")
    h = H.health_score({"protocol": "nvme", "nvme_critical_warning": nan, "nvme_media_errors": nan,
                        "nvme_percentage_used": 5})
    assert h.score < 0.1 and "nan" not in h.reason


# ---------------------------------------------------------------- 15초 기록과 하루 확정

def _client(tmp_path, registry=None):
    from fastapi.testclient import TestClient

    from collector.server import create_app

    db = tmp_path / "f.sqlite"
    return TestClient(create_app(str(db), registry=registry or _registry(tmp_path))), db


def _post(client, raw, at, serial="HG-1"):
    return client.post("/report", json={"hostname": "PC", "collected_at": at, "devices": [_hdd_payload(raw, serial)]})


def test_every_report_is_kept_and_day_is_finalized_next_day(tmp_path):
    import sqlite3

    client, db = _client(tmp_path)
    for i, raw in enumerate((1, 2, 4)):                     # 2026-12-21 (KST) 하루에 3번
        _post(client, raw, f"2026-12-21T0{i}:00:00Z")
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM readings").fetchone()[0] == 3
    assert conn.execute("SELECT COUNT(*) FROM daily").fetchone()[0] == 0     # 아직 그날이 끝나지 않음
    assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 1    # 일 단위 화면용 최신 1건

    _post(client, 5, "2026-12-22T00:00:00Z")                # 다음 날 첫 보고 → 전날 마지막 보고가 daily로
    daily = conn.execute("SELECT day, record_json, reading_id FROM daily").fetchall()
    last_id = conn.execute("SELECT MAX(id) FROM readings WHERE day = '2026-12-21'").fetchone()[0]
    assert [(d, rid) for d, _, rid in daily] == [("2026-12-21", last_id)]
    assert '"smart_197_raw": 4' in daily[0][1]
    levels = [r[0] for r in conn.execute("SELECT level FROM readings ORDER BY id")]
    assert levels == ["정상", "정상", "주의", "주의"]       # 0.1 0.2 0.4 0.5 / 주의 0.3 위험 0.6


def test_today_score_uses_finalized_past_plus_current_report(tmp_path):
    """오늘 점수 = 확정된 과거 일별 기록 + 방금 받은 보고. 같은 날 앞선 보고는 피처에 섞이지 않는다."""
    import sqlite3

    from collector.live_scores import _history

    client, db = _client(tmp_path)
    _post(client, 3, "2026-12-20T00:00:00Z")
    _post(client, 1, "2026-12-21T00:00:00Z")
    _post(client, 7, "2026-12-21T01:00:00Z")
    hist = _history(sqlite3.connect(db), "PC|HG-1", "2026-12-21")
    assert [h["day"] for h in hist] == ["2026-12-20"]
    assert client.get("/scores").json()["scores"][0]["risk_score"] == pytest.approx(0.7)


def test_late_report_refinalizes_past_day(tmp_path):
    import sqlite3

    client, db = _client(tmp_path)
    _post(client, 1, "2026-12-20T00:00:00Z")
    _post(client, 2, "2026-12-21T00:00:00Z")                # 12-20 확정 (raw 1)
    _post(client, 6, "2026-12-20T05:00:00Z")                # 12-20 보고가 늦게 도착
    _post(client, 2, "2026-12-21T01:00:00Z")                # 다음 보고 때 12-20을 다시 확정
    rec = sqlite3.connect(db).execute("SELECT record_json FROM daily WHERE day = '2026-12-20'").fetchone()[0]
    assert '"smart_197_raw": 6' in rec


def test_server_start_finalizes_days_that_ended_while_off(tmp_path):
    import sqlite3

    client, db = _client(tmp_path)
    _post(client, 1, "2025-01-01T00:00:00Z")                # 그 뒤로 보고 없음
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM daily").fetchone()[0] == 0
    _client(tmp_path)                                       # 서버 다시 시작
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM daily").fetchone()[0] == 1


def test_readings_endpoint_returns_recent_in_order(tmp_path):
    client, _ = _client(tmp_path)
    for i in range(5):
        _post(client, i, f"2026-12-22T00:00:{i * 15:02d}Z")
    out = client.get("/readings/PC|HG-1", params={"limit": 3}).json()["readings"]
    assert [r["smart_197_raw"] for r in out] == [2, 3, 4]
    assert "record_json" not in out[0] and out[-1]["level"] == "주의"


def test_level_boundaries():
    from collector.live_scores import level_of

    assert [level_of(v, 0.3, 0.6) for v in (0.29, 0.3, 0.6)] == ["정상", "주의", "위험"]


def test_weighted_blend():
    class Const:
        def __init__(self, p):
            self.p = p

        def predict_proba(self, X):
            return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])

    spec = R.ModelSpec(maker="HGST", name="blend", features=["a"], tier1=0.1, tier2=0.2,
                       loader=lambda: [Const(1.0), Const(0.0)], weights=[0.9, 0.1])
    assert spec.predict(pd.DataFrame({"a": [0.0]})) == pytest.approx(0.9)
    spec.weights = [1.0]
    with pytest.raises(ValueError):
        spec.predict(pd.DataFrame({"a": [0.0]}))


def test_agent_interval_defaults_to_15_seconds(monkeypatch):
    sys.path.insert(0, str(ROOT / "agent"))
    import smart_agent

    slept = []
    monkeypatch.setattr(smart_agent, "run_once", lambda args: (_ for _ in ()).throw(KeyboardInterrupt))
    monkeypatch.setattr(smart_agent, "load_agent_config", lambda: {})
    monkeypatch.setattr(smart_agent.time, "sleep", slept.append)
    assert smart_agent.DEFAULT_SECONDS == 15
    with pytest.raises(SystemExit):
        smart_agent.main(["--seconds", "0", "--url", "http://x"])


def test_fake_fleet_scenarios():
    """시연용 가상 장비: 구성 20대, 규칙 점수 시나리오가 의도한 등급으로 간다."""
    sys.path.insert(0, str(ROOT / "agent"))
    import fake_fleet as FF
    from parse_smart import normalize_smartctl

    devs = FF.DEVICES
    assert len(devs) == 20 and len({d.serial for d in devs}) == 20
    count = lambda maker: sum(d.maker == maker for d in devs)
    assert (count("HGST"), count("WD"), count("Seagate"), count("Toshiba")) == (6, 6, 6, 2)
    assert {d.scenario for d in devs if d.maker == "Toshiba"} == {FF.NORMAL}
    assert sorted(d.scenario for d in devs if d.scenario != FF.NORMAL) == ["high", "high", "rising", "rising",
                                                                            "watch", "watch"]

    def health(dev, p, tick=0):
        return H.health_score(normalize_smartctl(FF.health_payload(dev, p, tick))).score

    rising = next(d for d in devs if d.scenario == FF.RISING and d.lag == 0)
    path = [health(rising, p / 20, p) for p in range(21)]
    assert path[0] < 0.4 and path[-1] == 1.0                                # 천천히 나빠진다
    assert all(b >= a - 0.03 for a, b in zip(path, path[1:]))               # 온도 흔들림 말고는 계속 오른다
    assert len({round(v, 3) for v in path}) >= 12                           # 계단이 아니라 수치가 계속 바뀐다
    assert 0.4 <= health(rising, 0.3) < 0.8                                 # 중간에 주의 구간을 지난다
    watch = next(d for d in devs if d.scenario == FF.WATCH and d.maker == "WD")
    high = next(d for d in devs if d.scenario == FF.HIGH and d.maker == "Seagate")
    assert all(0.4 <= health(watch, p / 10, p) < 0.8 for p in range(11))
    assert all(health(high, p / 10, p) >= 0.8 for p in range(11))
    for d in devs:
        if d.hgst_source is None and d.scenario == FF.NORMAL:
            assert all(health(d, p / 10, p) < 0.4 for p in range(11)), d.serial
            assert R.maker_of(d.model) == d.maker


def test_fake_fleet_reports_are_marked_sim(tmp_path):
    client, _ = _client(tmp_path)
    client.post("/report", json={"hostname": "SIM-PC01", "agent_version": "fake-fleet-1",
                                 "devices": [_hdd_payload(0, "SIM-HG-01")]})
    client.post("/report", json={"hostname": "PC", "agent_version": "1.0", "devices": [_hdd_payload(0)]})
    sources = {r["hostname"]: r["source"] for r in client.get("/scores").json()["scores"]}
    assert sources == {"SIM-PC01": "sim", "PC": "real"}


def test_fake_fleet_loop_restarts_scenario(monkeypatch):
    """--loop: 끝나면 마지막 상태를 rest만큼 보여 준 뒤 진행률 0부터 다시."""
    sys.path.insert(0, str(ROOT / "agent"))
    import fake_fleet as FF

    seen, sleeps = [], []
    monkeypatch.setattr(FF, "load_hgst_rows", lambda devices: {})
    monkeypatch.setattr(FF, "_send", lambda *a, **k: 0)
    monkeypatch.setattr(FF, "tick_payloads", lambda devices, hgst, p, tick: seen.append(round(p, 2)) or {"H": []})

    def fake_sleep(_):
        sleeps.append(1)
        if len(sleeps) >= 11:
            raise KeyboardInterrupt

    monkeypatch.setattr(FF.time, "sleep", fake_sleep)
    FF.main(["--seconds", "15", "--minutes", "1", "--loop", "--rest", "0.25"])   # 4회 + 쉬기 1회
    assert seen == [0.0, 0.33, 0.67, 1.0, 1.0, 0.0, 0.33, 0.67, 1.0, 1.0, 0.0]


def test_minutes_endpoint_last_report_per_device_minute(tmp_path):
    """GET /minutes: 모든 디스크, 분마다 마지막 보고 한 건. record_json 같은 큰 칸은 없음."""
    from datetime import datetime, timedelta, timezone

    client, _ = _client(tmp_path)
    base = (datetime.now(timezone.utc) - timedelta(minutes=5)).replace(second=0, microsecond=0)
    for sec in (0, 15, 30, 45, 60):
        at = (base + timedelta(seconds=sec)).strftime("%Y-%m-%dT%H:%M:%SZ")
        client.post("/report", json={"hostname": "PC", "agent_version": "1.0", "collected_at": at,
                                     "devices": [_hdd_payload(0, "A"), _hdd_payload(0, "B")]})
    old = (base - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    client.post("/report", json={"hostname": "PC", "collected_at": old, "devices": [_hdd_payload(0, "A")]})
    rows = client.get("/minutes?hours=1").json()["readings"]
    assert sorted((r["device_id"], r["collected_at"][14:19]) for r in rows) == sorted(
        (f"PC|{s}", m) for s in ("A", "B") for m in (base.strftime("%M:45"), (base + timedelta(minutes=1)).strftime("%M:00")))
    assert "record_json" not in rows[0]
    one = client.get("/readings/PC|A?limit=2").json()["readings"]
    assert len(one) == 2 and "record_json" not in one[0]


def test_same_record_reuses_score_without_rerunning_model(tmp_path, monkeypatch):
    """같은 디스크가 같은 값을 다시 보내면 모델을 다시 돌리지 않는다 (무료 서버 부하)."""
    import collector.live_scores as LS

    client, _ = _client(tmp_path)
    calls = []
    real = LS.score_history
    monkeypatch.setattr(LS, "score_history", lambda rows, reg: calls.append(1) or real(rows, reg))
    body = {"hostname": "PC", "agent_version": "1.0", "devices": [_hdd_payload(0, "Z")]}
    first = [client.post("/report", json=body).json() for _ in range(3)]
    assert len(calls) == 1
    changed = {"hostname": "PC", "agent_version": "1.0", "devices": [_hdd_payload(5, "Z")]}
    client.post("/report", json=changed)
    assert len(calls) == 2
    rows = client.get("/readings/PC|Z").json()["readings"]
    assert len(rows) == 4                                      # 기록은 보고마다 그대로 남는다



def test_sata_rule_score_is_continuous_but_keeps_anchors():
    """섹터 수·온도에 따라 서서히 바뀌지만, 주의(0.4)·위험(0.8) 기준점은 예전과 같은 자리."""
    score = lambda **kw: H.health_score({"protocol": "sata", **kw}).score
    assert score(smart_194_raw=35) < 0.1 and score(smart_194_raw=45) > score(smart_194_raw=35)
    assert 0.4 <= score(smart_194_raw=56) < 0.6
    assert 0.6 <= score(smart_197_raw=1) < score(smart_197_raw=10) < score(smart_197_raw=100) < 0.95
    assert score(smart_5_raw=320, smart_197_raw=48) >= 0.8
    assert score(smart_197_raw=100, smart_194_raw=50) > score(smart_197_raw=100, smart_194_raw=35)
    assert score(smart_status="FAILED") == 1.0 and score(smart_197_raw=10_000) <= H.SATA_CAP
