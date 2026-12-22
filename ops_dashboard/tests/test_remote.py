"""원격 수집 서버(COLLECTOR_URL) 연동: 주소 읽기, /scores 조회, 실패·빈 응답 시 폴백."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from dashboard import live as L

TODAY = pd.Timestamp("2026-12-22")


def _row(**kw):
    base = {"device_id": "PC|S", "day": "2026-12-22", "received_at": "2026-12-22T00:00:00Z", "hostname": "PC",
            "facility": "", "source": "real", "grp": "건강 점수", "maker": None, "model": "NVMe X", "serial": "S",
            "kind": "health", "risk_score": 0.1, "tier1": 0.4, "tier2": 0.8, "reason": "이상 없음",
            "note": "SSD/NVMe", "nvme_power_on_hours": 600.0, "smart_5_raw": None, "smart_187_raw": None,
            "smart_197_raw": None, "smart_198_raw": None, "smart_9_raw": None}
    return {**base, **kw}


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch):
    L._remote_cache.update(url=None, at=0.0, raw=None, failed_at=None)
    monkeypatch.delenv("COLLECTOR_URL", raising=False)


@pytest.fixture
def server():
    state = {"body": {"scores": [_row()]}, "status": 200, "hits": 0}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            state["hits"] += 1
            if self.path != "/scores" or state["status"] != 200:
                self.send_response(state["status"] if self.path == "/scores" else 404)
                self.end_headers()
                return
            data = state["body"] if isinstance(state["body"], bytes) else json.dumps(state["body"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def test_url_from_env_strips_slash(monkeypatch):
    monkeypatch.setenv("COLLECTOR_URL", " https://team4-smart-collector.onrender.com/ ")
    assert L.collector_url() == "https://team4-smart-collector.onrender.com"


def test_url_empty_without_setting_or_secrets():
    assert L.collector_url({}) == ""
    assert L.collector_url({"COLLECTOR_URL": "not-a-url"}) == ""


def test_url_from_secrets(monkeypatch):
    import sys
    import types
    fake = types.SimpleNamespace(secrets={"COLLECTOR_URL": "https://x.onrender.com/"})
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    assert L.collector_url({}) == "https://x.onrender.com"


def test_remote_ok(server):
    got = L.remote_frames(server["url"], TODAY)
    assert got is not None
    scores, fleet, config, meta = got
    assert len(scores) == 1 and meta["source"] == "live" and meta["remote"] is True
    assert meta["db"] == server["url"]


def test_remote_trailing_slash_url(server):
    assert L.fetch_remote_scores(server["url"] + "/") is not None


def test_remote_empty_falls_back(server):
    server["body"] = {"scores": []}
    assert L.remote_frames(server["url"], TODAY) is None


def test_remote_error_falls_back(server):
    server["status"] = 503
    assert L.remote_frames(server["url"], TODAY) is None


def test_remote_bad_json_falls_back(server):
    server["body"] = b"<html>sleeping</html>"
    assert L.remote_frames(server["url"], TODAY) is None


def test_remote_unreachable_falls_back():
    assert L.remote_frames("http://127.0.0.1:9", TODAY) is None


def test_remote_bad_rows_fall_back(server):
    server["body"] = {"scores": [{"unexpected": 1}]}
    assert L.remote_frames(server["url"], TODAY) is None


def test_failure_keeps_last_good_and_backs_off(server):
    assert L.remote_frames(server["url"], TODAY) is not None
    server["status"] = 503
    got = L.remote_frames(server["url"], TODAY)   # 잠깐 실패해도 마지막 성공 결과 유지
    assert got is not None and len(got[0]) == 1
    hits = server["hits"]
    L.remote_frames(server["url"], TODAY)          # 재시도 대기 중이라 다시 부르지 않는다
    assert server["hits"] == hits


# ---------------------------------------------------------------- Streamlit Cloud 기본 주소 (Secrets 없이 Render 연결)

def _cloud(monkeypatch, on: bool):
    from dashboard import autocollect as AC

    monkeypatch.setattr(AC, "on_streamlit_cloud", lambda *a, **k: on)


def _no_secrets(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "streamlit", types.SimpleNamespace(secrets={}))


def test_cloud_default_url_without_env_or_secrets(monkeypatch):
    _no_secrets(monkeypatch)
    _cloud(monkeypatch, True)
    assert L.collector_url({}) == L.DEFAULT_COLLECTOR_URL == "https://team4-smart-collector.onrender.com"


def test_local_without_setting_stays_off(monkeypatch):
    _no_secrets(monkeypatch)
    _cloud(monkeypatch, False)
    assert L.collector_url({}) == ""


def test_cloud_default_can_be_turned_off(monkeypatch):
    _no_secrets(monkeypatch)
    _cloud(monkeypatch, True)
    for value in ("off", "OFF", " 0 ", "false"):
        assert L.collector_url({"COLLECTOR_URL": value}) == ""


def test_env_and_secrets_keep_priority_on_cloud(monkeypatch):
    import sys
    import types

    _cloud(monkeypatch, True)
    _no_secrets(monkeypatch)
    assert L.collector_url({"COLLECTOR_URL": "https://env.example/"}) == "https://env.example"
    monkeypatch.setitem(sys.modules, "streamlit", types.SimpleNamespace(secrets={"COLLECTOR_URL": "https://sec.example/"}))
    assert L.collector_url({}) == "https://sec.example"
    assert L.collector_url({"COLLECTOR_URL": "off"}) == ""   # 환경 변수 off는 secrets보다 우선


def test_cloud_detection_uses_autocollect(monkeypatch):
    """실제 클라우드 판별(HOSTNAME=streamlit)로도 기본 주소가 잡힌다."""
    _no_secrets(monkeypatch)
    monkeypatch.setenv("HOSTNAME", "streamlit")
    assert L.collector_url({}) == L.DEFAULT_COLLECTOR_URL
    monkeypatch.setenv("HOSTNAME", "my-pc")
    assert L.collector_url({}) == ""


def test_cold_start_recovers_on_later_refresh(server, monkeypatch):
    """무료 플랜 콜드스타트: 첫 조회는 실패(시연 데이터), 60초 재시도 대기 뒤 서버가 깨어 있으면 다시 받아 온다."""
    server["status"] = 503          # 잠든 서버처럼 실패
    assert L.remote_scores(server["url"], now=1000.0) is None
    server["status"] = 200          # 서버가 깨어남
    hits = server["hits"]
    assert L.remote_scores(server["url"], now=1030.0) is None   # 대기 중: 부르지 않고 바로 돌아온다 (화면을 막지 않음)
    assert server["hits"] == hits
    got = L.remote_scores(server["url"], now=1000.0 + L.REMOTE_RETRY_SECONDS)
    assert got is not None and len(got) == 1
    assert L.REMOTE_RETRY_SECONDS <= 60.0
