"""SMART 자동 수집: 미지원 환경에서 조용히 꺼지는지, 상태 문구, 프로세스 락."""

from datetime import datetime

from dashboard import autocollect as AC
from dashboard import data as D


def test_disabled_by_env_flag():
    assert AC.disabled_by_env({"OPS_AUTOCOLLECT": "0"})
    assert AC.disabled_by_env({"OPS_AUTOCOLLECT": "off"})
    assert not AC.disabled_by_env({})


def test_streamlit_cloud_detected_by_hostname_or_mount_path(tmp_path):
    assert AC.on_streamlit_cloud({"HOSTNAME": "streamlit"}, repo=tmp_path)
    assert not AC.on_streamlit_cloud({}, repo=tmp_path)


def test_no_smartctl_returns_none(monkeypatch):
    monkeypatch.setattr(AC.shutil, "which", lambda name: None)
    assert AC.find_smartctl({}) is None
    assert AC.start_if_supported({}) is None


def test_cloud_never_starts_even_with_smartctl(monkeypatch):
    monkeypatch.setattr(AC.shutil, "which", lambda name: "/usr/sbin/smartctl")
    assert AC.start_if_supported({"HOSTNAME": "streamlit"}) is None


def test_start_failure_is_swallowed(monkeypatch):
    def boom(env=None):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(AC, "find_smartctl", boom)
    assert AC.start_if_supported({}) is None


def test_interval_has_floor_and_default():
    assert AC.interval_seconds({}) == AC.DEFAULT_INTERVAL
    assert AC.interval_seconds({"OPS_AUTOCOLLECT_INTERVAL": "5"}) == AC.MIN_INTERVAL
    assert AC.interval_seconds({"OPS_AUTOCOLLECT_INTERVAL": "abc"}) == AC.DEFAULT_INTERVAL


def test_status_text():
    assert AC.status_text(None) is None
    running = AC.Status(AC.STATE_RUNNING, last_at=datetime(2026, 12, 22, 9, 5), n_drives=3)
    assert AC.status_text(running) == "SMART 자동 수집 중 · 마지막 수집 12-22 09:05 · 드라이브 3대"
    assert "꺼짐" in AC.status_text(AC.Status(AC.STATE_OFF, message="엔진 없음"))
    assert "재시도" in AC.status_text(AC.Status(AC.STATE_ERROR))


def test_process_lock_is_exclusive(tmp_path):
    first, second = AC.ProcessLock(tmp_path / "x.lock"), AC.ProcessLock(tmp_path / "x.lock")
    assert first.acquire()
    assert not second.acquire()
    first.release()
    assert second.acquire()
    second.release()


def test_engine_import_failure_turns_off_quietly(monkeypatch, tmp_path):
    lock = AC.ProcessLock(tmp_path / "x.lock")
    assert lock.acquire()
    collector = AC.AutoCollector("smartctl", tmp_path / "fleet.sqlite", 60, lock)

    def no_engine():
        raise ImportError("fastapi")

    monkeypatch.setattr(collector, "_engine", no_engine)
    collector._run()
    assert collector.status().state == AC.STATE_OFF
    assert AC.ProcessLock(tmp_path / "x.lock").acquire()   # 락을 풀어 둔다


def test_ensure_data_falls_back_to_temp_when_not_writable(monkeypatch, tmp_path):
    config = D.load_config()
    calls = []

    def fake_generate(cfg, out_dir):
        calls.append(out_dir)
        if out_dir == tmp_path / "readonly":
            raise PermissionError("read-only")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / D.SCORES_PATH.name).write_bytes(b"")
        (out_dir / D.FLEET_PATH.name).write_bytes(b"")

    import dashboard.sample as sample

    monkeypatch.setattr(sample, "generate_demo", fake_generate)
    monkeypatch.setattr(D.tempfile, "gettempdir", lambda: str(tmp_path / "tmp"))
    used = D.ensure_data(config, tmp_path / "readonly")
    assert used == tmp_path / "tmp" / "ops_dashboard_data"
    assert D.ensure_data(config, used) == used   # 이미 있으면 다시 만들지 않는다
    assert len(calls) == 2
