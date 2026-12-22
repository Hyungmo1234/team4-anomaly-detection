"""대시보드가 떠 있는 동안 이 PC 디스크의 SMART를 주기적으로 수집해 수집 서버 DB(data/fleet.sqlite)에 쌓는다.

기존 수집 엔진을 그대로 쓴다: agent/smart_agent.collect_payload (smartctl) → collector/server의 /report 처리
(보고 저장 + 위험 점수 계산). HTTP 서버를 따로 띄우지 않고 같은 프로세스 안에서 FastAPI TestClient로 부른다.

로컬 PC 전용 기능이다. 아래 조건 중 하나라도 안 맞으면 예외 없이 꺼지고, 대시보드는 그대로 뜬다.
- OPS_AUTOCOLLECT가 0/false/off가 아니다
- Streamlit Community Cloud가 아니다
- smartctl 실행 파일이 있다 (SMARTCTL 환경 변수, Windows 기본 설치 경로, PATH)
- DB 폴더에 쓸 수 있고, 다른 대시보드 프로세스가 이미 수집 중이 아니다 (락 파일)
- 수집 엔진 의존성(fastapi, httpx, scoring)을 import할 수 있다 → 백그라운드 스레드에서 확인, 실패하면 상태만 '꺼짐'

주기: OPS_AUTOCOLLECT_INTERVAL(초, 기본 15, 최소 5). 에이전트(smart_agent) 기본 간격과 같다. 첫 수집은 시작 직후 백그라운드에서 한다.
"""

from __future__ import annotations

import atexit
import os
import shutil
import socket
import sys
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AGENT_DIR = REPO / "agent"
LOCK_NAME = ".ops_autocollect.lock"
DEFAULT_INTERVAL = 15
MIN_INTERVAL = 5
WINDOWS_SMARTCTL = Path(r"C:\Program Files\smartmontools\bin\smartctl.exe")
KST = timezone(timedelta(hours=9))

STATE_STARTING, STATE_RUNNING, STATE_ERROR, STATE_OFF = "starting", "running", "error", "off"


@dataclass(frozen=True)
class Status:
    state: str
    last_at: datetime | None = None
    n_drives: int = 0
    message: str = ""


# ---------------------------------------------------------------- 동작 조건 (빠른 검사만, 무거운 import 없음)

def disabled_by_env(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get("OPS_AUTOCOLLECT", "")).strip().lower() in {"0", "false", "off", "no"}


def on_streamlit_cloud(env: dict | None = None, repo: Path = REPO) -> bool:
    env = os.environ if env is None else env
    return env.get("HOSTNAME", "") == "streamlit" or repo.as_posix().startswith("/mount/src")


def find_smartctl(env: dict | None = None) -> str | None:
    env = os.environ if env is None else env
    candidates = [env.get("SMARTCTL", "")]
    if os.name == "nt":
        candidates.append(str(WINDOWS_SMARTCTL))
    candidates.append("smartctl")
    for name in candidates:
        if name and (found := shutil.which(name)):
            return found
    return None


def interval_seconds(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    try:
        value = int(float(env.get("OPS_AUTOCOLLECT_INTERVAL", DEFAULT_INTERVAL)))
    except (TypeError, ValueError):
        value = DEFAULT_INTERVAL
    return max(MIN_INTERVAL, value)


def default_db_path() -> Path:
    return Path(os.environ.get("FLEET_DB", str(REPO / "data" / "fleet.sqlite")))


# ---------------------------------------------------------------- 프로세스 간 락 (여러 대시보드 프로세스가 동시에 수집하지 않게)

class ProcessLock:
    def __init__(self, path: Path):
        self.path = path
        self._handle = None

    def acquire(self) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            handle = open(self.path, "a+b")
        except OSError:
            return False
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass  # 프로세스가 끝나면 OS가 락을 푼다
        finally:
            handle.close()


# ---------------------------------------------------------------- 수집 스레드

class AutoCollector:
    def __init__(self, smartctl: str, db_path: Path, interval: int, lock: ProcessLock):
        self.smartctl = smartctl
        self.db_path = db_path
        self.interval = interval
        self._lock = lock
        self._stop = threading.Event()
        self._guard = threading.Lock()
        self._status = Status(STATE_STARTING, message="첫 수집 준비 중")
        self._thread = threading.Thread(target=self._run, name="ops-autocollect", daemon=True)

    def start(self) -> AutoCollector:
        self._thread.start()
        atexit.register(self.stop)
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2)
        self._lock.release()

    def status(self) -> Status:
        with self._guard:
            return self._status

    def _set(self, **changes) -> None:
        with self._guard:
            self._status = replace(self._status, **changes)

    def _engine(self):
        """수집 엔진을 불러온다. 의존성이 없으면 ImportError."""
        for path in (str(AGENT_DIR), str(REPO)):
            if path not in sys.path:
                sys.path.append(path)
        from fastapi.testclient import TestClient

        import smart_agent
        from collector.server import create_app

        client = TestClient(create_app(str(self.db_path)))
        config = smart_agent.load_agent_config()
        facility = smart_agent.resolve_setting(None, "FACILITY", "facility", smart_agent.DEFAULT_FACILITY, config)
        return client, smart_agent, facility

    def _run(self) -> None:
        try:
            client, agent, facility = self._engine()
        except Exception as exc:  # 의존성 없음 등: 수집만 끄고 대시보드는 계속
            self._set(state=STATE_OFF, message=f"수집 엔진을 불러오지 못함 ({type(exc).__name__})")
            self._lock.release()
            return
        hostname = socket.gethostname()
        while not self._stop.is_set():
            try:
                payload = agent.collect_payload(self.smartctl, hostname, facility)
                resp = client.post("/report", json=payload)
                resp.raise_for_status()
                self._set(state=STATE_RUNNING, last_at=datetime.now(KST),
                          n_drives=len(payload.get("devices") or []), message="")
            except Exception as exc:  # 한 주기가 실패해도 다음 주기에 다시 시도한다
                self._set(state=STATE_ERROR, message=f"{type(exc).__name__}: {exc}"[:120])
            self._stop.wait(self.interval)


def start_if_supported(env: dict | None = None) -> AutoCollector | None:
    """조건이 맞으면 수집 스레드를 시작해 돌려주고, 아니면 None. 예외를 밖으로 던지지 않는다."""
    try:
        if disabled_by_env(env) or on_streamlit_cloud(env):
            return None
        smartctl = find_smartctl(env)
        if smartctl is None:
            return None
        db_path = default_db_path()
        lock = ProcessLock(db_path.parent / LOCK_NAME)
        if not lock.acquire():
            return None  # 쓸 수 없는 폴더이거나 다른 프로세스가 수집 중
        return AutoCollector(smartctl, db_path, interval_seconds(env), lock).start()
    except Exception:  # 자동 수집은 부가 기능: 어떤 이유로든 실패하면 끈다
        return None


def status_text(status: Status | None) -> str | None:
    """머리글 아래 한 줄 표시. 미지원 환경(None)이면 표시하지 않는다."""
    if status is None:
        return None
    if status.state == STATE_STARTING:
        return "SMART 자동 수집 시작 중"
    if status.state == STATE_OFF:
        return f"SMART 자동 수집 꺼짐 · {status.message}"
    last = status.last_at.strftime("%m-%d %H:%M") if status.last_at else "—"
    if status.state == STATE_ERROR:
        return f"SMART 자동 수집 오류 · 마지막 성공 {last} · 다음 주기에 재시도"
    return f"SMART 자동 수집 중 · 마지막 수집 {last} · 드라이브 {status.n_drives}대"
