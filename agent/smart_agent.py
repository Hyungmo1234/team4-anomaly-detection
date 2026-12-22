"""시설 PC에서 smartctl을 돌려 중앙 수집 서버로 보냅니다.

Python 3.10+ 와 표준 라이브러리만 필요합니다.
Windows 기본 smartctl 경로는 C:\\Program Files\\smartmontools\\bin\\smartctl.exe 입니다.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from parse_smart import parse_scan_line

DEFAULT_SMARTCTL = r"C:\Program Files\smartmontools\bin\smartctl.exe"
DEFAULT_URL = "http://192.168.50.162:8000"
DEFAULT_FACILITY = "미지정"
DEFAULT_SECONDS = 15.0   # 실시간 관제: 15초마다 보고
BUFFER_LIMIT = 500
AGENT_VERSION = "0.2.0"
CONFIG_NAME = "agent_config.json"


def config_path() -> Path:
    return Path(__file__).resolve().parent / CONFIG_NAME


def load_agent_config(path: Path | None = None) -> dict:
    target = path or config_path()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_agent_config(facility: str, url: str, path: Path | None = None) -> Path:
    target = path or config_path()
    payload = {"facility": facility, "url": url}
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def resolve_setting(cli: str | None, env_name: str, config_key: str, fallback: str, config: dict | None = None) -> str:
    if cli:
        return cli
    env = os.environ.get(env_name)
    if env:
        return env
    stored = (config if config is not None else load_agent_config()).get(config_key)
    if isinstance(stored, str) and stored.strip():
        return stored.strip()
    return fallback


def log(message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {message}"
    print(line, file=sys.stderr, flush=True)
    try:
        path = Path.home() / ".hdd-smart-agent" / "agent.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size > 200_000:
            tail = path.read_text(encoding="utf-8", errors="replace")[-100_000:]
            path.write_text(tail, encoding="utf-8")
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        return


def resolve_smartctl(explicit: str | None) -> str:
    if explicit:
        return explicit
    env = os.environ.get("SMARTCTL")
    if env:
        return env
    if os.name == "nt" and os.path.exists(DEFAULT_SMARTCTL):
        return DEFAULT_SMARTCTL
    return "smartctl"


def buffer_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    return Path.home() / ".hdd-smart-agent" / "buffer.jsonl"


def read_buffer(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            log("버퍼에서 깨진 줄을 건너뜁니다.")
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def write_buffer(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = rows[-BUFFER_LIMIT:]
    if not kept:
        if path.exists():
            path.unlink()
        return
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept)
    path.write_text(text, encoding="utf-8")


def scan_devices(smartctl: str) -> list[tuple[str, str | None]]:
    completed = subprocess.run(
        [smartctl, "--scan"],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if completed.returncode != 0:
        log(f"smartctl --scan 종료 코드 {completed.returncode}: {(completed.stderr or '').strip()}")
    devices = []
    for line in (completed.stdout or "").splitlines():
        parsed = parse_scan_line(line)
        if parsed:
            devices.append(parsed)
    return devices


def read_device(smartctl: str, device: str, dtype: str | None) -> dict | None:
    command = [smartctl, "-a", "--json"]
    if dtype:
        command.extend(["-d", dtype])
    command.append(device)
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"{device} 읽기 실패: {exc}")
        return None
    if not completed.stdout.strip():
        log(f"{device} JSON이 비었습니다. {(completed.stderr or '').strip()}")
        return None
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        log(f"{device} JSON 해석 실패. smartmontools 7.x 인지 확인하세요.")
        return None
    if not isinstance(payload, dict):
        log(f"{device} JSON 객체가 아닙니다.")
        return None
    if completed.returncode != 0:
        log(f"{device} smartctl 종료 코드 {completed.returncode}. 받은 JSON은 그대로 보냅니다.")
    return payload


def uptime_seconds() -> float | None:
    if os.name == "nt":
        try:
            return float(ctypes.windll.kernel32.GetTickCount64()) / 1000.0
        except (AttributeError, OSError):
            return None
    try:
        return float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def disk_usage_rows() -> list[dict]:
    paths = [f"{letter}:\\" for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] if os.name == "nt" else ["/"]
    rows = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
        except OSError:
            continue
        rows.append({"path": path, "total": usage.total, "used": usage.used, "free": usage.free})
    return rows


def host_info(hostname: str) -> dict:
    return {
        "hostname": hostname,
        "os": platform.platform(),
        "os_version": platform.version(),
        "python": platform.python_version(),
        "agent_version": AGENT_VERSION,
        "uptime_sec": uptime_seconds(),
        "disks": disk_usage_rows(),
    }


def collect_payload(smartctl: str, hostname: str, facility: str) -> dict:
    devices = []
    try:
        found = scan_devices(smartctl)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"smartctl을 실행하지 못했습니다 ({smartctl}): {exc}")
        found = []
    if not found:
        log("스캔된 디스크가 없습니다. smartmontools 설치와 권한을 확인하세요. 관리자 권한 없이도 다음 주기에 다시 시도합니다.")
    for device, dtype in found:
        payload = read_device(smartctl, device, dtype)
        if payload is not None:
            devices.append(payload)
    return {
        "hostname": hostname,
        "facility": facility,
        "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "agent_version": AGENT_VERSION,
        "host": host_info(hostname),
        "devices": devices,
    }


def post_json(url: str, payload: dict, timeout: float = 15.0) -> None:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/report",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response.read()


def flush_buffer(url: str, path: Path) -> None:
    rows = read_buffer(path)
    if not rows:
        return
    kept = list(rows)
    sent = 0
    for index, row in enumerate(rows):
        try:
            post_json(url, row)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log(f"버퍼 재전송 실패, 나머지를 남깁니다: {exc}")
            kept = rows[index:]
            break
        sent += 1
        kept = rows[index + 1 :]
    write_buffer(path, kept)
    if sent:
        log(f"버퍼 {sent}건을 보냈습니다.")


def send_or_buffer(url: str, payload: dict, path: Path) -> None:
    try:
        flush_buffer(url, path)
        post_json(url, payload)
        log(f"보고 {len(payload.get('devices') or [])}대 -> {url}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        rows = read_buffer(path)
        rows.append(payload)
        write_buffer(path, rows)
        log(f"수집 서버에 닿지 않아 버퍼에 넣었습니다 ({len(rows)}건): {exc}")


def run_once(args: argparse.Namespace) -> None:
    payload = collect_payload(resolve_smartctl(args.smartctl), args.hostname, args.facility)
    send_or_buffer(args.url, payload, buffer_path(args.buffer))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SMART를 중앙 수집 서버로 보냅니다.")
    parser.add_argument("--url", default=None)
    parser.add_argument("--facility", default=None)
    parser.add_argument("--hostname", default=socket.gethostname())
    parser.add_argument("--smartctl", default=None, help="smartctl 실행 파일. 기본은 Windows 설치 경로 또는 PATH")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help=f"보고 간격(초). 기본 {DEFAULT_SECONDS:g}")
    parser.add_argument("--interval", type=float, default=None, help="보고 간격(분). 주면 --seconds 대신 쓴다")
    parser.add_argument("--once", action="store_true", help="한 번만 보내고 끝냅니다.")
    parser.add_argument("--buffer", default=None, help="서버가 안 될 때 쌓아 두는 jsonl")
    args = parser.parse_args(argv)
    stored = load_agent_config()
    args.url = resolve_setting(args.url, "FLEET_URL", "url", DEFAULT_URL, stored).strip().rstrip("/")
    args.facility = resolve_setting(args.facility, "FACILITY", "facility", DEFAULT_FACILITY, stored)
    seconds = args.interval * 60 if args.interval is not None else args.seconds
    if seconds <= 0:
        parser.error("보고 간격은 0보다 커야 합니다.")
    log(f"호스트 {args.hostname}, 설비 {args.facility}, 서버 {args.url}, 간격 {seconds:g}초, "
        f"smartctl {resolve_smartctl(args.smartctl)}")
    while True:
        started = time.monotonic()
        try:
            run_once(args)
        except Exception as exc:  # 한 주기가 죽어도 다음 주기를 계속한다.
            log(f"수집 주기 오류: {exc}")
        if args.once:
            return 0
        time.sleep(max(0.0, seconds - (time.monotonic() - started)))   # 수집에 걸린 시간만큼 덜 쉰다


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("중단했습니다.")
        raise SystemExit(0)
