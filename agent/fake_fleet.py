"""시연용 가상 장비 20대: 15초마다 /report 로 보낸다 (약 20분짜리 시나리오, 끝나면 마지막 상태를 계속 보낸다).

이것은 실제 장비가 아니다. 화면(facility)에 "시연 · 가상 장비"로 표시되고 호스트 이름은 SIM-PC01~10이다.

장비 구성 (가상 PC 10대 × 디스크 2개)
- HGST 6대: 학습 모델(XGBoost) 점수. Backblaze 2025 Q4 실제 기록을 지난 날짜로 먼저 보내(피처용 이력) 두고
  오늘 값을 15초마다 보낸다. 정상 4대, 주의 1대(AAHMGJHH 2025-12-01 기록), 위험 1대(5PHAY0ME 고장일 기록).
- WD 6대 · Seagate 6대 · Toshiba 2대: 모델 파일이 아직 없어 규칙 기반 점수 (주의 0.4 / 위험 0.8).
  WD: 점점 나빠짐 1, 주의 1, 정상 4 / Seagate: 점점 나빠짐 1, 처음부터 위험 1, 정상 4 / Toshiba: 정상 2.
  점점 나빠지는 장비: 정상 → 온도 상승(0.4 주의) → 대기 섹터(0.6) → 재할당 섹터 10+(0.7) → 100+(0.9 위험) → 자가진단 실패(1.0).

실행: py -3 agent\\fake_fleet.py --server http://127.0.0.1:8000
      --prefill 20  이면 지난 20분치 15초 기록을 먼저 한꺼번에 채운다 (화면을 바로 보여 줄 때).
      --loop        시나리오가 끝나면 마지막 상태를 --rest분 보여 준 뒤 지금 시각부터 처음부터 다시 (무한 반복).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY_SET = ROOT / "data" / "replay" / "replay_set.csv.gz"
KST = timezone(timedelta(hours=9))
FACILITY = "시연 · 가상 장비"
AGENT_VERSION = "fake-fleet-1"

NORMAL, WATCH, HIGH, RISING = "normal", "watch", "high", "rising"


@dataclass(frozen=True)
class Device:
    host: str
    maker: str
    model: str
    serial: str
    scenario: str
    hgst_source: tuple[str, str] | None = None   # (Backblaze 시리얼, 마지막 기록일) — HGST만
    lag: float = 0.0                             # 점점 나빠지는 장비: 시작을 늦추는 비율 (0~1)
    base_temp: float = 38.0
    hours: float = 20_000.0


DEVICES = [
    Device("SIM-PC01", "HGST", "", "SIM-HG-01", NORMAL, ("5PHMM1SF", "2025-12-20")),
    Device("SIM-PC01", "WD", "WDC WUH721816ALE6L4", "SIM-WD-01", RISING, lag=0.0, base_temp=41, hours=31_200),
    Device("SIM-PC02", "Seagate", "ST16000NM001G", "SIM-SG-01", HIGH, base_temp=43, hours=41_870),
    Device("SIM-PC02", "Toshiba", "TOSHIBA MG07ACA14TA", "SIM-TS-01", NORMAL, base_temp=36, hours=18_420),
    Device("SIM-PC03", "HGST", "", "SIM-HG-02", HIGH, ("5PHAY0ME", "2025-11-30")),
    Device("SIM-PC03", "WD", "WDC WUH721414ALE6L4", "SIM-WD-02", NORMAL, base_temp=37, hours=22_310),
    Device("SIM-PC04", "Seagate", "ST12000NM0008", "SIM-SG-02", RISING, lag=0.15, base_temp=40, hours=35_660),
    Device("SIM-PC04", "HGST", "", "SIM-HG-03", NORMAL, ("8HKG5SXH", "2025-12-20")),
    Device("SIM-PC05", "WD", "WDC WUH721816ALE6L4", "SIM-WD-03", WATCH, base_temp=42, hours=38_050),
    Device("SIM-PC05", "Seagate", "ST12000NM001G", "SIM-SG-03", NORMAL, base_temp=39, hours=27_940),
    Device("SIM-PC06", "HGST", "", "SIM-HG-04", WATCH, ("AAHMGJHH", "2025-12-01")),
    Device("SIM-PC06", "Toshiba", "TOSHIBA MG08ACA16TE", "SIM-TS-02", NORMAL, base_temp=35, hours=12_760),
    Device("SIM-PC07", "WD", "WDC WUH722222ALE6L4", "SIM-WD-04", NORMAL, base_temp=36, hours=9_880),
    Device("SIM-PC07", "Seagate", "ST14000NM001G", "SIM-SG-04", NORMAL, base_temp=38, hours=30_120),
    Device("SIM-PC08", "HGST", "", "SIM-HG-05", NORMAL, ("5PHRN91D", "2025-12-20")),
    Device("SIM-PC08", "WD", "WDC WUH721414ALE6L4", "SIM-WD-05", NORMAL, base_temp=39, hours=25_400),
    Device("SIM-PC09", "Seagate", "ST16000NM001G", "SIM-SG-05", NORMAL, base_temp=40, hours=16_330),
    Device("SIM-PC09", "HGST", "", "SIM-HG-06", NORMAL, ("8CKS12LL", "2025-12-20")),
    Device("SIM-PC10", "WD", "WDC WUH722626ALE6L4", "SIM-WD-06", NORMAL, base_temp=37, hours=6_210),
    Device("SIM-PC10", "Seagate", "ST12000NM0008", "SIM-SG-06", NORMAL, base_temp=41, hours=44_980),
]


# ---------------------------------------------------------------- 규칙 점수 장비 (WD·Seagate·Toshiba)

def _ramp(p: float, lo: float, hi: float, a: float, b: float) -> float:
    """p가 [lo, hi]를 지나는 동안 a → b."""
    t = min(1.0, max(0.0, (p - lo) / (hi - lo)))
    return a + (b - a) * t


def health_state(dev: Device, p: float, tick: int) -> dict:
    """시나리오 진행률 p(0~1)의 SMART 값. 온도는 조금씩 흔들린다."""
    wobble = 0.8 * math.sin(tick / 3 + len(dev.serial)) + 0.4 * math.sin(tick / 7)
    s = {"temp": dev.base_temp + wobble, "5": 0, "187": 0, "197": 0, "198": 0, "failed": False}
    if dev.scenario == WATCH:
        s.update({"197": 6 + round(2 * math.sin(tick / 9))})     # 대기 섹터 4~8 오르내림 → 0.7대 주의
    elif dev.scenario == HIGH:
        s.update({"5": 312 + tick // 4, "197": 48 + tick // 12, "187": 6})   # 재할당 섹터가 천천히 늘어남 → 0.8대 위험
    elif dev.scenario == RISING:
        q = max(0.0, (p - dev.lag) / (1 - dev.lag))
        s["temp"] = _ramp(q, 0.10, 0.30, dev.base_temp, 57) + wobble   # 55°C 넘으면 0.4 주의
        if q >= 0.35:
            s["197"] = round(_ramp(q, 0.35, 0.55, 1, 9))             # 0.6 → 0.7
        if q >= 0.55:
            s["197"] = round(_ramp(q, 0.55, 0.90, 9, 160))            # 0.7 → 0.86 (서서히)
            s["5"] = round(_ramp(q, 0.55, 0.75, 10, 96))
        if q >= 0.75:
            s["5"] = round(_ramp(q, 0.75, 0.90, 104, 260))            # 위험
        s["failed"] = q >= 0.90                                       # 1.0 자가진단 실패
    return s


def health_payload(dev: Device, p: float, tick: int) -> dict:
    s = health_state(dev, p, tick)
    hours = dev.hours + tick * 15 / 3600
    attrs = [(1, 100, 0), (3, 98, 0), (4, 100, 12), (5, 100 if s["5"] < 50 else 90, s["5"]), (9, 96, round(hours)),
             (12, 100, 41), (187, 100, s["187"]), (188, 100, 0), (193, 99, 1_420),
             (194, max(1, 100 - round(s["temp"])), round(s["temp"])), (197, 100, s["197"]), (198, 100, s["198"]),
             (199, 200, 0)]
    return {"device": {"name": f"/dev/{dev.serial.lower()}", "type": "sat", "protocol": "ATA"},
            "model_name": dev.model, "serial_number": dev.serial, "rotation_rate": 7200,
            "smart_status": {"passed": not s["failed"]},
            "ata_smart_attributes": {"table": [{"id": i, "value": v, "raw": {"value": r}} for i, v, r in attrs]}}


# ---------------------------------------------------------------- HGST (학습 모델) 장비

def load_hgst_rows(devices: list[Device]) -> dict[str, list[dict]]:
    """HGST 장비마다 Backblaze 실제 기록 (마지막 기록일까지, 오래된 것부터)."""
    import pandas as pd

    rows = pd.read_csv(REPLAY_SET)
    rows = rows.astype(object).where(rows.notna(), None)
    out = {}
    for dev in devices:
        if dev.hgst_source is None:
            continue
        serial, last = dev.hgst_source
        part = rows[(rows["serial_number"] == serial) & (rows["date"] <= last)].sort_values("date")
        if part.empty:
            raise SystemExit(f"{REPLAY_SET}에 {serial} 기록이 없습니다")
        out[dev.serial] = part.to_dict("records")
    return out


HGST_TEMP_STEPS = (0, 1, 2, 1, 0, -1, -2, -1)   # 15초마다 온도를 이만큼 흔든다 (8가지라 서버 점수 캐시가 듣는다)


def hgst_payload(dev: Device, row: dict, tick: int | None = None) -> dict:
    table = []
    for key, value in row.items():
        if key.startswith("smart_") and key.endswith("_raw") and value is not None:
            attr_id = int(key.split("_")[1])
            if attr_id == 194 and tick is not None:
                value = value + HGST_TEMP_STEPS[tick % len(HGST_TEMP_STEPS)]
            entry = {"id": attr_id, "raw": {"value": value}}
            if row.get(f"smart_{attr_id}_normalized") is not None:
                entry["value"] = row[f"smart_{attr_id}_normalized"]
            table.append(entry)
    return {"device": {"name": f"/dev/{dev.serial.lower()}", "type": "sat", "protocol": "ATA"},
            "model_name": row["model"], "serial_number": dev.serial, "rotation_rate": 7200,
            "smart_status": {"passed": True}, "ata_smart_attributes": {"table": table}}


# ---------------------------------------------------------------- 보내기

def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def post(server: str, body: dict, timeout: float = 30) -> dict:
    req = urllib.request.Request(server.rstrip("/") + "/report", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def _send(server: str, host: str, devices: list[dict], at: datetime) -> int:
    body = {"hostname": host, "facility": FACILITY, "agent_version": AGENT_VERSION,
            "collected_at": _utc(at), "devices": devices}
    try:
        return len(post(server, body).get("score_errors", []))
    except (urllib.error.URLError, OSError) as exc:
        print(f"  {host}: 전송 실패 {exc}")
        return len(devices)


def send_history(server: str, devices: list[Device], hgst: dict[str, list[dict]], now: datetime) -> None:
    """HGST 장비의 지난 기록을 어제까지의 날짜로 하루 1건씩 보낸다 (모델의 7·30일 피처용)."""
    for dev in devices:
        rows = hgst.get(dev.serial)
        if not rows:
            continue
        past = rows[:-1]
        for k, row in enumerate(past):
            day = (now - timedelta(days=len(past) - k)).replace(hour=12, minute=0, second=0, microsecond=0)
            _send(server, dev.host, [hgst_payload(dev, row)], day)
        print(f"  {dev.serial}: 지난 기록 {len(past)}일 (Backblaze {dev.hgst_source[0]}) 전송")


def tick_payloads(devices: list[Device], hgst: dict[str, list[dict]], p: float, tick: int) -> dict[str, list[dict]]:
    by_host: dict[str, list[dict]] = {}
    for dev in devices:
        payload = hgst_payload(dev, hgst[dev.serial][-1], tick) if dev.serial in hgst else health_payload(dev, p, tick)
        by_host.setdefault(dev.host, []).append(payload)
    return by_host


def run(args) -> None:
    devices = DEVICES
    hgst = load_hgst_rows(devices)
    now = datetime.now(KST)
    ticks = max(2, round(args.minutes * 60 / args.seconds))
    prefill = min(ticks, round(args.prefill * 60 / args.seconds))
    start = now - timedelta(seconds=prefill * args.seconds)
    print(f"가상 장비 {len(devices)}대 · PC {len({d.host for d in devices})}대 · {args.seconds:g}초 간격 · "
          f"시나리오 {args.minutes:g}분({ticks}회) → {args.server}")
    send_history(args.server, devices, hgst, start)
    rest = max(1, round(args.rest * 60 / args.seconds)) if args.loop else 0
    tick = 0
    while True:
        cycle, pos = divmod(tick, ticks + rest) if args.loop else (0, tick)
        p = min(1.0, pos / (ticks - 1))
        at = start + timedelta(seconds=tick * args.seconds)
        errors = sum(_send(args.server, host, payloads, at)
                     for host, payloads in tick_payloads(devices, hgst, p, tick).items())
        if tick < prefill:
            if tick + 1 == prefill:
                print(f"지난 {args.prefill:g}분 기록 {prefill}회 채움")
        else:
            label = "시나리오 끝, 마지막 상태 유지" if p >= 1 else f"진행 {p:.0%}"
            if args.loop:
                label = f"{cycle + 1}회차 · {label}"
            print(f"[{tick + 1}] {datetime.now(KST):%H:%M:%S} {label}" + (f" · 오류 {errors}" if errors else ""))
            if p >= 1 and not args.hold and not args.loop:
                return
            wait = (at + timedelta(seconds=args.seconds) - datetime.now(KST)).total_seconds()
            time.sleep(max(0.0, wait))
        tick += 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="시연용 가상 장비 20대를 15초마다 보낸다.")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--seconds", type=float, default=15.0, help="보고 간격(초)")
    parser.add_argument("--minutes", type=float, default=20.0, help="시나리오 길이(분). 점점 나빠지는 장비가 이 시간 동안 위험까지 간다")
    parser.add_argument("--prefill", type=float, default=0.0, help="시작 전에 지난 몇 분치 기록을 한꺼번에 채울지")
    parser.add_argument("--no-hold", dest="hold", action="store_false", help="시나리오가 끝나면 멈춘다 (기본: 마지막 상태를 계속 보냄)")
    parser.add_argument("--loop", action="store_true", help="끝나면 처음부터 다시 (무한 반복)")
    parser.add_argument("--rest", type=float, default=1.0, help="--loop: 다시 시작하기 전 마지막 상태를 보여 줄 시간(분)")
    args = parser.parse_args(argv)
    if args.seconds <= 0 or args.minutes <= 0 or args.prefill < 0 or args.rest < 0:
        parser.error("간격·길이는 0보다 커야 합니다")
    try:
        run(args)
    except KeyboardInterrupt:
        print("중단했습니다.")


if __name__ == "__main__":
    main()
