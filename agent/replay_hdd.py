"""Backblaze HGST 실제 기록을 '가상 PC'처럼 수집 서버에 재생한다 (시연용 HDD 갈래).

  make : 고장 디스크·정상 디스크를 골라 재생 세트(data/replay/)를 만든다. 고장 디스크는 우리 모델이
         고장 전에 잡은 것과 놓친 것을 함께 넣는다 (잘 맞는 것만 고르지 않는다).
  run  : 세트를 하루치씩 POST /report 로 보낸다. 처음 warmup일은 바로, 그다음은 interval초마다 하루.
         보고에는 sim_date(원래 기록 날짜)가 붙어서, 서버는 그 날짜 기준으로 7·30일 피처를 만든다.

  python agent/replay_hdd.py make
  python agent/replay_hdd.py run --server http://127.0.0.1:8000 --interval 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "hgst" / "2025_Q4_HGST.csv.gz"
OUT_DIR = ROOT / "data" / "replay"
SET_NAME, META_NAME = "replay_set.csv.gz", "replay_meta.json"
CHUNK = 500_000


# ---------------------------------------------------------------- make

def _drive_table(src: Path):
    import pandas as pd

    base = pd.read_csv(src, usecols=["date", "serial_number", "model", "failure"], parse_dates=["date"])
    g = base.groupby("serial_number")
    table = g.agg(model=("model", "last"), first=("date", "min"), last=("date", "max"), failed=("failure", "max"))
    return table.reset_index()


def _rows_for(src: Path, serials: set[str], first, end):
    import pandas as pd

    parts = []
    for chunk in pd.read_csv(src, chunksize=CHUNK, parse_dates=["date"]):
        parts.append(chunk[chunk["serial_number"].isin(serials) & chunk["date"].between(first, end)])
    return pd.concat(parts).sort_values(["serial_number", "date"]).reset_index(drop=True)


def _offline_scores(rows, start):
    """후보 디스크마다 재생 구간 최고 점수와 첫 경보일 (서버와 같은 코드로 계산)."""
    sys.path.insert(0, str(ROOT))
    from scoring.features import build_features
    from scoring.registry import load_registry

    spec = load_registry().models["HGST"]
    out = {}
    for serial, part in rows.groupby("serial_number", sort=False):
        part = part.reset_index(drop=True)
        risk = spec.predict_rows(build_features(part, spec.features))   # 피처가 과거 방향이라 행마다 그날 점수와 같다
        shown = [(d, r) for d, r in zip(part["date"], risk) if d >= start]
        alarm = next((d for d, r in shown if r >= spec.tier1), None)
        out[serial] = {"peak": max(r for _, r in shown) if shown else 0.0,
                       "first_alert": alarm.date().isoformat() if alarm is not None else None}
    return out, spec


def cmd_make(args) -> None:
    import numpy as np
    import pandas as pd

    end = pd.Timestamp(args.end)
    start = end - pd.Timedelta(days=args.days - 1)
    first = start - pd.Timedelta(days=args.warmup)
    drives = _drive_table(args.src)
    failed = drives[(drives["failed"] == 1) & drives["last"].between(start + pd.Timedelta(days=10), end)
                    & (drives["first"] <= first)]
    healthy = drives[(drives["failed"] == 0) & (drives["first"] <= first) & (drives["last"] >= end)]
    rng = np.random.default_rng(args.seed)
    print(f"재생 구간 {start.date()} ~ {end.date()} (warmup {first.date()}~), 고장 후보 {len(failed)}대")
    cand = _rows_for(args.src, set(failed["serial_number"]), first, end)
    offline, spec = _offline_scores(cand, start)
    caught = [s for s in failed["serial_number"] if offline[s]["first_alert"]]
    missed = [s for s in failed["serial_number"] if not offline[s]["first_alert"]]
    # 시연에서 점수가 오르는 모습이 보이도록, 재생 시작 후 rise_after일 이후에 첫 경보가 난 디스크를 먼저 고른다
    rise_from = (start + pd.Timedelta(days=args.rise_after)).date().isoformat()
    rising = [s for s in caught if offline[s]["first_alert"] >= rise_from]
    early = [s for s in caught if s not in rising]
    print(f"  모델(주의 기준 {spec.tier1}) 고장 전 경보: {len(caught)}대 (구간 중 새로 경보 {len(rising)}대) / 놓침: {len(missed)}대")
    pick_c = (list(rng.permutation(rising)) + list(rng.permutation(early)))[: args.fail]
    pick_f = pick_c + list(rng.permutation(missed)[: args.missed])
    pick_h = list(rng.permutation(healthy["serial_number"].to_numpy())[: args.normal])
    rows = pd.concat([cand[cand["serial_number"].isin(pick_f)],
                      _rows_for(args.src, set(pick_h), first, end)], ignore_index=True)
    h_scores, _ = _offline_scores(rows[rows["serial_number"].isin(pick_h)], start)
    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out / SET_NAME, index=False, compression="gzip")
    info = {"source": str(args.src.name), "start": str(start.date()), "end": str(end.date()), "warmup_from": str(first.date()),
            "model": spec.name, "tier1": spec.tier1, "tier2": spec.tier2,
            "failed": {s: {**offline[s], "fail_date": str(failed.set_index("serial_number").loc[s, "last"].date())} for s in pick_f},
            "healthy": {s: h_scores[s] for s in pick_h}}
    (args.out / META_NAME).write_text(json.dumps(info, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"저장: {args.out / SET_NAME} ({len(rows):,}행, 고장 {len(pick_f)}대 + 정상 {len(pick_h)}대)")
    for s in pick_f:
        print(f"  고장 {s}: 고장일 {info['failed'][s]['fail_date']}, 첫 경보 {offline[s]['first_alert']}, 최고 {offline[s]['peak']:.3f}")
    print(f"  정상 디스크 중 경보가 나는 것: {sum(1 for v in h_scores.values() if v['first_alert'])}대")


# ---------------------------------------------------------------- run

def smartctl_like(row: dict) -> dict:
    """Backblaze 한 행을 smartctl --json 모양으로 바꾼다 (수집 서버 파서가 그대로 읽게)."""
    table = []
    for key, value in row.items():
        if not key.startswith("smart_") or not key.endswith("_raw") or value is None:
            continue
        attr_id = int(key.split("_")[1])
        entry = {"id": attr_id, "raw": {"value": value}}
        norm = row.get(f"smart_{attr_id}_normalized")
        if norm is not None:
            entry["value"] = norm
        table.append(entry)
    return {"device": {"name": f"/dev/{row['serial_number']}", "type": "sat", "protocol": "ATA"},
            "model_name": row["model"], "serial_number": row["serial_number"], "rotation_rate": 7200,
            "smart_status": {"passed": True}, "ata_smart_attributes": {"table": table}}


def _post(server: str, body: dict, timeout: float = 30) -> dict:
    req = urllib.request.Request(server.rstrip("/") + "/report", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.loads(res.read().decode("utf-8"))


def _hosts(serials: list[str], per_host: int, seed: int) -> dict[str, str]:
    import numpy as np

    order = list(np.random.default_rng(seed).permutation(sorted(serials)))
    return {s: f"REPLAY-{i // per_host + 1:02d}" for i, s in enumerate(order)}


def cmd_run(args) -> None:
    import pandas as pd

    rows = pd.read_csv(args.set, parse_dates=["date"])
    rows = rows.astype(object).where(rows.notna(), None)
    host_of = _hosts(rows["serial_number"].unique().tolist(), args.per_host, args.seed)
    days = sorted(rows["date"].unique())
    print(f"재생 {len(days)}일 · 디스크 {len(host_of)}대 · 가상 PC {len(set(host_of.values()))}대 → {args.server}")
    for i, day in enumerate(days):
        today = rows[rows["date"] == day]
        sim_date = pd.Timestamp(day).date().isoformat()
        errors = 0
        for host, part in today.groupby(today["serial_number"].map(host_of)):
            body = {"hostname": host, "facility": args.facility, "sim_date": sim_date, "agent_version": "replay-1",
                    "collected_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "devices": [smartctl_like(r) for r in part.to_dict("records")]}
            try:
                res = _post(args.server, body)
                errors += len(res.get("score_errors", []))
            except (urllib.error.URLError, OSError) as exc:
                print(f"  {sim_date} {host}: 전송 실패 {exc}")
                errors += 1
        print(f"[{i + 1}/{len(days)}] {sim_date} 디스크 {len(today)}대 전송" + (f" · 오류 {errors}" if errors else ""))
        if i + 1 >= args.warmup and i + 1 < len(days):
            time.sleep(args.interval)


def main() -> None:
    ap = argparse.ArgumentParser(description="Backblaze HGST 기록 재생 에이전트")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="재생 세트 만들기")
    mk.add_argument("--src", type=Path, default=SRC)
    mk.add_argument("--out", type=Path, default=OUT_DIR)
    mk.add_argument("--end", default="2025-12-20", help="재생 마지막 날")
    mk.add_argument("--days", type=int, default=40, help="화면에 보일 재생 일수")
    mk.add_argument("--warmup", type=int, default=30, help="피처용 앞선 기록 일수")
    mk.add_argument("--fail", type=int, default=3, help="모델이 고장 전에 잡은 고장 디스크 수")
    mk.add_argument("--missed", type=int, default=1, help="모델이 놓친 고장 디스크 수")
    mk.add_argument("--rise-after", type=int, default=7, help="이 일수 뒤에 첫 경보가 난 고장 디스크를 우선")
    mk.add_argument("--normal", type=int, default=12)
    mk.add_argument("--seed", type=int, default=7)
    rn = sub.add_parser("run", help="수집 서버로 재생")
    rn.add_argument("--server", default="http://127.0.0.1:8000")
    rn.add_argument("--set", type=Path, default=OUT_DIR / SET_NAME)
    rn.add_argument("--interval", type=float, default=10.0, help="재생 하루당 초 (warmup 이후)")
    rn.add_argument("--warmup", type=int, default=30, help="처음 바로 보낼 일수")
    rn.add_argument("--per-host", type=int, default=4, help="가상 PC 한 대당 디스크 수")
    rn.add_argument("--facility", default="재생 · Backblaze HGST")
    rn.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    cmd_make(args) if args.cmd == "make" else cmd_run(args)


if __name__ == "__main__":
    main()
