"""
05단계: 라벨 기간(H = 7/14/30일)별 결과를 같은 잣대로 한 표에 모으기

H가 다르면 '양성'의 뜻이 달라서 행 기준 재현율·PR-AUC는 서로 직접 비교할 수 없다.
그래서 H와 상관없는 공통 잣대를 같이 본다.
  - drive_recall_7d / 30d : 고장 디스크를 고장 전 7일 / 30일 안에 한 번이라도 경보했는가
  - fa_healthy_per_1000_drive_days : 정상 디스크에 울린 경보, 1,000대·일당
  - lead_time_days_median : 고장 전 30일 안에서 처음 경보한 날 ~ 고장일
  - pr_auc (자기 라벨 기준) 과 그 라벨의 양성 비율(무작위 기준선)
입력: results/round1_metrics_h*.json, results/round2_metrics_h*.json
출력: results/horizon_comparison.csv, results/horizon_comparison.md
"""
import json
import re

import pandas as pd

import common as C

COLS = ["round", "horizon", "model", "threshold", "pr_auc", "pos_rate_baseline_pr_auc", "recall", "precision",
        "false_alarms_per_1000_drive_days", "fa_healthy_per_1000_drive_days", "drive_recall_7d",
        "drive_recall_30d", "lead_time_days_median", "rows_TP", "rows_FP", "rows_FN", "rows_TN",
        "drives_TP_caught_7d", "drives_FN_missed", "drives_FP_healthy_alarmed", "drives_TN_healthy_quiet", "commit"]


def main():
    rows = []
    for p in sorted(C.RESULTS_DIR.glob("round[12]_metrics_h*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        h = int(re.search(r"_h(\d+)\.json", p.name).group(1))
        for model, m in r["valid"].items():
            rows.append({"round": r["round"], "horizon": h, "model": model, "commit": r.get("commit", ""),
                         **{k: v for k, v in m.items() if not k.startswith("cm_")},
                         **{f"rows_{a}": b for a, b in m["cm_rows"].items()},
                         **{f"drives_{a}": b for a, b in m["cm_drives"].items()}})
    df = pd.DataFrame(rows)
    df = df[[c for c in COLS if c in df.columns]].sort_values(["round", "model", "horizon"])
    df.to_csv(C.RESULTS_DIR / "horizon_comparison.csv", index=False)
    show = df.drop(columns=[c for c in df.columns if c.startswith(("rows_", "drives_")) or c == "commit"])
    (C.RESULTS_DIR / "horizon_comparison.md").write_text(show.round(4).to_markdown(index=False), encoding="utf-8")
    print(show.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
