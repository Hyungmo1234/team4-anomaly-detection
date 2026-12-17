
"""
06 축소 격자 재실행 + 순위 보강
- 06과 같은 절차(같은 seed·매칭·holdout FA<=1 임계값/평활화 선택)로 H=7,14,30 × 1:10/1:20 × LGBM/LR (전체 특성 98개)를 다시 돌린다.
- 06이 중간에 멈춰 결과 CSV가 없고, 순위표에 필요한 'Q4에서 FA<=1이 되도록 임계값을 잡았을 때의 디스크 재현율'이 06 출력에 없어서
  12개 조합을 모두 같은 조건에서 다시 계산한다.
- 출력: results/model_selection_grid.csv, 각 조합 모델 models/grid06_h{H}_{sampling}_{model}.joblib/.json
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import importlib
S06 = importlib.import_module("06_model_selection")

ap = argparse.ArgumentParser()
ap.add_argument("--horizons", type=int, nargs="+", default=[7, 14, 30])
ap.add_argument("--samplings", nargs="+", default=["m10", "m20"])
ap.add_argument("--models", nargs="+", default=["lgbm", "logreg"])
a = ap.parse_args()
t0 = time.time()
sha = C.git_sha()
print(f"[commit] {sha}", flush=True)

tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
        "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
tr, va = tr[need], va[need]
print(f"[data] train {len(tr):,} rows, Q4 {len(va):,} rows, {len(feats)} features ({time.time()-t0:.0f}s)", flush=True)
table, pool, hold = C.split_drives(tr)
failed_pool = [s for s in pool if table.at[s, "failed"]]
healthy_pool = [s for s in pool if not table.at[s, "failed"]]
sets = C.match_controls(tr, failed_pool, healthy_pool, n_sets=20)
pairs_by = {"m10": pd.concat(sets[:10]), "m20": pd.concat(sets[:20]), "m1": sets[0]}
print(f"[match] pairs per set: {[len(s) for s in sets]} ({time.time()-t0:.0f}s)", flush=True)
is_hold = tr["serial_number"].isin(hold).to_numpy()
hold_df = tr[is_hold].reset_index(drop=True)
tr = tr[~is_hold].reset_index(drop=True)

rows = []
for H in a.horizons:
    C.set_horizon(H)
    for f in (tr, hold_df, va):
        f["label"] = ((f["days_to_failure"] >= 0) & (f["days_to_failure"] < H)).astype("int8")
    for sampling in a.samplings:
        train = C.build_matched_rows(tr, pairs_by[sampling])
        for kind in a.models:
            t1 = time.time()
            m, (hs, vs) = S06.fit_predict(kind, sampling, train, feats, [hold_df, va])
            k, n, thr, hm = S06.choose_rule(hold_df, hs)
            sv = C.smooth_scores(va, vs, k, n)
            vm = C.evaluate(va, vs, thr, pred=sv >= thr)
            # 참고 지표: Q4에서 직접 FA<=1이 되도록 임계값을 잡았을 때(같은 평활화 규칙)의 디스크 재현율 — Q4를 쓰므로 상한 성격
            thr_q4 = C.threshold_for_fa(va, sv, 1.0)
            o = C.evaluate(va, vs, thr_q4, pred=sv >= thr_q4)
            row = {"horizon": H, "sampling": sampling, "model": kind, "feature_set": "full", "n_features": len(feats),
                   "rule_k_of_n": f"{k}/{n}", "threshold": thr,
                   "train_rows": len(train), "train_pos_rows": int(train["label"].sum()),
                   "train_drives": int(train["serial_number"].nunique()),
                   "meets_fa_budget": vm["false_alarms_per_1000_drive_days"] <= 1.0,
                   "holdout_drive_recall_H": hm["drive_recall_H"],
                   **{k2: v for k2, v in vm.items() if not k2.startswith("cm_")},
                   **{f"rows_{a2}": b for a2, b in vm["cm_rows"].items()},
                   **{f"drives_{a2}": b for a2, b in vm["cm_drives"].items()},
                   "q4_oracle_threshold_fa1": thr_q4, "q4_drive_recall_at_fa1_oracle": o["drive_recall_H"],
                   "q4_oracle_fa": o["false_alarms_per_1000_drive_days"],
                   "q4_oracle_lead_time_days_median": o["lead_time_days_median"],
                   "fit_sec": round(time.time() - t1), "commit": sha}
            rows.append(row)
            name = f"grid06_h{H}_{sampling}_{kind}"
            C.save_model(m, name, {"round": "model_selection_grid", "commit": sha, "model": kind, "sampling": sampling,
                "feature_set": "extended", "feature_list_name": "full", "base_features": base_feats, "features": feats,
                "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER,
                "history_for_features": "검증 시 직전 분기 마지막 35일을 --history로 붙이면 학습과 같은 특성이 된다",
                "smoothing": {"k": k, "n": n}, "threshold": thr, "thresholds": {"fa1_smoothed": thr},
                "threshold_rule": f"holdout에서 '최근 {n}일 중 {k}일 이상 점수>=thr' 경보의 오탐 <= 1건/1,000대·일이 되는 최저 thr"})
            pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "model_selection_grid.csv", index=False)
            print(f"  H={H:<2} {sampling:<4} {kind:<6} rule {k}/{n}  Q4 recall_H={vm['drive_recall_H']:.3f} "
                  f"FA={vm['false_alarms_per_1000_drive_days']:.2f} PR-AUC={vm['pr_auc']:.4f} "
                  f"recall@FA<=1(Q4)={o['drive_recall_H']:.3f} lead={vm['lead_time_days_median']}  "
                  f"({row['fit_sec']}s, total {time.time()-t0:.0f}s)", flush=True)
print(f"done ({time.time()-t0:.0f}s)", flush=True)

