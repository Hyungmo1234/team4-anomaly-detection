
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

# 목표 재현율 70/80% 지표용: 학습 분기 마지막 달(2025-09) holdout 디스크, 2026 Q1 고장 디스크
sep_mask = (hold_df["date"] >= "2025-09-01").to_numpy()
_q1 = pd.read_csv(C.DATA_DIR / "2026_Q1_HGST.csv.gz", usecols=["serial_number", "failure"], dtype={"serial_number": str})
q1_failed = set(_q1.loc[_q1.failure == 1, "serial_number"])


def alarm_rate(s_, thr_):
    s_ = np.asarray(s_, dtype="float64")
    return float((s_ >= thr_).mean())


def rate_threshold(s_, rate):
    """경보 행 비율이 rate가 되는 임계값 (점수 분포의 상위 rate 지점)."""
    s_ = np.asarray(s_, dtype="float64")
    if rate <= 0:
        return float(np.inf)
    return float(np.quantile(s_, max(0.0, 1 - rate)))


def alarmed_healthy(df, pred):
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "pred": np.asarray(pred, dtype=bool),
                      "failed": df["is_failed_drive"].to_numpy()})
    g = d[~d["failed"]].groupby("sn")["pred"].any()
    return set(g[g].index)


target_rows = []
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
            # ── 목표 디스크 재현율 70/80%: 평활화 규칙별로 holdout 오탐이 가장 적은 규칙을 고르고,
            #    임계값은 (a) holdout 확률값 그대로, (b) holdout 경보 행 비율을 Q4에 적용, (c) 9월 holdout 확률값,
            #    (d) 9월 holdout 경보 행 비율을 Q4에 적용. (e) Q4-oracle은 참고용.
            sep_df = hold_df[sep_mask].reset_index(drop=True)
            hs_sep = hs[sep_mask]
            for tgt in (0.7, 0.8):
                best_t = None
                for k2, n2 in C.SMOOTH_RULES:
                    sh2 = C.smooth_scores(hold_df, hs, k2, n2)
                    t2 = C.threshold_for_drive_recall(hold_df, sh2, tgt)
                    hm2 = C.evaluate(hold_df, hs, t2, pred=sh2 >= t2)
                    c2 = (hm2["false_alarms_per_1000_drive_days"], k2, n2, t2)
                    if best_t is None or c2[:2] < best_t[:2]:
                        best_t = c2
                _, k2, n2, thr_h = best_t
                sh2 = C.smooth_scores(hold_df, hs, k2, n2)
                sv2 = C.smooth_scores(va, vs, k2, n2)
                ss2 = C.smooth_scores(sep_df, hs_sep, k2, n2)
                thr_s = C.threshold_for_drive_recall(sep_df, ss2, tgt)
                methods = {"holdout_prob": thr_h,
                           "holdout_rate": rate_threshold(sv2, alarm_rate(sh2, thr_h)),
                           "lastmonth_prob": thr_s,
                           "lastmonth_rate": rate_threshold(sv2, alarm_rate(ss2, thr_s)),
                           "q4_oracle": C.threshold_for_drive_recall(va, sv2, tgt)}
                for meth, tt in methods.items():
                    mm = C.evaluate(va, vs, tt, pred=sv2 >= tt)
                    fa_set = alarmed_healthy(va, sv2 >= tt)
                    target_rows.append({"horizon": H, "sampling": sampling, "model": kind, "target_recall": tgt,
                                        "rule_k_of_n": f"{k2}/{n2}", "threshold_method": meth, "threshold": tt,
                                        "q4_drive_recall_H": mm["drive_recall_H"], "q4_drive_recall_7d": mm["drive_recall_7d"],
                                        "q4_fa_per_1000": mm["false_alarms_per_1000_drive_days"],
                                        "q4_healthy_alarmed": mm["cm_drives"]["FP_healthy_alarmed"],
                                        "pr_auc": mm["pr_auc"], "lead_time_days_median": mm["lead_time_days_median"],
                                        **{f"rows_{x}": y for x, y in mm["cm_rows"].items()},
                                        **{f"drives_{x}": y for x, y in mm["cm_drives"].items()},
                                        "fa_drives_failed_2026q1": len(fa_set & q1_failed), "commit": sha})
                    print(f"      tgt={tgt:.0%} {meth:<15} rule {k2}/{n2} recall_H={mm['drive_recall_H']:.3f} "
                          f"FA={mm['false_alarms_per_1000_drive_days']:.2f} healthy={mm['cm_drives']['FP_healthy_alarmed']} "
                          f"lead={mm['lead_time_days_median']}", flush=True)
            pd.DataFrame(target_rows).to_csv(C.RESULTS_DIR / "model_selection_grid_target.csv", index=False)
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

