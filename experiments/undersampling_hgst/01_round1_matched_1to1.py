"""
라운드 1: 동일 모델·유사 수명 1:1 매칭 언더샘플링 → 학습 → 다른 분기(실제 비율) 검증

흐름
  1) 학습 분기(2025 Q2+Q3) HGST 로딩, fail_within_{H}d 라벨(--horizon, 기본 7), 7일 변화량 특성
  2) 디스크 단위로 20%를 임계값 조정용 holdout으로 떼어 둠 (실제 고장 비율 유지)
  3) 남은 80%에서 고장 디스크 1대마다 '같은 모델 + 고장 시점 나이가 가장 가까운'
     정상 디스크 1대를 짝지음 (복원 없음) → 고장 n대 : 정상 n대
  4) 고장 디스크는 관측 기간 전체, 정상 디스크는 같은 기간의 행을 학습에 사용
     (하루치 행을 따로 뽑는 게 아니라 디스크의 경과를 통째로 비교)
  5) LightGBM + 비교선(로지스틱 회귀, 규칙 smart_5/187/197/198>0) 학습
  6) holdout(실제 비율)에서 임계값 재조정
  7) 2025 Q4 전체 HGST(실제 비율)로 검증. 학습에 쓴 디스크는 검증에서 제외
  8) 결과를 results/ 에 저장하고, 라운드 2가 필요한지 판정

실행: python 01_round1_matched_1to1.py [--horizon 7|14|30]   (저장소 루트의 data/hgst/ 에 분기 파일 필요)
"""
import argparse
import time

import numpy as np
import pandas as pd

import common as C

# 라운드 2 진행 기준: Q4(실제 비율)에서 PR-AUC < 0.20 이거나
# 고장 디스크를 고장 전 7일 안에 잡은 비율 < 50% 이면 '학습 부족'으로 본다.
WEAK_PR_AUC = 0.20
WEAK_DRIVE_RECALL = 0.50


def main():
    ap = argparse.ArgumentParser()
    C.add_horizon_arg(ap)
    C.set_horizon(ap.parse_args().horizon)   # 라벨 기간 H (기본 7)
    T = C.tag()                               # 파일 이름 표시 (예: h7)
    t0 = time.time()
    sha = C.git_sha()   # 이 실행에 쓴 코드 버전 (모델 메타데이터·LOG에 기록)
    print(f"[commit] {sha}")
    # ── 1) 학습 분기 준비 ──
    df, base_feats, feats = C.prepare(C.TRAIN_QUARTERS)
    print(f"[load] train rows={len(df):,} drives={df.serial_number.nunique():,} "
          f"failed={df.loc[df.is_failed_drive,'serial_number'].nunique()} feats={len(feats)} ({time.time()-t0:.0f}s)")

    # ── 2) 디스크 단위 holdout 분리 ──
    table, pool, hold = C.split_drives(df)
    failed_pool = [s for s in pool if table.at[s, "failed"]]
    healthy_pool = [s for s in pool if not table.at[s, "failed"]]

    # ── 3) 1:1 매칭 ──
    pairs = C.match_controls(df, failed_pool, healthy_pool, n_sets=1)[0]
    C.RESULTS_DIR.mkdir(exist_ok=True)
    pairs.to_csv(C.RESULTS_DIR / f"round1_pairs_{T}.csv", index=False)
    print(f"[match] failed in pool={len(failed_pool)} matched={len(pairs)} "
          f"age gap median={pairs.age_gap_h.median():.0f}h p90={pairs.age_gap_h.quantile(.9):.0f}h")

    # ── 4) 학습 행 구성 ──
    tr = C.build_matched_rows(df, pairs)
    X, y = tr[feats], tr["label"]
    hold_df = df[df["serial_number"].isin(hold)].reset_index(drop=True)
    train_info = {"drives": int(tr.serial_number.nunique()), "failed_drives": int(len(pairs)),
                  "control_drives": int(len(pairs)), "rows": int(len(tr)), "pos_rows": int(y.sum())}
    print(f"[train] {train_info}")

    # ── 5) 학습 ──
    tree, tree_name = C.make_tree()
    tree.fit(X, y)
    logreg = C.make_logreg()
    logreg.fit(X.to_numpy(dtype="float64"), y)

    def score_all(frame):
        return {tree_name: tree.predict_proba(frame[feats])[:, 1],
                "LogisticRegression": logreg.predict_proba(frame[feats].to_numpy(dtype="float64"))[:, 1],
                "Rule(5/187/197/198>0)": C.rule_score(frame)}

    # ── 6) holdout에서 임계값 재조정 ──
    hs = score_all(hold_df)
    thr = {m: (C.tune_threshold(hold_df["label"], s) if not m.startswith("Rule") else {"best_f1": 0.5, "fa1": 0.5})
           for m, s in hs.items()}
    hold_metrics = {m: C.evaluate(hold_df, s, thr[m]["best_f1"]) for m, s in hs.items()}

    # ── 모델 저장 (형모 님 PC에서 03_validate_saved_model.py로 따로 검증할 수 있게) ──
    common_meta = {"round": 1, "commit": sha, "train_quarters": C.TRAIN_QUARTERS,
                   "valid_quarter": C.VALID_QUARTER, "base_features": base_feats, "features": feats,
                   "train": train_info, "train_pairs_file": f"results/round1_pairs_{T}.csv", "label_name": C.label_name(),
                   "threshold_rule": "best_f1 = holdout(실제 비율)에서 F1 최대, fa1 = 오탐 1,000대·일당 1건 이하"}
    C.save_model(tree, f"round1_lgbm_{T}", {**common_meta, "model": tree_name, "thresholds": thr[tree_name],
                                       "threshold": thr[tree_name]["best_f1"]})
    C.save_model(logreg, f"round1_logreg_{T}", {**common_meta, "model": "LogisticRegression",
                                           "thresholds": thr["LogisticRegression"],
                                           "threshold": thr["LogisticRegression"]["best_f1"]})

    used = set(pairs.failed_serial) | set(pairs.control_serial)
    del df, tr, hold_df

    # ── 7) 다른 분기(2025 Q4) 실제 비율 검증 ──
    vdf, _, _ = C.prepare([C.VALID_QUARTER], base_feats)
    n_before = vdf.serial_number.nunique()
    vdf = vdf[~vdf["serial_number"].astype(str).isin(used)].reset_index(drop=True)
    print(f"[valid] {C.VALID_QUARTER} drives={vdf.serial_number.nunique():,} (excluded {n_before - vdf.serial_number.nunique()} used in training) "
          f"failed={vdf.loc[vdf.is_failed_drive,'serial_number'].nunique()}")
    vs = score_all(vdf)
    valid_metrics = {}
    for m, s in vs.items():
        valid_metrics[f"{m} @best_f1"] = C.evaluate(vdf, s, thr[m]["best_f1"])
        if not m.startswith("Rule"):
            valid_metrics[f"{m} @FA<=1"] = C.evaluate(vdf, s, thr[m]["fa1"])

    # 특성 중요도 (트리 모델)
    imp = getattr(tree, "feature_importances_", None)
    importance = (pd.Series(imp, index=feats).sort_values(ascending=False).head(15).round(1).to_dict()
                  if imp is not None else {})

    tm = valid_metrics[f"{tree_name} @best_f1"]
    weak = (tm["pr_auc"] or 0) < WEAK_PR_AUC or tm["drive_recall_7d"] < WEAK_DRIVE_RECALL
    out = {"round": 1, "commit": sha, "horizon_days": C.HORIZON, "label_name": C.label_name(), "model": tree_name, "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER,
           "features": feats, "train": train_info, "thresholds": thr,
           "holdout": hold_metrics, "valid": valid_metrics, "top_features": importance,
           "round2_needed": bool(weak),
           "round2_rule": f"Q4 PR-AUC < {WEAK_PR_AUC} or drive_recall_7d < {WEAK_DRIVE_RECALL}",
           "elapsed_sec": round(time.time() - t0)}
    C.save_json(out, f"round1_metrics_{T}.json")
    flat = lambda v: {**{k: x for k, x in v.items() if not k.startswith("cm_")},
                      **{f"rows_{a}": b for a, b in v["cm_rows"].items()},
                      **{f"drives_{a}": b for a, b in v["cm_drives"].items()}}
    rows = [{"split": "holdout", "model": k, **flat(v)} for k, v in hold_metrics.items()] + \
           [{"split": C.VALID_QUARTER, "model": k, **flat(v)} for k, v in valid_metrics.items()]
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / f"round1_metrics_{T}.csv", index=False)
    cols = ["recall", "precision", "f1", "pr_auc", "false_alarms_per_1000_drive_days",
            "fa_healthy_per_1000_drive_days", "drive_recall_7d", "drive_recall_30d", "lead_time_days_median", "healthy_drive_alarm_rate"]
    print(pd.DataFrame(valid_metrics).T[cols].round(4).to_string())
    for k, v in valid_metrics.items():
        print(C.format_confusion(f"{C.VALID_QUARTER} {k}", v))
    print(f"round2_needed={weak}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
