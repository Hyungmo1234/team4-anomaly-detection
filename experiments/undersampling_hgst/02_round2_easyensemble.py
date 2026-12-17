"""
라운드 2: EasyEnsemble (짝을 바꾼 1:1 데이터셋 K개 → 모델 K개 → 확률 평균)

라운드 1에서 학습이 부족하다고 판정됐을 때 진행한다.
고장 행을 n번 그대로 복사(단순 오버샘플링)하면 트리 모델이 같은 고장 디스크를 외워 버리기 쉽다.
대신
  - 세트 1: 고장 디스크마다 가장 가까운 정상 짝 (= 라운드 1과 동일)
  - 세트 2: 두 번째로 가까운 짝, 세트 3: 세 번째 ... 세트 K
처럼 정상 쪽만 바꾼 1:1 데이터셋을 K개 만든다. 고장 디스크는 세트마다 다시 쓰이므로
결과적으로 고장 쪽은 K배로 쓰이면서(형모 님 아이디어의 'n배 오버샘플링' 효과) 1:1 비율은 유지되고,
라운드 1에서 버려지던 정상 디스크 정보도 K배 더 학습에 들어간다.
모델 K개의 확률을 평균하면 특정 짝에 과적합된 부분이 상쇄된다.

평가 방식은 라운드 1과 똑같다 (holdout에서 임계값 조정 → 2025 Q4 실제 비율 검증).

실행: python 02_round2_easyensemble.py [--horizon 7] [--k 10] [--force]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="(시간 절약: 기본 10 → 5) 1:1 데이터셋(=모델) 개수")
    ap.add_argument("--force", action="store_true", help="라운드 1 판정과 상관없이 실행")
    # 시간 절약용: 박스에서 세트 하나에 10분 넘게 걸려 기본값을 줄일 수 있게 함 (기본은 기존과 같은 400)
    ap.add_argument("--n-estimators", type=int, default=200, help="LightGBM 나무 수")
    C.add_horizon_arg(ap)
    a = ap.parse_args()
    C.set_horizon(a.horizon)   # 라벨 기간 H
    T = C.tag()

    r1_path = C.RESULTS_DIR / f"round1_metrics_{T}.json"
    r1 = json.loads(r1_path.read_text(encoding="utf-8")) if r1_path.exists() else None
    if r1 and not r1["round2_needed"] and not a.force:
        print("라운드 1 성능이 기준을 넘어 라운드 2는 건너뜁니다 (--force로 강제 실행 가능).")
        return

    t0 = time.time()
    sha = C.git_sha()
    print(f"[commit] {sha}")
    df, base_feats, feats = C.prepare(C.TRAIN_QUARTERS)
    table, pool, hold = C.split_drives(df)          # 라운드 1과 같은 seed → 같은 holdout
    failed_pool = [s for s in pool if table.at[s, "failed"]]
    healthy_pool = [s for s in pool if not table.at[s, "failed"]]

    # ── K개의 1:1 세트: k번째로 가까운 같은 모델 정상 디스크 ──
    sets = C.match_controls(df, failed_pool, healthy_pool, n_sets=a.k)
    pd.concat([s.assign(set_id=i + 1) for i, s in enumerate(sets)]).to_csv(
        C.RESULTS_DIR / f"round2_pairs_{T}.csv", index=False)
    set_info = [{"set": i + 1, "pairs": len(s), "age_gap_median_h": float(s.age_gap_h.median()) if len(s) else None}
                for i, s in enumerate(sets)]
    print(f"[match] {set_info}")

    models, rows_total, used = [], 0, set()
    for i, pairs in enumerate(sets):
        if len(pairs) < 10:
            continue
        tr = C.build_matched_rows(df, pairs)
        m, name = C.make_tree(seed=C.SEED + i, n_estimators=a.n_estimators)
        m.fit(tr[feats], tr["label"])
        models.append(m)
        rows_total += len(tr)
        used |= set(pairs.failed_serial) | set(pairs.control_serial)
        print(f"  set {i+1}: rows={len(tr):,} pos={int(tr['label'].sum())}  ({time.time()-t0:.0f}s)")

    def ens(frame, n=None):
        ms = models if n is None else models[:n]
        return np.mean([m.predict_proba(frame[feats])[:, 1] for m in ms], axis=0)

    hold_df = df[df["serial_number"].isin(hold)].reset_index(drop=True)
    hs = ens(hold_df)
    thr = C.tune_threshold(hold_df["label"], hs)
    hold_metrics = C.evaluate(hold_df, hs, thr["best_f1"])
    # 앙상블 크기별 holdout PR-AUC (몇 개부터 효과가 포화되는지)
    sizes = sorted({1, 3, 5, len(models)} & set(range(1, len(models) + 1)))
    from sklearn.metrics import average_precision_score
    curve = {n: float(average_precision_score(hold_df["label"], ens(hold_df, n))) for n in sizes}
    del df, hold_df

    # ── 모델 저장: K개 모델 리스트를 파일 하나로 (불러와서 확률 평균하면 앙상블 점수) ──
    C.save_model(models, f"round2_ensemble_{T}", {
        "round": 2, "commit": sha, "model": f"EasyEnsemble of {len(models)} x {name}",
        "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER,
        "base_features": base_feats, "features": feats, "thresholds": thr, "threshold": thr["best_f1"],
        "train_pairs_file": f"results/round2_pairs_{T}.csv", "label_name": C.label_name(), "sets": set_info,
        "threshold_rule": "best_f1 = holdout(실제 비율)에서 F1 최대, fa1 = 오탐 1,000대·일당 1건 이하"})

    vdf, _, _ = C.prepare([C.VALID_QUARTER], base_feats)
    vdf = vdf[~vdf["serial_number"].astype(str).isin(used)].reset_index(drop=True)
    vs = ens(vdf)
    valid = {f"EasyEnsemble(K={len(models)}) @best_f1": C.evaluate(vdf, vs, thr["best_f1"]),
             f"EasyEnsemble(K={len(models)}) @FA<=1": C.evaluate(vdf, vs, thr["fa1"]),
             "Rule(5/187/197/198>0)": C.evaluate(vdf, C.rule_score(vdf), 0.5)}
    curve_valid = {n: float(average_precision_score(vdf["label"], ens(vdf, n))) for n in sizes}

    n_failed = len(sets[0])
    out = {"round": 2, "commit": sha, "horizon_days": C.HORIZON, "label_name": C.label_name(), "k": len(models), "train": {
        "failed_drives": n_failed, "control_drives_total": int(sum(len(s) for s in sets)),
        "rows_total_over_sets": rows_total, "sets": set_info},
        "thresholds": thr, "holdout": hold_metrics, "valid": valid,
        "pr_auc_by_ensemble_size": {"holdout": curve, "valid": curve_valid},
        "elapsed_sec": round(time.time() - t0)}
    C.save_json(out, f"round2_metrics_{T}.json")
    flat = lambda v: {**{k: x for k, x in v.items() if not k.startswith("cm_")},
                      **{f"rows_{a}": b for a, b in v["cm_rows"].items()},
                      **{f"drives_{a}": b for a, b in v["cm_drives"].items()}}
    pd.DataFrame([{"split": C.VALID_QUARTER, "model": k, **flat(v)} for k, v in valid.items()] +
                 [{"split": "holdout", "model": f"EasyEnsemble(K={len(models)})", **flat(hold_metrics)}]
                 ).to_csv(C.RESULTS_DIR / f"round2_metrics_{T}.csv", index=False)
    cols = ["recall", "precision", "f1", "pr_auc", "false_alarms_per_1000_drive_days",
            "fa_healthy_per_1000_drive_days", "drive_recall_7d", "drive_recall_30d", "lead_time_days_median", "healthy_drive_alarm_rate"]
    print(pd.DataFrame(valid).T[cols].round(4).to_string())
    for k, v in valid.items():
        print(C.format_confusion(f"{C.VALID_QUARTER} {k}", v))
    print("PR-AUC by K:", curve_valid, f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
