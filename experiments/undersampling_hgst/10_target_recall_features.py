
"""
10단계: 목표 디스크 재현율 70~80% 기준으로 특성 집합 비교 (H=7, 1:10, LightGBM·LR)

비교 대상
  full         : 기존 확장 특성 98개 (SMART raw + normalized + 핵심 속성의 7/30일 변화량, 30일 최대, ever 플래그)
  teammate_raw : 팀원이 HGST에서 쓰는 SMART raw 열만 (+ 그 열들의 7/30일 변화량, 30일 최대, ever 플래그)
                 학습 분기(Q2+Q3)에서 전부 결측이거나 상수인 열은 버린다.

절차 (06과 같음): 2025 Q2+Q3 학습, 디스크 단위 1:10 매칭(같은 모델·나이 가까운 순), 학습 분기 디스크의 20%를
holdout(실제 비율)으로 떼어 임계값·평활화 규칙을 정한다. 평가는 2025 Q4 실제 비율.

새 선정 기준 (목표: 디스크 재현율 70~80%)
  - holdout에서 디스크 재현율(고장 전 H일 안 경보) >= 70% (그리고 80%)가 되는 가장 높은 임계값을 평활화 규칙
    (1/1, 2/3, 3/7)마다 구하고, holdout 오탐/1,000대·일이 가장 낮은 규칙을 고른다.
  - 그 규칙·임계값을 고정해 Q4에 적용한 결과를 보고한다 (Q4를 보고 임계값을 고르지 않음).
  - 참고: Q4에서 직접 목표 재현율을 맞춘 임계값(Q4-oracle)도 같이 적는다 (낙관적인 상한).
  - 따로: 기존 06 운영점(holdout FA<=1) 결과도 적는다.
  - 추가 지표: Q4에서 '오경보'로 센 정상 디스크 중 2026 Q1에 고장 난 대수 (미리 잡은 경보로 볼 수 있음).

실행: python 10_target_recall_features.py [--horizon 7] [--sampling m10] [--features full teammate_raw] [--models lgbm logreg]
출력: results/target_recall_features_h{H}.csv, results/teammate_raw_columns.json
"""
import argparse
import importlib
import json
import time

import numpy as np
import pandas as pd

import common as C

S06 = importlib.import_module("06_model_selection")
TARGETS = [0.7, 0.8]


def q1_failures():
    """2026 Q1에 고장 난 디스크와 고장일, Q1에 관측된 디스크."""
    n = pd.read_csv(C.DATA_DIR / "2026_Q1_HGST.csv.gz", usecols=["date", "serial_number", "failure"],
                    parse_dates=["date"], dtype={"serial_number": str})
    return set(n.loc[n.failure == 1, "serial_number"]), set(n.serial_number)


def alarmed_healthy(df, pred):
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "pred": np.asarray(pred, dtype=bool),
                      "failed": df["is_failed_drive"].to_numpy()})
    h = d[~d["failed"]]
    return set(h.groupby("sn")["pred"].any().loc[lambda x: x].index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--sampling", default="m10", choices=["m1", "m10", "m20"])
    ap.add_argument("--features", nargs="+", default=["full", "teammate_raw"])
    ap.add_argument("--models", nargs="+", default=["lgbm", "logreg"])
    ap.add_argument("--n-sets", type=int, default=10)
    # 범주형 원-핫: model(희귀 모델은 other), datacenter 원-핫 + is_legacy_format 0/1 (인코더는 학습 분기에서만 맞춤)
    ap.add_argument("--onehot", action="store_true")
    a = ap.parse_args()
    H = a.horizon
    C.set_horizon(H)
    t0 = time.time()
    sha = C.git_sha()
    print(f"[commit] {sha}  H={H}", flush=True)
    q1_failed, q1_present = q1_failures()

    rows, colinfo = [], {}
    sfx = "_onehot" if a.onehot else ""
    for fset in a.features:
        t1 = time.time()
        if fset == "teammate_raw":
            tr, base_feats, feats, dropped = C.prepare_teammate_raw(C.TRAIN_QUARTERS)
            va, _, _, _ = C.prepare_teammate_raw([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
            # 파생 특성 중 학습 분기에서 전부 결측이거나 상수인 것도 버린다
            drop_ext = {}
            for c in list(feats):
                if c in base_feats:
                    continue
                if tr[c].isna().all():
                    drop_ext[c] = "all_nan"
                elif tr[c].nunique(dropna=True) <= 1:
                    drop_ext[c] = "constant"
            feats = [c for c in feats if c not in drop_ext]
            colinfo = {"teammate_raw_ids": C.TEAMMATE_RAW_IDS, "kept_base": base_feats,
                       "dropped_base": dropped, "dropped_derived": drop_ext, "features": feats,
                       "n_features": len(feats)}
        else:
            tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
            va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
        need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
                "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
        tr, va = tr[need].copy(), va[need].copy()
        oh = None
        if a.onehot:
            tr = C.attach_onehot_source(tr, C.TRAIN_QUARTERS)
            va = C.attach_onehot_source(va, [C.VALID_QUARTER], history=[C.TRAIN_QUARTERS[-1]])
            oh = C.OneHotFeatures().fit(tr)          # 학습 분기(Q2+Q3)에서만 맞춤
            tr, va = oh.add_to(tr), oh.add_to(va)
            feats = feats + oh.columns
            print(f"  onehot columns ({len(oh.columns)}): {oh.columns}; rare models -> other: {sorted(oh.rare_models)}", flush=True)
        print(f"[{fset}] train {len(tr):,} rows, Q4 {len(va):,} rows, {len(feats)} features ({time.time()-t1:.0f}s)", flush=True)
        if fset == "teammate_raw":
            print(f"  dropped base: {dropped}", flush=True)
            print(f"  dropped derived: {drop_ext}", flush=True)

        table, pool, hold = C.split_drives(tr)
        failed_pool = [s for s in pool if table.at[s, "failed"]]
        healthy_pool = [s for s in pool if not table.at[s, "failed"]]
        n_sets = {"m1": 1, "m10": 10, "m20": 20}[a.sampling]
        sets = C.match_controls(tr, failed_pool, healthy_pool, n_sets=n_sets)
        pairs = pd.concat(sets[:n_sets])
        is_hold = tr["serial_number"].isin(hold).to_numpy()
        hold_df = tr[is_hold].reset_index(drop=True)
        trp = tr[~is_hold].reset_index(drop=True)
        train = C.build_matched_rows(trp, pairs)
        print(f"  matched train {len(train):,} rows, {train['serial_number'].nunique()} drives; "
              f"holdout {len(hold_df):,} rows, failed drives {hold_df.loc[hold_df.is_failed_drive, 'serial_number'].nunique()}",
              flush=True)

        for kind in a.models:
            t2 = time.time()
            m, (hs, vs) = S06.fit_predict(kind, a.sampling, train, feats, [hold_df, va])
            fit_sec = time.time() - t2
            name = f"target_h{H}_{a.sampling}_{kind}_{fset}{sfx}"
            base_row = {"feature_set": fset, "onehot": a.onehot, "n_features": len(feats), "model": kind, "horizon": H,
                        "sampling": a.sampling, "fit_sec": round(fit_sec, 1),
                        "train_rows": len(train), "commit": sha}

            def record(point, rule, thr, source, extra=None):
                k, n = rule
                sv = C.smooth_scores(va, vs, k, n)
                vm = C.evaluate(va, vs, thr, pred=sv >= thr)
                fa_drives = alarmed_healthy(va, sv >= thr)
                row = {**base_row, "point": point, "rule_k_of_n": f"{k}/{n}", "threshold": thr,
                       "threshold_source": source,
                       "drive_recall_H": vm["drive_recall_H"], "drive_recall_7d": vm["drive_recall_7d"],
                       "drive_recall_30d": vm["drive_recall_30d"],
                       "false_alarms_per_1000_drive_days": vm["false_alarms_per_1000_drive_days"],
                       "healthy_alarmed": vm["cm_drives"]["FP_healthy_alarmed"],
                       "pr_auc": vm["pr_auc"], "lead_time_days_median": vm["lead_time_days_median"],
                       "precision": vm["precision"], "recall": vm["recall"],
                       **{f"rows_{x}": y for x, y in vm["cm_rows"].items()},
                       **{f"drives_{x}": y for x, y in vm["cm_drives"].items()},
                       "fa_drives_failed_2026q1": len(fa_drives & q1_failed),
                       "fa_drives_absent_2026q1": len(fa_drives - q1_present)}
                if extra:
                    row.update(extra)
                rows.append(row)
                print(f"  {fset:<12} {kind:<6} {point:<22} rule {k}/{n} thr={thr:.4f} "
                      f"Q4 recall_H={vm['drive_recall_H']:.3f} FA={vm['false_alarms_per_1000_drive_days']:.2f} "
                      f"healthy_alarmed={vm['cm_drives']['FP_healthy_alarmed']} PR-AUC={vm['pr_auc']:.4f} "
                      f"lead={vm['lead_time_days_median']} caught={vm['cm_drives']['TP_caught_7d']} "
                      f"missed={vm['cm_drives']['FN_missed']} Q1fail_of_FA={row['fa_drives_failed_2026q1']}", flush=True)
                return row

            # 기존 06 운영점: holdout FA<=1 규칙 선택
            k0, n0, thr0, _ = S06.choose_rule(hold_df, hs)
            record("fa1_holdout(06 기준)", (k0, n0), thr0, "holdout FA<=1")

            # 새 기준: 목표 재현율마다 holdout에서 규칙·임계값 선택
            chosen = {}
            for tgt in TARGETS:
                best = None
                for k, n in C.SMOOTH_RULES:
                    sh = C.smooth_scores(hold_df, hs, k, n)
                    thr = C.threshold_for_drive_recall(hold_df, sh, tgt)
                    hm = C.evaluate(hold_df, hs, thr, pred=sh >= thr)
                    cand = (hm["false_alarms_per_1000_drive_days"], hm["cm_drives"]["FP_healthy_alarmed"], k, n, thr, hm)
                    if best is None or cand[:2] < best[:2]:
                        best = cand
                fa_h, _, k, n, thr, hm = best
                chosen[(k, n)] = True
                record(f"recall{int(tgt*100)}_holdout", (k, n), thr, f"holdout drive recall>={tgt}",
                       {"holdout_drive_recall_H": hm["drive_recall_H"],
                        "holdout_fa": fa_h})
                # 참고: Q4에서 직접 목표를 맞춘 임계값 (같은 규칙)
                sv = C.smooth_scores(va, vs, k, n)
                thr_o = C.threshold_for_drive_recall(va, sv, tgt)
                record(f"recall{int(tgt*100)}_q4_oracle", (k, n), thr_o, f"Q4 drive recall>={tgt} (참고용)")

            C.save_model(m, name, {"round": "target_recall_features", "commit": sha, "model": kind,
                                   "sampling": a.sampling, "feature_set": "extended", "feature_list_name": fset,
                                   "base_features": base_feats, "features": feats,
                                   "onehot": oh.spec() if oh is not None else None,
                                   "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER,
                                   "history_for_features": "검증 시 직전 분기 마지막 35일을 --history로 붙이면 학습과 같은 특성이 된다",
                                   "thresholds": {r["point"]: r["threshold"] for r in rows
                                                  if r["feature_set"] == fset and r["model"] == kind},
                                   "threshold": thr0})
            print(f"  fit {fit_sec:.1f}s", flush=True)
        del tr, va, hold_df, trp, train

    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / f"target_recall_features_h{H}{sfx}.csv", index=False)
    if colinfo and not a.onehot:
        (C.RESULTS_DIR / "teammate_raw_columns.json").write_text(json.dumps(colinfo, ensure_ascii=False, indent=1),
                                                                 encoding="utf-8")
    print(f"done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

