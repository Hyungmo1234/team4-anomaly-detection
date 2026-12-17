
"""
11단계: 목표 디스크 재현율 70~80%에서 오탐(FA)을 줄이는 방법 비교 + 임계값 전이 방법 비교
설정: 전체 특성 98개, H=7, 1:10 매칭, 2025 Q2+Q3 학습, 2025 Q4 실제 비율 평가 (10단계와 같은 분할·매칭)

비교 방법 (variant)
  base_lr / base_lgbm : 기준 (10단계 full 결과와 같아야 함)
  smooth_k_of_n       : 기준 모델 점수에 경보 평활화 2/3, 3/7 적용 (규칙마다 따로 기록)
  two_stage_gate      : 1단계 규칙 smart_197/198/5_raw 중 하나라도 > 0 인 날만 경보 후보, 2단계에서 모델 점수로 거름
  lgbm_mono           : LightGBM 단조 제약 — 197/198/5 계열(raw·normalized·변화량·최대·ever)이 커지면 위험이 줄지 않게
  rank_avg            : LR 점수와 LGBM 점수를 각각 순위(백분위)로 바꿔 평균
  lgbm_weighted       : 1:10 표본에서 클래스 가중치 (sqrt(음성/양성), 행 기준)

임계값 (목표 재현율 70%, 80%마다)
  holdout_prob   : 학습 분기 holdout(디스크 20%)에서 목표 재현율이 되는 가장 높은 '확률' 임계값 → Q4에 그대로
  holdout_rate   : holdout에서 그 임계값일 때의 '경보 행 비율'을 기억 → Q4에서 같은 경보 행 비율이 되는 임계값 (Q4 점수 분포만 사용, 라벨 사용 안 함)
  lastmonth_prob : 학습 분기 마지막 달(2025-09, holdout 디스크만)에서 목표 재현율 확률 임계값 → Q4에 그대로
  lastmonth_rate : 2025-09 holdout의 경보 행 비율을 Q4에 적용
  q4_oracle      : 참고용. Q4에서 직접 목표 재현율을 맞춘 임계값 (낙관적)

실행: python 11_fa_reduction_ideas.py
출력: results/fa_reduction_ideas_h7.csv
"""
import importlib
import time

import numpy as np
import pandas as pd

import common as C

S06 = importlib.import_module("06_model_selection")
H = 7
TARGETS = [0.7, 0.8]
GATE_COLS = ["smart_197_raw", "smart_198_raw", "smart_5_raw"]


def q1_failures():
    n = pd.read_csv(C.DATA_DIR / "2026_Q1_HGST.csv.gz", usecols=["date", "serial_number", "failure"],
                    parse_dates=["date"], dtype={"serial_number": str})
    return set(n.loc[n.failure == 1, "serial_number"]), set(n.serial_number)


def alarmed_healthy(df, pred):
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "pred": np.asarray(pred, dtype=bool),
                      "failed": df["is_failed_drive"].to_numpy()})
    h = d[~d["failed"]]
    g = h.groupby("sn")["pred"].any()
    return set(g[g].index)


def rate_threshold(s, rate):
    """경보 행 비율이 rate가 되도록 하는 임계값 (점수 분포의 상위 rate 지점)."""
    s = np.asarray(s, dtype="float64")
    s = s[np.isfinite(s)]
    if rate <= 0:
        return float(np.inf)
    if rate >= 1:
        return float(-np.inf)
    return float(np.quantile(s, 1 - rate))


def alarm_rate(s, thr):
    s = np.asarray(s, dtype="float64")
    return float((s >= thr).mean())


def pct_rank(s):
    return pd.Series(np.asarray(s, dtype="float64")).rank(pct=True).to_numpy()


def main():
    t0 = time.time()
    sha = C.git_sha()
    C.set_horizon(H)
    print(f"[commit] {sha}", flush=True)
    q1_failed, q1_present = q1_failures()

    tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
    va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
    need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
            "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
    tr, va = tr[need].copy(), va[need].copy()
    for f in (tr, va):
        f["label"] = ((f["days_to_failure"] >= 0) & (f["days_to_failure"] < H)).astype("int8")
    print(f"[data] train {len(tr):,} rows, Q4 {len(va):,} rows, {len(feats)} features ({time.time()-t0:.0f}s)", flush=True)

    table, pool, hold = C.split_drives(tr)
    failed_pool = [s for s in pool if table.at[s, "failed"]]
    healthy_pool = [s for s in pool if not table.at[s, "failed"]]
    sets = C.match_controls(tr, failed_pool, healthy_pool, n_sets=10)
    pairs = pd.concat(sets[:10])
    is_hold = tr["serial_number"].isin(hold).to_numpy()
    hold_df = tr[is_hold].reset_index(drop=True)
    trp = tr[~is_hold].reset_index(drop=True)
    train = C.build_matched_rows(trp, pairs)
    # 학습 분기 마지막 달(2025-09) holdout: 임계값 재보정용 (모델이 학습하지 않은 디스크)
    sep_df = hold_df[hold_df["date"] >= "2025-09-01"].reset_index(drop=True)
    print(f"[split] train {len(train):,} rows; holdout {len(hold_df):,} rows, failed "
          f"{hold_df.loc[hold_df.is_failed_drive, 'serial_number'].nunique()}; Sep holdout {len(sep_df):,} rows, failed "
          f"{sep_df.loc[sep_df.is_failed_drive, 'serial_number'].nunique()}", flush=True)

    # ── 모델 학습 ──
    models = {}
    t1 = time.time()
    lr, (h_lr, v_lr) = S06.fit_predict("logreg", "m10", train, feats, [hold_df, va])
    print(f"  fit lr {time.time()-t1:.1f}s", flush=True)
    t1 = time.time()
    lg, (h_lg, v_lg) = S06.fit_predict("lgbm", "m10", train, feats, [hold_df, va])
    print(f"  fit lgbm {time.time()-t1:.1f}s", flush=True)

    # 단조 제약 LGBM
    import lightgbm as lgb
    mono_cols = [f for f in feats if f.startswith(("smart_197_", "smart_198_", "smart_5_"))]
    cons = [1 if f in mono_cols else 0 for f in feats]
    t1 = time.time()
    mono = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=C.SEED, verbose=-1, monotone_constraints=cons)
    mono.fit(train[feats].to_numpy(dtype="float32"), train["label"].to_numpy())
    h_mo, v_mo = C.predict_scores(mono, hold_df, feats), C.predict_scores(mono, va, feats)
    print(f"  fit lgbm_mono {time.time()-t1:.1f}s, constrained {len(mono_cols)} cols", flush=True)

    # 클래스 가중치 LGBM
    y = train["label"].to_numpy()
    w = float(np.sqrt((y == 0).sum() / max((y == 1).sum(), 1)))
    t1 = time.time()
    lw = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                            random_state=C.SEED, verbose=-1, scale_pos_weight=w)
    lw.fit(train[feats].to_numpy(dtype="float32"), y)
    h_lw, v_lw = C.predict_scores(lw, hold_df, feats), C.predict_scores(lw, va, feats)
    print(f"  fit lgbm_weighted {time.time()-t1:.1f}s, scale_pos_weight={w:.2f}", flush=True)

    def sep_scores(m, kind_lr=False):
        return C.predict_scores(m, sep_df, feats)

    variants = []   # (name, hold_score, sep_score, va_score, rules)
    variants.append(("base_lr", h_lr, sep_scores(lr), v_lr, [(1, 1)]))
    variants.append(("base_lgbm", h_lg, sep_scores(lg), v_lg, [(1, 1)]))
    variants.append(("smooth_lr", h_lr, sep_scores(lr), v_lr, [(2, 3), (3, 7)]))
    variants.append(("smooth_lgbm", h_lg, sep_scores(lg), v_lg, [(2, 3), (3, 7)]))
    variants.append(("lgbm_mono", h_mo, sep_scores(mono), v_mo, [(1, 1)]))
    variants.append(("lgbm_weighted", h_lw, sep_scores(lw), v_lw, [(1, 1)]))
    # 순위 평균: 각 데이터 안에서 순위를 매긴다 (라벨은 쓰지 않음)
    s_lr, s_lg = sep_scores(lr), sep_scores(lg)
    variants.append(("rank_avg", (pct_rank(h_lr) + pct_rank(h_lg)) / 2, (pct_rank(s_lr) + pct_rank(s_lg)) / 2,
                     (pct_rank(v_lr) + pct_rank(v_lg)) / 2, [(1, 1)]))

    # 2단계: 게이트를 통과하지 못한 날은 점수를 -inf로 (경보 불가)
    def gate(df):
        g = np.zeros(len(df), dtype=bool)
        for c in GATE_COLS:
            g |= df[c].fillna(0).to_numpy() > 0
        return g
    gh, gs, gv = gate(hold_df), gate(sep_df), gate(va)
    print(f"[gate] rows passing: holdout {gh.mean():.3f}, Q4 {gv.mean():.3f}", flush=True)
    neg = -np.inf
    variants.append(("two_stage_lr", np.where(gh, h_lr, neg), np.where(gs, s_lr, neg), np.where(gv, v_lr, neg), [(1, 1)]))
    variants.append(("two_stage_lgbm", np.where(gh, h_lg, neg), np.where(gs, s_lg, neg), np.where(gv, v_lg, neg), [(1, 1)]))

    rows = []

    def metrics(score_raw, s_alarm, thr, pred_extra=None):
        pred = s_alarm >= thr
        vm = C.evaluate(va, np.where(np.isfinite(score_raw), score_raw, -1e9), thr, pred=pred)
        fa = alarmed_healthy(va, pred)
        return vm, fa

    for name, hs, ss, vs, rules in variants:
        for (k, n) in rules:
            # 평활화: 게이트 방식은 -inf가 섞이므로 평활화 전에 유한값으로 바꾼다
            hs_f = np.where(np.isfinite(hs), hs, -1e9)
            ss_f = np.where(np.isfinite(ss), ss, -1e9)
            vs_f = np.where(np.isfinite(vs), vs, -1e9)
            sh = C.smooth_scores(hold_df, hs_f, k, n)
            ssp = C.smooth_scores(sep_df, ss_f, k, n)
            sv = C.smooth_scores(va, vs_f, k, n)
            gated = name.startswith("two_stage")
            for tgt in TARGETS:
                cand = {}
                # 1) holdout 확률 임계값
                thr_h = C.threshold_for_drive_recall(hold_df, sh, tgt)
                cand["holdout_prob"] = thr_h
                # 2) holdout 경보 행 비율 → Q4 같은 비율
                r_h = alarm_rate(sh, thr_h)
                cand["holdout_rate"] = rate_threshold(sv, r_h)
                # 3) 마지막 달(9월) holdout 확률 임계값
                thr_s = C.threshold_for_drive_recall(sep_df, ssp, tgt)
                cand["lastmonth_prob"] = thr_s
                # 4) 9월 holdout 경보 행 비율 → Q4
                r_s = alarm_rate(ssp, thr_s)
                cand["lastmonth_rate"] = rate_threshold(sv, r_s)
                # 5) Q4 oracle
                cand["q4_oracle"] = C.threshold_for_drive_recall(va, sv, tgt)
                for method, thr in cand.items():
                    vm, fa = metrics(vs_f, sv, thr)
                    rows.append({
                        "variant": name, "rule_k_of_n": f"{k}/{n}", "target_recall": tgt, "threshold_method": method,
                        "threshold": thr,
                        "q4_drive_recall_H": vm["drive_recall_H"],
                        "q4_fa_per_1000": vm["false_alarms_per_1000_drive_days"],
                        "q4_healthy_alarmed": vm["cm_drives"]["FP_healthy_alarmed"],
                        "pr_auc": vm["pr_auc"], "lead_time_days_median": vm["lead_time_days_median"],
                        **{f"rows_{a}": b for a, b in vm["cm_rows"].items()},
                        **{f"drives_{a}": b for a, b in vm["cm_drives"].items()},
                        "fa_drives_failed_2026q1": len(fa & q1_failed),
                        "fa_drives_absent_2026q1": len(fa - q1_present),
                        "commit": sha})
            sub = [r for r in rows if r["variant"] == name and r["rule_k_of_n"] == f"{k}/{n}"]
            for r in sub:
                print(f"  {name:<15} {k}/{n} tgt={r['target_recall']:.0%} {r['threshold_method']:<15} "
                      f"recall={r['q4_drive_recall_H']:.3f} FA={r['q4_fa_per_1000']:.2f} healthy={r['q4_healthy_alarmed']} "
                      f"lead={r['lead_time_days_median']} Q1fail={r['fa_drives_failed_2026q1']}", flush=True)

    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "fa_reduction_ideas_h7.csv", index=False)
    C.save_model({"lr": lr, "lgbm": lg, "lgbm_mono": mono, "lgbm_weighted": lw}, "fa_ideas_h7_m10_models",
                 {"round": "fa_reduction_ideas", "commit": sha, "features": feats, "base_features": base_feats,
                  "feature_set": "extended", "monotone_cols": mono_cols, "scale_pos_weight": w,
                  "gate": "smart_197_raw>0 or smart_198_raw>0 or smart_5_raw>0"})
    print(f"done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

