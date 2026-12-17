"""
09단계: 특성(열) 가지치기 — 모델이 쓰는 열 중 빼도 되는 열 찾기

대상: 06 모델 선정의 확장 특성 전체 (SMART 원값/정규화 + 핵심 속성의 7일·30일 변화량, 30일 최대값, 한 번이라도 0 초과)
판단 데이터: 학습 분기 2025 Q2+Q3 '만' 사용 (상수 여부, 상관, 중요도). Q4는 마지막 비교 평가에만 쓰고
선택에는 쓰지 않는다 (형모 님 승인 규칙). 중요도는 06과 같은 1:10 매칭 표본으로 학습한 LightGBM.
  (a) 상수·거의 상수: 한 값이 99.9% 이상
  (b) 완전 중복 열, |상관계수| > 0.98 인 쌍
  (c) 정규화 열이 같은 속성의 raw 열과 |상관| > 0.98 → 정규화 열은 중복
  (d) LightGBM gain 비중, 평균 |SHAP|(표본 20,000행), 학습 분기 holdout(실제 비율) 순열 중요도(PR-AUC 감소)
축소 규칙 (기본 열 단위로 판단하고, 남긴 기본 열의 원값·7/30일 변화량·30일 최대값·ever 플래그는 함께 남긴다)
  - 기본 열이 (a) 거의 상수이면 그 열과 파생 열 제거
  - 기본 열끼리 (b) 중복/|상관|>0.98 이면 gain이 작은 쪽 제거, (c) 정규화-원값 쌍이면 정규화 쪽 제거
  - 기본 열의 gain·SHAP·순열 중요도(자기 자신 + 파생 열 합)가 모두 하위 25%이면 제거
  - 전조 분석에서 핵심이었던 197/198/5/196은 남긴다
확인 실험: H=7, 1:10, LightGBM·LR로 전체 특성 vs 축소 특성을 Q4에서 비교 (디스크 재현율, FA/1,000대·일, PR-AUC, 학습 시간)

실행: python 09_feature_pruning.py
출력: results/feature_pruning_columns.csv, results/feature_pruning_pairs.csv,
      results/feature_pruning_check.csv, feature_sets.json (06 --features reduced 가 읽음)
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import common as C

PROTECT = ("smart_197", "smart_198", "smart_5_", "smart_196")


def main():
    t0 = time.time()
    sha = C.git_sha()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.set_horizon(7)
    import gc
    # 메모리 절약: 선택 단계에서는 학습 분기만 올린다 (Q4는 확인 실험 때 따로 올림)
    t_load = time.time()
    tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
    for c in feats:
        tr[c] = tr[c].astype("float32")
    gc.collect()
    timing = {"load_train_sec": round(time.time() - t_load, 1)}
    t_sel0 = time.time()
    print(f"[commit] {sha} features={len(feats)} ({time.time()-t0:.0f}s)", flush=True)

    # ── 열 성질 (학습 분기) ──
    info = []
    for c in feats:
        s = tr[c]
        vc = s.value_counts(dropna=False, normalize=True)
        info.append({"feature": c, "missing_rate": s.isna().mean(),
                     "top_value_share": float(vc.iloc[0]) if len(vc) else 1.0,
                     "n_unique": int(s.nunique(dropna=True))})
    info = pd.DataFrame(info)
    info["near_constant"] = info["top_value_share"] > 0.999

    # ── 중복·상관 ──
    samp = tr[feats].sample(min(300_000, len(tr)), random_state=C.SEED)
    corr = samp.corr(method="pearson")
    pairs = []
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            exact = bool((samp[a].fillna(-1e30) == samp[b].fillna(-1e30)).all()) and \
                bool((tr[a].isna() == tr[b].isna()).all())
            r = corr.loc[a, b]
            if exact or (pd.notna(r) and abs(r) > 0.98):
                norm_raw = (a.replace("_normalized", "") == b.replace("_raw", "")) and \
                           (("normalized" in a) != ("normalized" in b))
                pairs.append({"a": a, "b": b, "exact_duplicate": exact, "corr": r,
                              "normalized_vs_raw_same_attr": norm_raw})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(C.RESULTS_DIR / "feature_pruning_pairs.csv", index=False)

    # ── 중요도: 1:10 매칭 표본 LightGBM ──
    table, pool, hold = C.split_drives(tr)
    failed_pool = [s for s in pool if table.at[s, "failed"]]
    healthy_pool = [s for s in pool if not table.at[s, "failed"]]
    sets = C.match_controls(tr, failed_pool, healthy_pool, n_sets=10)
    train = C.build_matched_rows(tr, pd.concat(sets[:10]))
    m, _ = C.make_tree()
    m.fit(train[feats], train["label"])
    gain = m.booster_.feature_importance(importance_type="gain")
    info["gain_share"] = gain / max(gain.sum(), 1)
    smp = train.sample(min(20000, len(train)), random_state=C.SEED)
    sv = m.booster_.predict(smp[feats], pred_contrib=True)[:, :-1]
    info["mean_abs_shap"] = np.abs(sv).mean(axis=0)

    # 순열 중요도: 학습 분기 holdout(실제 비율)에서만 계산 — Q4는 선택에 쓰지 않는다
    # 메모리·시간 절약: 양성 행 전부 + 음성 행 무작위 100,000개
    hold_all = tr[tr["serial_number"].isin(hold)]
    pos_h = hold_all[hold_all["label"] == 1]
    neg_h = hold_all[hold_all["label"] == 0]
    vs = pd.concat([pos_h, neg_h.sample(min(100_000, len(neg_h)), random_state=C.SEED)]).reset_index(drop=True)
    del hold_all, pos_h, neg_h
    base_ap = average_precision_score(vs["label"], m.predict_proba(vs[feats])[:, 1])
    rng = np.random.default_rng(C.SEED)
    perm = []
    X = vs[feats].copy()
    for c in feats:          # 한 열만 섞었다가 되돌린다 (복사본 하나로 충분)
        orig = X[c].to_numpy().copy()
        X[c] = rng.permutation(orig)
        perm.append(base_ap - average_precision_score(vs["label"], m.predict_proba(X)[:, 1]))
        X[c] = orig
    del X, vs
    gc.collect()
    info["perm_pr_auc_drop_train_holdout"] = perm
    t_sel_importance = time.time() - t0
    print(f"[importance] done ({time.time()-t0:.0f}s)")

    # ── 기본 열 단위로 제거 판단 ──
    def base_of(c):
        for suf in ("_d7", "_d30", "_max30", "_ever", "_diff7"):
            if c.endswith(suf):
                return c[: -len(suf)]
        return c
    info["base"] = info["feature"].map(base_of)
    agg = info.groupby("base").agg(gain=("gain_share", "sum"), shap=("mean_abs_shap", "sum"),
                                   perm=("perm_pr_auc_drop_train_holdout", "sum"))
    bases = [c for c in feats if base_of(c) == c]
    drop_base = {}
    ib = info.set_index("feature")
    for c in bases:
        if ib.loc[c, "near_constant"]:
            drop_base[c] = "near_constant"
    if len(pairs):
        for p in pairs.itertuples():
            if p.a not in bases or p.b not in bases:
                continue   # 파생 열끼리의 상관은 기록만 하고 기본 열 판단에만 사용
            if p.normalized_vs_raw_same_attr:
                loser = p.a if "normalized" in p.a else p.b
                why = "normalized_redundant_with_raw"
            else:
                loser = p.a if agg.gain.get(p.a, 0) <= agg.gain.get(p.b, 0) else p.b
                why = "exact_duplicate" if p.exact_duplicate else "corr>0.98"
            drop_base.setdefault(loser, why)
    sub = agg.loc[[b for b in bases if b in agg.index]]
    low = (sub.gain <= sub.gain.quantile(0.25)) & (sub.shap <= sub.shap.quantile(0.25)) & \
          (sub.perm <= max(sub.perm.quantile(0.25), 0))
    for c in sub.index[low]:
        drop_base.setdefault(c, "low_importance_all3")
    for c in list(drop_base):
        if c.startswith(PROTECT):
            del drop_base[c]
    drop = {c: drop_base[base_of(c)] + ("" if base_of(c) == c else f" (base {base_of(c)})")
            for c in feats if base_of(c) in drop_base}
    t_selection = time.time() - t_sel0
    info["drop_reason"] = info["feature"].map(drop).fillna("")
    info["base_gain"] = info["base"].map(agg.gain)
    info["keep_reduced"] = info["drop_reason"] == ""
    info = info.sort_values("gain_share", ascending=False)
    info.to_csv(C.RESULTS_DIR / "feature_pruning_columns.csv", index=False)
    reduced = [c for c in feats if c not in drop]
    (C.HERE / "feature_sets.json").write_text(json.dumps(
        {"full": feats, "reduced": reduced, "dropped": drop, "commit": sha}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(info.round(4).to_string(index=False))
    print(f"[reduced] {len(reduced)}/{len(feats)}  kept: {reduced}")

    # ── 확인 실험: H=7, 1:10, 전체 vs 축소 ──
    hold_df = tr[tr["serial_number"].isin(hold)].reset_index(drop=True)
    train = train[["label"] + feats].copy()
    del tr
    gc.collect()
    t_load = time.time()
    va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
    timing["load_q4_sec"] = round(time.time() - t_load, 1)
    rows = []
    timing["selection_sec"] = round(t_selection, 1)
    for setname, fl in (("full", feats), ("reduced", reduced)):
        for kind in ("lgbm", "logreg"):
            t1 = time.time()
            y = train["label"]
            if kind == "lgbm":
                mm, _ = C.make_tree()
                mm.fit(train[fl], y)
            else:
                mm = C.make_logreg()
                mm.fit(train[fl].to_numpy(dtype="float64"), y)
            fit_sec = time.time() - t1
            hs = C.predict_scores(mm, hold_df, fl)
            best = None
            for k, n in C.SMOOTH_RULES:   # 06과 같은 방식: holdout에서 FA<=1 임계값 + 평활화 규칙 선택
                s = C.smooth_scores(hold_df, hs, k, n)
                thr = C.threshold_for_fa(hold_df, s, 1.0)
                hm = C.evaluate(hold_df, hs, thr, pred=s >= thr)
                if best is None or hm["drive_recall_H"] > best[0]:
                    best = (hm["drive_recall_H"], k, n, thr)
            _, k, n, thr = best
            t2 = time.time()
            vs_ = C.predict_scores(mm, va, fl)
            sv_ = C.smooth_scores(va, vs_, k, n)
            vm = C.evaluate(va, vs_, thr, pred=sv_ >= thr)
            eval_sec = time.time() - t2
            # 참고: Q4에서 직접 FA<=1이 되도록 임계값을 잡았을 때의 디스크 재현율 (같은 평활화 규칙)
            thr_q4 = C.threshold_for_fa(va, sv_, 1.0)
            vm_q4 = C.evaluate(va, vs_, thr_q4, pred=sv_ >= thr_q4)
            rows.append({"features": setname, "n_features": len(fl), "model": kind, "rule": f"{k}/{n}",
                         "drive_recall_H": vm["drive_recall_H"], "drive_recall_7d": vm["drive_recall_7d"],
                         "false_alarms_per_1000_drive_days": vm["false_alarms_per_1000_drive_days"],
                         "pr_auc": vm["pr_auc"], "lead_time_days_median": vm["lead_time_days_median"],
                         "fit_sec": round(fit_sec, 1), "q4_eval_sec": round(eval_sec, 1),
                         "q4_drive_recall_at_fa1_oracle": vm_q4["drive_recall_H"],
                         **{f"rows_{a}": b for a, b in vm["cm_rows"].items()},
                         **{f"drives_{a}": b for a, b in vm["cm_drives"].items()}})
            print("  ", rows[-1])
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "feature_pruning_check.csv", index=False)
    chk = pd.DataFrame(rows)
    for kind in ("lgbm", "logreg"):
        f_ = chk[(chk.features == "full") & (chk.model == kind)].iloc[0]
        r_ = chk[(chk.features == "reduced") & (chk.model == kind)].iloc[0]
        timing[kind] = {"full_fit_sec": f_.fit_sec, "reduced_fit_sec": r_.fit_sec,
                        "fit_speedup": round(f_.fit_sec / max(r_.fit_sec, 1e-3), 2),
                        "full_q4_eval_sec": f_.q4_eval_sec, "reduced_q4_eval_sec": r_.q4_eval_sec,
                        "eval_speedup": round(f_.q4_eval_sec / max(r_.q4_eval_sec, 1e-3), 2)}
    timing["total_sec"] = round(time.time() - t0, 1)
    C.save_json({"commit": sha, "timing": timing, "dropped": drop, "n_full": len(feats), "n_reduced": len(reduced),
                 "selection_data": "2025 Q2+Q3 only"}, "feature_pruning_timing.json")
    print("[timing]", json.dumps(timing))
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
