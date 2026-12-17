"""
06단계: 모델 선정 실험 — 샘플링 × 모델 × 라벨 기간 × 경보 평활화

1:1 매칭(라운드 1)만으로는 실제 비율에서 쓸 만한 수치가 안 나와서, 같은 특성·같은 기준으로
여러 조합을 비교해 가장 좋은 모델을 고른다. 1:1 매칭은 기준선(baseline)으로 그대로 둔다.

  (a) 샘플링 (모두 학습 분기 2025 Q2+Q3의 '학습 풀' 80% 디스크에서, 디스크 단위)
      m1   : 고장 1 : 같은 모델·비슷한 나이 정상 1  (기존 라운드 1 방식)
      m10  : 고장 1 : 같은 모델·나이가 가까운 순서대로 정상 10
      m20  : 고장 1 : 정상 20
      full : 학습 풀 전체(실제 비율) + 클래스 가중치 (LightGBM scale_pos_weight, LR/RF class_weight)
  (b) 모델: LightGBM(주력), RandomForest(WBS 4.2), LogisticRegression
  (c) 특성: SMART 원값 + 핵심 속성(5,187,188,197,198,9,12,192,193,194 등 HGST에 있는 것)의
      7일·30일 변화량, 최근 30일 최대값, '한 번이라도 0 초과' 플래그 — 모두 과거 창만 사용(common.add_extended_features)
  (d) 경보 평활화: 최근 n일 중 k일 이상 점수 >= 임계값일 때 경보 (1/1, 2/3, 3/7)
  라벨 기간 H = 7, 14, 30

임계값·평활화 규칙은 holdout(학습 분기에서 떼어 둔 20% 디스크, 실제 비율)에서 정한다:
  각 규칙마다 '오탐 <= 1건/1,000대·일'이 되는 가장 낮은 임계값을 잡고, 그때 디스크 재현율(H일 안 포착)이
  가장 높은 규칙을 고른다.
선정 기준 (2025 Q4, 실제 비율, 전체 HGST 디스크):
  1) 오탐 <= 1건/1,000대·일을 지키는가  2) 디스크 재현율(고장 전 H일 안 경보)  3) PR-AUC  4) 선행 시간

Q4 검증은 모든 조합이 같은 디스크 집합(Q4의 HGST 전체)을 쓴다. 학습에 쓴 고장 디스크는 이미 고장 나서
Q4에 없고, 정상 디스크는 실제 운영처럼 다음 분기에도 계속 점수를 매긴다.
Q4 특성 계산에는 Q3 마지막 35일을 앞에 붙여(history) 30일 창이 끊기지 않게 한다.

실행 시간 절약: 1단계에서 LightGBM·LR을 모든 샘플링 × H로 돌리고,
2단계에서 RandomForest는 H마다 LightGBM 기준 최고 샘플링에만 돌린다.

실행:  python 06_model_selection.py [--horizons 7 14 30] [--no-rf]
출력:  results/model_selection.csv / .md / .json, models/best_model.joblib + .json (03으로 검증 가능)
"""
import argparse
import time

import numpy as np
import pandas as pd

import common as C

SAMPLINGS = ["m1", "m10", "m20", "full"]
LR_MAX_ROWS = 400_000        # full 표본에서 LR은 행이 너무 많아 양성 전부 + 음성 무작위로 줄인다 (메모리)
RF_MAX_SAMPLES = 300_000     # RF 나무 하나가 보는 행 수 상한 (메모리·시간 제한)


def make_model(kind: str, sampling: str, y: pd.Series, seed: int = C.SEED):
    """모델 생성. full 표본에서만 클래스 가중치를 준다 (매칭 표본은 이미 비율을 맞췄으므로)."""
    full = sampling == "full"
    if kind == "lgbm":
        m, _ = C.make_tree(seed)
        if full:
            # 음성/양성 비(약 2,000)를 그대로 주면 점수가 1 근처로 몰려 임계값을 못 잡아서(1차 시험에서 확인),
            # 흔히 쓰는 제곱근 값으로 완화한다.
            m.set_params(scale_pos_weight=float(np.sqrt((y == 0).sum() / max((y == 1).sum(), 1))))
        return m
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=20,
                                      max_samples=min(RF_MAX_SAMPLES, len(y)), n_jobs=-1, random_state=seed,
                                      class_weight="balanced_subsample" if full else None)
    if kind == "logreg":
        m = C.make_logreg()
        if full:
            m.set_params(logisticregression__class_weight="balanced")
        return m
    raise ValueError(kind)


def fit_predict(kind, sampling, train, feats, frames):
    y = train["label"]
    X = train[feats]
    if kind == "logreg" and len(X) > LR_MAX_ROWS:
        rng = np.random.default_rng(C.SEED)
        keep = np.where(y.to_numpy() == 1)[0]
        neg = np.where(y.to_numpy() == 0)[0]
        keep = np.sort(np.r_[keep, rng.choice(neg, LR_MAX_ROWS - len(keep), replace=False)])
        X, y = X.iloc[keep], y.iloc[keep]
    m = make_model(kind, sampling, y)
    # 메모리 절약: float32 배열로 한 번만 변환해서 넘긴다 (LR 파이프라인은 float64)
    m.fit(X.to_numpy(dtype="float64" if kind == "logreg" else "float32"), y.to_numpy())
    return m, [C.predict_scores(m, f, feats) for f in frames]


def choose_rule(hold: pd.DataFrame, score: np.ndarray):
    """holdout에서 평활화 규칙별로 오탐 1건/1,000대·일 임계값을 잡고 디스크 재현율이 가장 높은 규칙을 고른다."""
    best = None
    for k, n in C.SMOOTH_RULES:
        s = C.smooth_scores(hold, score, k, n)
        thr = C.threshold_for_fa(hold, s, 1.0)
        m = C.evaluate(hold, score, thr, pred=s >= thr)
        cand = (m["drive_recall_H"], -m["false_alarms_per_1000_drive_days"], k, n, thr, m)
        if best is None or cand[:2] > best[:2]:
            best = cand
    return best[2], best[3], best[4], best[5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[7, 14, 30])
    ap.add_argument("--no-rf", action="store_true")
    # 조합 가지치기용: 돌릴 샘플링·모델만 고른다 (예: --samplings m10 m20 --models lgbm logreg)
    ap.add_argument("--samplings", nargs="+", default=SAMPLINGS, choices=SAMPLINGS)
    ap.add_argument("--models", nargs="+", default=["lgbm", "logreg"], choices=["lgbm", "logreg"])
    # 특성 집합: full(전체) 또는 feature_sets.json 의 이름(reduced)
    ap.add_argument("--features", default="full")
    # 결과 파일 이름 꼬리표 (여러 설정을 따로 저장할 때)
    ap.add_argument("--tag", default="")
    # 이미 끝난 결과 CSV를 순위에 합친다 (가지치기 후 이어서 돌릴 때)
    ap.add_argument("--merge", nargs="*", default=[])
    # LightGBM 스레드 수 (다른 작업과 CPU를 나눠 쓸 때)
    ap.add_argument("--threads", type=int, default=0)
    # 목표 디스크 재현율 (예: --target-recall 0.7). 주면 holdout에서 목표 재현율(70%와 80%)을 만족하는 임계값·평활화를 골라
    # Q4에 고정 적용한 결과를 results/model_selection{tag}_target.csv 에 따로 저장한다.
    ap.add_argument("--target-recall", type=float, default=None)
    a = ap.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""
    t0 = time.time()
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sha = C.git_sha()
    print(f"[commit] {sha}")

    # ── 데이터·특성 (H와 무관하게 한 번만) ──
    if a.features == "teammate_raw":
        # 팀원 HGST 열 집합: SMART raw만 + 그 열들의 파생 특성 (학습 분기에서 전부 결측·상수인 열은 제외)
        tr, base_feats, feats, dropped_tm = C.prepare_teammate_raw(C.TRAIN_QUARTERS)
        va, _, _, _ = C.prepare_teammate_raw([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
        bad = [c for c in feats if c not in base_feats and (tr[c].isna().all() or tr[c].nunique(dropna=True) <= 1)]
        feats = [c for c in feats if c not in bad]
        print(f"[features] teammate_raw: {len(feats)}개, 버린 raw 열 {dropped_tm}, 버린 파생 열 {bad}")
    else:
        tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
        va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
    # 메모리 절약: 특성·라벨·매칭에 필요한 열만 남긴다
    need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
            "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
    tr, va = tr[need], va[need]
    print(f"[data] train {len(tr):,} rows, Q4 {len(va):,} rows, {len(feats)} features ({time.time()-t0:.0f}s)")

    table, pool, hold = C.split_drives(tr)
    failed_pool = [s for s in pool if table.at[s, "failed"]]
    healthy_pool = [s for s in pool if not table.at[s, "failed"]]
    # 1:20까지 한 번에 매칭 (세트 k = k번째로 가까운 짝). m1 ⊂ m10 ⊂ m20
    sets = C.match_controls(tr, failed_pool, healthy_pool, n_sets=20)
    pairs_by = {"m1": sets[0], "m10": pd.concat(sets[:10]), "m20": pd.concat(sets[:20])}
    print(f"[match] pairs per set: {[len(s) for s in sets]} ({time.time()-t0:.0f}s)")
    # 메모리 절약: holdout 행은 떼어 내고, tr에는 학습 풀만 남긴다 (full 표본 = tr 그대로)
    is_hold = tr["serial_number"].isin(hold).to_numpy()
    hold_df = tr[is_hold].reset_index(drop=True)
    tr = tr[~is_hold].reset_index(drop=True)

    results, store, target_rows = [], {}, []

    keep = None if a.features == "teammate_raw" else C.load_feature_list(a.features)
    if keep is not None:
        feats = [f for f in feats if f in keep]
        print(f"[features] {a.features}: {len(feats)}개")

    def run(kind, sampling, H):
        C.set_horizon(H)
        # 라벨은 H에 따라 다시 계산 (특성은 그대로)
        for f in (tr, hold_df, va):
            f["label"] = ((f["days_to_failure"] >= 0) & (f["days_to_failure"] < H)).astype("int8")
        train = tr if sampling == "full" else C.build_matched_rows(tr, pairs_by[sampling])
        t1 = time.time()
        m, (hs, vs) = fit_predict(kind, sampling, train, feats, [hold_df, va])

        k, n, thr, hm = choose_rule(hold_df, hs)
        sv = C.smooth_scores(va, vs, k, n)
        vm = C.evaluate(va, vs, thr, pred=sv >= thr)
        row = {"horizon": H, "sampling": sampling, "model": kind, "rule_k_of_n": f"{k}/{n}", "threshold": thr,
               "train_rows": len(train), "train_pos_rows": int(train["label"].sum()),
               "train_drives": int(train["serial_number"].nunique()),
               "meets_fa_budget": vm["false_alarms_per_1000_drive_days"] <= 1.0,
               "holdout_drive_recall_H": hm["drive_recall_H"],
               **{k2: v for k2, v in vm.items() if not k2.startswith("cm_")},
               **{f"rows_{a2}": b for a2, b in vm["cm_rows"].items()},
               **{f"drives_{a2}": b for a2, b in vm["cm_drives"].items()},
               "fit_sec": round(time.time() - t1), "commit": sha}
        if a.target_recall is not None:
            # ── 목표 재현율 기준: holdout에서 규칙별로 목표(70%, 80%) 재현율이 되는 가장 높은 임계값을 잡고,
            #    holdout 오탐이 가장 적은 규칙을 고른 뒤 Q4에 그대로 적용한다. Q4-oracle은 참고용.
            for tgt in sorted({a.target_recall, 0.8}):
                best_t = None
                for k2, n2 in C.SMOOTH_RULES:
                    sh = C.smooth_scores(hold_df, hs, k2, n2)
                    thr2 = C.threshold_for_drive_recall(hold_df, sh, tgt)
                    hm2 = C.evaluate(hold_df, hs, thr2, pred=sh >= thr2)
                    cand = (hm2["false_alarms_per_1000_drive_days"], hm2["cm_drives"]["FP_healthy_alarmed"], k2, n2, thr2, hm2)
                    if best_t is None or cand[:2] < best_t[:2]:
                        best_t = cand
                _, _, k2, n2, thr2, hm2 = best_t
                sv2 = C.smooth_scores(va, vs, k2, n2)
                vm2 = C.evaluate(va, vs, thr2, pred=sv2 >= thr2)
                thr_o = C.threshold_for_drive_recall(va, sv2, tgt)
                vo = C.evaluate(va, vs, thr_o, pred=sv2 >= thr_o)
                target_rows.append({"horizon": H, "sampling": sampling, "model": kind, "feature_set": a.features,
                                    "target_recall": tgt, "rule_k_of_n": f"{k2}/{n2}", "threshold": thr2,
                                    "holdout_drive_recall_H": hm2["drive_recall_H"],
                                    "drive_recall_H": vm2["drive_recall_H"],
                                    "false_alarms_per_1000_drive_days": vm2["false_alarms_per_1000_drive_days"],
                                    "healthy_alarmed": vm2["cm_drives"]["FP_healthy_alarmed"],
                                    "pr_auc": vm2["pr_auc"], "lead_time_days_median": vm2["lead_time_days_median"],
                                    **{f"rows_{x}": y for x, y in vm2["cm_rows"].items()},
                                    **{f"drives_{x}": y for x, y in vm2["cm_drives"].items()},
                                    "q4_oracle_threshold": thr_o, "q4_oracle_drive_recall_H": vo["drive_recall_H"],
                                    "q4_oracle_fa": vo["false_alarms_per_1000_drive_days"],
                                    "q4_oracle_healthy_alarmed": vo["cm_drives"]["FP_healthy_alarmed"],
                                    "q4_oracle_lead_time_days_median": vo["lead_time_days_median"],
                                    "commit": sha})
                print(f"    target {tgt:.0%}: rule {k2}/{n2} Q4 recall_H={vm2['drive_recall_H']:.3f} "
                      f"FA={vm2['false_alarms_per_1000_drive_days']:.2f} healthy={vm2['cm_drives']['FP_healthy_alarmed']} "
                      f"| Q4-oracle FA={vo['false_alarms_per_1000_drive_days']:.2f}", flush=True)
        results.append(row)
        store[(H, sampling, kind)] = (m, k, n, thr, vm)
        print(f"  H={H:<2} {sampling:<4} {kind:<6} rule {k}/{n}  Q4 recall_H={vm['drive_recall_H']:.3f} "
              f"FA={vm['false_alarms_per_1000_drive_days']:.2f} PR-AUC={vm['pr_auc']:.4f} "
              f"lead={vm['lead_time_days_median']}  ({row['fit_sec']}s, total {time.time()-t0:.0f}s)", flush=True)

    # 1단계: LightGBM + LR, 모든 샘플링 × H
    for H in a.horizons:
        for sampling in a.samplings:
            for kind in a.models:
                run(kind, sampling, H)
    # 2단계: RF는 H마다 LightGBM 기준 최고 샘플링에서만
    dropped = []
    if not a.no_rf:
        for H in a.horizons:
            lg = [r for r in results if r["horizon"] == H and r["model"] == "lgbm"]
            best_s = sorted(lg, key=lambda r: (r["meets_fa_budget"], r["drive_recall_H"], r["pr_auc"] or 0),
                            reverse=True)[0]["sampling"]
            run("rf", best_s, H)
            dropped.append(f"RF H={H}: {', '.join(s for s in SAMPLINGS if s != best_s)} 생략")

    if target_rows:
        pd.DataFrame(target_rows).to_csv(C.RESULTS_DIR / f"model_selection{suffix}_target.csv", index=False)

    # ── 순위 ──
    df = pd.DataFrame(results)
    df["feature_set"] = a.features
    for mp in a.merge:                      # 이전 실행 결과를 합쳐 한 순위로
        old = pd.read_csv(mp)
        if "feature_set" not in old.columns:
            old["feature_set"] = "full"
        df = pd.concat([old.drop(columns=[c for c in ("rank", "lead") if c in old.columns]), df], ignore_index=True)
        df = df.drop_duplicates(["horizon", "sampling", "model", "feature_set"], keep="last")
    df["lead"] = df["lead_time_days_median"].fillna(0)
    df = df.sort_values(["meets_fa_budget", "drive_recall_H", "pr_auc", "lead"], ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    df.to_csv(C.RESULTS_DIR / f"model_selection{suffix}.csv", index=False)
    show = ["rank", "horizon", "sampling", "model", "rule_k_of_n", "meets_fa_budget", "drive_recall_H",
            "drive_recall_7d", "drive_recall_30d", "false_alarms_per_1000_drive_days",
            "fa_healthy_per_1000_drive_days", "pr_auc", "lead_time_days_median", "precision", "recall"]
    (C.RESULTS_DIR / f"model_selection{suffix}.md").write_text(df[show].round(4).to_markdown(index=False), encoding="utf-8")
    print(df[show].round(4).to_string(index=False))

    # ── 최고 모델 저장 (03_validate_saved_model.py로 다시 검증 가능) ──
    best = df.iloc[0]
    m, k, n, thr, vm = store[(int(best.horizon), best.sampling, best.model)]
    C.set_horizon(int(best.horizon))
    best_key = (int(best.horizon), best.sampling, best.model)
    if best_key not in store:
        print("최고 순위가 이전 실행(--merge) 결과라 best_model은 저장하지 않음")
        C.save_json({"commit": sha, "best": best.to_dict(), "dropped": dropped}, f"model_selection{suffix}.json")
        return
    m, k, n, thr, vm = store[best_key]
    C.save_model(m, f"best_model{suffix}", {
        "round": "model_selection", "commit": sha, "model": best.model, "sampling": best.sampling,
        "feature_set": "extended", "feature_list_name": a.features, "base_features": base_feats, "features": feats,
        "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER,
        "history_for_features": "검증 시 직전 분기 마지막 35일을 --history로 붙이면 학습과 같은 특성이 된다",
        "smoothing": {"k": k, "n": n}, "threshold": thr, "thresholds": {"fa1_smoothed": thr},
        "threshold_rule": f"holdout에서 '최근 {n}일 중 {k}일 이상 점수>=thr' 경보의 오탐 <= 1건/1,000대·일이 되는 최저 thr",
        "selection": "Q4: 오탐<=1/1000대·일 충족 → 디스크 재현율(H일 안) → PR-AUC → 선행 시간"})
    print(C.format_confusion(f"BEST {best.model} {best.sampling} H={int(best.horizon)} rule {k}/{n}", vm))
    C.save_json({"commit": sha, "best": best.to_dict(), "dropped": dropped,
                 "elapsed_sec": round(time.time() - t0)}, f"model_selection{suffix}.json")
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
