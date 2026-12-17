
"""
12단계: 부스팅 모델 추가(A)와 '순수' 라벨(B) 실험 — 1:10 매칭, 전체 특성 98개, 원-핫·ID 열 없음
  (A) 라벨 fail_within_H (H=7, 14, 30): LR, LightGBM, HistGradientBoosting, GradientBoosting, XGBoost
  (B) 순수 라벨: y = 원래 failure 열 (고장일 행만 1, 기간 창 없음). 같은 1:10 매칭 표본으로 LR, LGBM, HistGB, XGB 학습.
      디스크 기준 '포착' = 고장일 당일에 경보. 비교용으로 고장 전 7일·30일 안 포착도 기록.
공통:
  - 학습 2025 Q2+Q3, 검증 2025 Q4 실제 비율. 분할·매칭은 06과 같다 (seed 동일).
  - 임계값: holdout(학습 분기 디스크 20%)에서 목표 디스크 재현율 70%가 되는 가장 높은 임계값 → Q4에 고정 적용.
  - Q4-oracle: Q4에서 직접 목표 재현율(70%, 80%)을 맞춘 임계값 (참고용, 낙관적).
  - 디스크 단위 정밀도 = 포착 고장 디스크 / (포착 고장 디스크 + 경보 난 정상 디스크).
  - 평활화는 쓰지 않는다 (1/1).

실행: python 12_boosting_pure_label.py
출력: results/boosting_horizon_m10.csv, results/pure_label_m10.csv
"""
import time

import numpy as np
import pandas as pd

import common as C

SAMPLING_SETS = 10


def make(kind):
    if kind == "logreg":
        return C.make_logreg(), "float64"
    if kind == "lgbm":
        m, _ = C.make_tree()
        return m, "float32"
    if kind == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        # LightGBM과 비슷한 크기: 400회, 학습률 0.03, 잎 31, 결측은 그대로 처리
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=31,
                                              min_samples_leaf=40, l2_regularization=1.0,
                                              random_state=C.SEED), "float32"
    if kind == "gb":
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        # 기본 GradientBoosting은 결측을 못 받으므로 0으로 채운다. 느리므로 나무 200개.
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                             GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                        subsample=0.8, random_state=C.SEED)), "float32"
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.03, max_leaves=31, grow_policy="lossguide",
                             max_depth=0, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, tree_method="hist", random_state=C.SEED, n_jobs=8,
                             eval_metric="logloss"), "float32"
    raise ValueError(kind)


def predict(m, df, feats, dtype):
    out = np.zeros(len(df), dtype="float64")
    step = 250_000
    for i in range(0, len(df), step):
        out[i:i + step] = m.predict_proba(df.iloc[i:i + step][feats].to_numpy(dtype=dtype))[:, 1]
    return out


def drive_stats(df, pred, mode):
    """디스크 기준 포착/놓침/정상 경보/정상 무경보.
    mode='H': 고장 전 H일 안(0~H-1일) 경보, mode='day0': 고장일 당일 경보."""
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "pred": np.asarray(pred, bool),
                      "dtf": df["days_to_failure"].to_numpy(), "failed": df["is_failed_drive"].to_numpy()})
    fd, hd = d[d["failed"]], d[~d["failed"]]
    n_failed = fd["sn"].nunique()
    win = (fd["dtf"] == 0) if mode == "day0" else (fd["dtf"] < C.HORIZON)
    caught = fd[fd["pred"] & win]["sn"].nunique()
    c7 = fd[fd["pred"] & (fd["dtf"] < 7)]["sn"].nunique()
    c30 = fd[fd["pred"] & (fd["dtf"] < 30)]["sn"].nunique()
    ha = hd.groupby("sn")["pred"].any()
    alarmed = int(ha.sum())
    return {"failed_drives": int(n_failed), "caught": int(caught), "missed": int(n_failed - caught),
            "healthy_alarmed": alarmed, "healthy_quiet": int(len(ha) - alarmed),
            "drive_recall": caught / max(n_failed, 1),
            "drive_recall_7d": c7 / max(n_failed, 1), "drive_recall_30d": c30 / max(n_failed, 1),
            "drive_precision": caught / max(caught + alarmed, 1)}


def thr_for_recall(df, s, target, mode):
    """목표 디스크 재현율이 되는 가장 높은 임계값 (고장 디스크별 창 안 최고 점수의 상위 target 지점)."""
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "s": np.asarray(s, "float64"),
                      "dtf": df["days_to_failure"].to_numpy(), "failed": df["is_failed_drive"].to_numpy()})
    n_failed = d.loc[d["failed"], "sn"].nunique()
    win = (d["dtf"] == 0) if mode == "day0" else ((d["dtf"] >= 0) & (d["dtf"] < C.HORIZON))
    best = np.sort(d[d["failed"] & win].groupby("sn")["s"].max().to_numpy())[::-1]
    need = int(np.ceil(target * n_failed - 1e-9))
    if len(best) < need:
        return float(-np.inf)
    return float(best[need - 1])


def alarmed_healthy_q1(df, pred, q1_failed):
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "pred": np.asarray(pred, bool),
                      "failed": df["is_failed_drive"].to_numpy()})
    g = d[~d["failed"]].groupby("sn")["pred"].any()
    return len(set(g[g].index) & q1_failed)


def main():
    t0 = time.time()
    sha = C.git_sha()
    print(f"[commit] {sha}", flush=True)
    q1 = pd.read_csv(C.DATA_DIR / "2026_Q1_HGST.csv.gz", usecols=["serial_number", "failure"], dtype={"serial_number": str})
    q1_failed = set(q1.loc[q1.failure == 1, "serial_number"])

    tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
    va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
    need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
            "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
    tr, va = tr[need].copy(), va[need].copy()
    print(f"[data] train {len(tr):,} rows, Q4 {len(va):,} rows, {len(feats)} features ({time.time()-t0:.0f}s)", flush=True)
    table, pool, hold = C.split_drives(tr)
    sets = C.match_controls(tr, [s for s in pool if table.at[s, "failed"]],
                            [s for s in pool if not table.at[s, "failed"]], n_sets=SAMPLING_SETS)
    pairs = pd.concat(sets[:SAMPLING_SETS])
    is_hold = tr["serial_number"].isin(hold).to_numpy()
    hold_df = tr[is_hold].reset_index(drop=True)
    train = C.build_matched_rows(tr[~is_hold].reset_index(drop=True), pairs)
    print(f"[match] train {len(train):,} rows, {train['serial_number'].nunique()} drives ({time.time()-t0:.0f}s)", flush=True)

    rows_a, rows_b = [], []

    def evaluate_row(label_name, H, kind, fit_sec, mode, hs, vs, out_rows, train_pos):
        from sklearn.metrics import average_precision_score
        res = {"label": label_name, "horizon": H, "model": kind, "sampling": "m10", "train_pos_rows": train_pos,
               "fit_sec": round(fit_sec, 1), "commit": sha}
        # 행 기준 PR-AUC: 해당 라벨 기준
        if mode == "day0":
            y_row = (va["days_to_failure"] == 0).astype(int).to_numpy()
        else:
            y_row = ((va["days_to_failure"] >= 0) & (va["days_to_failure"] < H)).astype(int).to_numpy()
        res["pr_auc"] = float(average_precision_score(y_row, vs)) if y_row.sum() else None

        def at(thr, prefix, df_eval, score):
            pred = score >= thr
            st = drive_stats(df_eval, pred, mode)
            yv = df_eval["label"].to_numpy()
            fp = int((pred & (yv == 0)).sum())
            r = {f"{prefix}_threshold": thr, f"{prefix}_drive_recall": st["drive_recall"],
                 f"{prefix}_drive_recall_7d": st["drive_recall_7d"], f"{prefix}_drive_recall_30d": st["drive_recall_30d"],
                 f"{prefix}_fa_per_1000": fp / len(df_eval) * 1000,
                 f"{prefix}_caught": st["caught"], f"{prefix}_missed": st["missed"],
                 f"{prefix}_healthy_alarmed": st["healthy_alarmed"], f"{prefix}_healthy_quiet": st["healthy_quiet"],
                 f"{prefix}_drive_precision": st["drive_precision"]}
            lead = df_eval[df_eval["is_failed_drive"]].assign(_p=pred[df_eval["is_failed_drive"].to_numpy()])
            lead = lead[lead["_p"] & (lead["days_to_failure"] < 30)].groupby("serial_number", observed=True)["days_to_failure"].max()
            r[f"{prefix}_lead_time_days_median"] = float(lead.median()) if len(lead) else None
            r[f"{prefix}_rows_TP"] = int((pred & (yv == 1)).sum()); r[f"{prefix}_rows_FP"] = fp
            r[f"{prefix}_rows_FN"] = int((~pred & (yv == 1)).sum()); r[f"{prefix}_rows_TN"] = int((~pred & (yv == 0)).sum())
            r[f"{prefix}_fa_drives_failed_2026q1"] = alarmed_healthy_q1(df_eval, pred, q1_failed)
            return r

        # holdout 고정 70%
        thr_h = thr_for_recall(hold_df, hs, 0.7, mode)
        res["holdout_threshold_70"] = thr_h
        res.update(at(thr_h, "holdout70", va, vs))
        for tgt in (0.7, 0.8):
            thr_o = thr_for_recall(va, vs, tgt, mode)
            res.update(at(thr_o, f"oracle{int(tgt*100)}", va, vs))
        out_rows.append(res)
        print(f"  {label_name:<10} H={H!s:<4} {kind:<7} fit={fit_sec:.1f}s PR-AUC={res['pr_auc']:.4f} | "
              f"oracle70 recall={res['oracle70_drive_recall']:.3f} FA={res['oracle70_fa_per_1000']:.2f} healthy={res['oracle70_healthy_alarmed']} "
              f"caught/missed={res['oracle70_caught']}/{res['oracle70_missed']} dprec={res['oracle70_drive_precision']:.3f} lead={res['oracle70_lead_time_days_median']} | "
              f"oracle80 FA={res['oracle80_fa_per_1000']:.2f} healthy={res['oracle80_healthy_alarmed']} | "
              f"holdout70 Q4 recall={res['holdout70_drive_recall']:.3f} FA={res['holdout70_fa_per_1000']:.2f} "
              f"(r7={res['oracle70_drive_recall_7d']:.3f} r30={res['oracle70_drive_recall_30d']:.3f})", flush=True)

    # ── (A) 기간 라벨 H=7, 14, 30 ──
    for H in (7, 14, 30):
        C.set_horizon(H)
        for f in (train, hold_df, va):
            f["label"] = ((f["days_to_failure"] >= 0) & (f["days_to_failure"] < H)).astype("int8")
        for kind in ("logreg", "lgbm", "histgb", "xgb", "gb"):
            m, dt = make(kind)
            t1 = time.time()
            m.fit(train[feats].to_numpy(dtype=dt), train["label"].to_numpy())
            fit_sec = time.time() - t1
            hs, vs = predict(m, hold_df, feats, dt), predict(m, va, feats, dt)
            evaluate_row(f"within_{H}d", H, kind, fit_sec, "H", hs, vs, rows_a, int(train["label"].sum()))
            C.save_model(m, f"boost12_h{H}_m10_{kind}", {"round": "boosting_horizon", "commit": sha, "model": kind,
                         "sampling": "m10", "feature_set": "extended", "base_features": base_feats, "features": feats,
                         "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER})
        pd.DataFrame(rows_a).to_csv(C.RESULTS_DIR / "boosting_horizon_m10.csv", index=False)

    # ── (B) 순수 라벨: 고장일 행만 1 ──
    for f in (train, hold_df, va):
        f["label"] = (f["days_to_failure"] == 0).astype("int8")
    C.set_horizon(1)   # 참고: 창 계산은 mode='day0'로 따로 하므로 여기 값은 쓰이지 않는다
    for kind in ("logreg", "lgbm", "histgb", "xgb"):
        m, dt = make(kind)
        t1 = time.time()
        m.fit(train[feats].to_numpy(dtype=dt), train["label"].to_numpy())
        fit_sec = time.time() - t1
        hs, vs = predict(m, hold_df, feats, dt), predict(m, va, feats, dt)
        evaluate_row("pure_failure", "pure", kind, fit_sec, "day0", hs, vs, rows_b, int(train["label"].sum()))
        C.save_model(m, f"pure12_m10_{kind}", {"round": "pure_label", "commit": sha, "model": kind, "sampling": "m10",
                     "feature_set": "extended", "base_features": base_feats, "features": feats,
                     "label_override": "y = failure 열 그대로 (고장일 행만 1)",
                     "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER})
    pd.DataFrame(rows_b).to_csv(C.RESULTS_DIR / "pure_label_m10.csv", index=False)
    print(f"done ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

