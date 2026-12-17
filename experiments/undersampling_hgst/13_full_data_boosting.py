
"""
13단계 (A): 언더샘플링 없이 전체 데이터(자연 비율)로 부스팅 모델 학습 — PC(Windows)에서 실행하도록 작성

- 학습: 2025 Q2+Q3 HGST 전체 행 중 학습 풀(디스크 80%). holdout(디스크 20%)은 임계값 결정에만 쓴다 (06과 같은 분할, 같은 seed).
- 검증: 2025 Q4 HGST 실제 비율.
- 특성: 전체 확장 특성 98개 (원-핫 없음, ID 열 없음). float32 사용.
- 모델: histgb (sklearn HistGradientBoosting), xgb (XGBoost, tree_method=hist), gb (sklearn GradientBoosting, H=7만, --run-gb 일 때만)
  자연 비율이라 양성이 매우 적어서 클래스 가중치를 준다.
    histgb: class_weight="balanced"
    xgb   : scale_pos_weight = sqrt(음성/양성)  (이전 06에서 neg/pos 그대로 주면 점수가 한쪽에 몰렸던 문제 때문)
    gb    : 양성 행에 sqrt(음성/양성) 가중치
- 임계값: holdout에서 목표 디스크 재현율(고장 전 H일 안 경보) 70%가 되는 가장 높은 임계값 → Q4에 고정 적용.
  Q4-oracle(Q4에서 직접 70%/80%를 맞춘 임계값)은 참고용.
- 결과는 12단계와 같은 열 구성으로 저장한다.

실행 예 (experiments/undersampling_hgst 폴더에서):
  python -u 13_full_data_boosting.py                          # H=7,14,30 × histgb, xgb
  python -u 13_full_data_boosting.py --horizons 7 --run-gb     # 위 + GradientBoosting H=7
  python -u 13_full_data_boosting.py --smoke 3000              # 디스크 300대로 줄인 동작 확인 (박스용)
출력: results/full_boost_all.csv (스모크: results/smoke_full_boost.csv), models/full13_h{H}_{model}.joblib/.json
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

import common as C

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def make(kind, y):
    pos = max(int((y == 1).sum()), 1)
    ratio = float((y == 0).sum() / pos)
    if kind == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=31,
                                              min_samples_leaf=40, l2_regularization=1.0,
                                              class_weight="balanced", random_state=C.SEED)
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.03, max_leaves=31, grow_policy="lossguide",
                             max_depth=0, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, tree_method="hist", scale_pos_weight=float(np.sqrt(ratio)),
                             random_state=C.SEED, n_jobs=-1, eval_metric="logloss")
    if kind == "gb":
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import make_pipeline
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                             GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                                        subsample=0.8, random_state=C.SEED))
    raise ValueError(kind)


def fit(kind, X, y):
    m = make(kind, y)
    if kind == "gb":
        # 파이프라인 안쪽 모델에 표본 가중치를 넘긴다
        pos = max(int((y == 1).sum()), 1)
        w = np.where(y == 1, np.sqrt((y == 0).sum() / pos), 1.0)
        m.fit(X, y, gradientboostingclassifier__sample_weight=w)
    else:
        m.fit(X, y)
    return m


def predict(m, df, feats):
    out = np.zeros(len(df), dtype="float64")
    step = 250_000   # 나눠서 예측 (메모리 절약)
    for i in range(0, len(df), step):
        out[i:i + step] = m.predict_proba(df.iloc[i:i + step][feats].to_numpy(dtype="float32"))[:, 1]
    return out


def drive_stats(df, pred):
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "pred": np.asarray(pred, bool),
                      "dtf": df["days_to_failure"].to_numpy(), "failed": df["is_failed_drive"].to_numpy()})
    fd, hd = d[d["failed"]], d[~d["failed"]]
    n_failed = fd["sn"].nunique()
    caught = fd[fd["pred"] & (fd["dtf"] < C.HORIZON)]["sn"].nunique()
    c7 = fd[fd["pred"] & (fd["dtf"] < 7)]["sn"].nunique()
    c30 = fd[fd["pred"] & (fd["dtf"] < 30)]["sn"].nunique()
    ha = hd.groupby("sn")["pred"].any()
    alarmed = int(ha.sum())
    return {"caught": int(caught), "missed": int(n_failed - caught), "healthy_alarmed": alarmed,
            "healthy_quiet": int(len(ha) - alarmed), "drive_recall": caught / max(n_failed, 1),
            "drive_recall_7d": c7 / max(n_failed, 1), "drive_recall_30d": c30 / max(n_failed, 1),
            "drive_precision": caught / max(caught + alarmed, 1)}


def thr_for_recall(df, s, target):
    """목표 디스크 재현율이 되는 가장 높은 임계값."""
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "s": np.asarray(s, "float64"),
                      "dtf": df["days_to_failure"].to_numpy(), "failed": df["is_failed_drive"].to_numpy()})
    n_failed = d.loc[d["failed"], "sn"].nunique()
    win = d[d["failed"] & (d["dtf"] >= 0) & (d["dtf"] < C.HORIZON)]
    best = np.sort(win.groupby("sn")["s"].max().to_numpy())[::-1]
    need = int(np.ceil(target * n_failed - 1e-9))
    if len(best) < need:
        return float(-np.inf)
    return float(best[need - 1])


def q1_failed_set():
    p = C.DATA_DIR / "2026_Q1_HGST.csv.gz"
    if not p.exists():
        return None
    q1 = pd.read_csv(p, usecols=["serial_number", "failure"], dtype={"serial_number": str})
    return set(q1.loc[q1.failure == 1, "serial_number"])


def evaluate_scores(label, H, kind, fit_sec, hold_df, hs, va, vs, train_rows, train_pos, q1_failed, sha, extra=None):
    """holdout 고정 70%, Q4-oracle 70%/80% 지표를 한 행으로 만든다 (12단계와 같은 열)."""
    from sklearn.metrics import average_precision_score
    y_row = ((va["days_to_failure"] >= 0) & (va["days_to_failure"] < H)).astype(int).to_numpy()
    res = {"label": label, "horizon": H, "model": kind, "train_rows": train_rows, "train_pos_rows": train_pos,
           "fit_sec": round(fit_sec, 1), "commit": sha}
    res["pr_auc"] = float(average_precision_score(y_row, vs)) if y_row.sum() else None

    def at(thr, prefix):
        pred = vs >= thr
        st = drive_stats(va, pred)
        yv = va["label"].to_numpy()
        fp = int((pred & (yv == 0)).sum())
        r = {prefix + "_threshold": thr, prefix + "_drive_recall": st["drive_recall"],
             prefix + "_drive_recall_7d": st["drive_recall_7d"], prefix + "_drive_recall_30d": st["drive_recall_30d"],
             prefix + "_fa_per_1000": fp / len(va) * 1000,
             prefix + "_caught": st["caught"], prefix + "_missed": st["missed"],
             prefix + "_healthy_alarmed": st["healthy_alarmed"], prefix + "_healthy_quiet": st["healthy_quiet"],
             prefix + "_drive_precision": st["drive_precision"],
             prefix + "_rows_TP": int((pred & (yv == 1)).sum()), prefix + "_rows_FP": fp,
             prefix + "_rows_FN": int((~pred & (yv == 1)).sum()), prefix + "_rows_TN": int((~pred & (yv == 0)).sum())}
        fd = va["is_failed_drive"].to_numpy()
        lead = pd.DataFrame({"sn": va["serial_number"].astype(str).to_numpy()[fd], "p": pred[fd],
                             "dtf": va["days_to_failure"].to_numpy()[fd]})
        lead = lead[lead["p"] & (lead["dtf"] < 30)].groupby("sn")["dtf"].max()
        r[prefix + "_lead_time_days_median"] = float(lead.median()) if len(lead) else None
        if q1_failed is not None:
            d = pd.DataFrame({"sn": va["serial_number"].astype(str).to_numpy(), "p": pred, "f": fd})
            g = d[~d["f"]].groupby("sn")["p"].any()
            r[prefix + "_fa_drives_failed_2026q1"] = len(set(g[g].index) & q1_failed)
        return r

    thr_h = thr_for_recall(hold_df, hs, 0.7)
    res.update(at(thr_h, "holdout70"))
    for tgt in (0.7, 0.8):
        res.update(at(thr_for_recall(va, vs, tgt), "oracle" + str(int(tgt * 100))))
    if extra:
        res.update(extra)
    print("  " + str(label) + " H=" + str(H) + " " + str(kind) + " fit=" + format(fit_sec, ".1f") + "s"
          + " PR-AUC=" + format(res["pr_auc"] or 0, ".4f")
          + " | oracle70 FA=" + format(res["oracle70_fa_per_1000"], ".2f")
          + " healthy=" + str(res["oracle70_healthy_alarmed"])
          + " caught/missed=" + str(res["oracle70_caught"]) + "/" + str(res["oracle70_missed"])
          + " dprec=" + format(res["oracle70_drive_precision"], ".3f")
          + " lead=" + str(res["oracle70_lead_time_days_median"])
          + " | oracle80 FA=" + format(res["oracle80_fa_per_1000"], ".2f")
          + " healthy=" + str(res["oracle80_healthy_alarmed"])
          + " | holdout70 Q4 recall=" + format(res["holdout70_drive_recall"], ".3f")
          + " FA=" + format(res["holdout70_fa_per_1000"], ".2f"), flush=True)
    return res


def smoke_drives(df, n, seed=C.SEED):
    """스모크 테스트용: 고장 디스크 40대 + 정상 디스크로 약 n대가 되게 줄인다 (수천~수만 행)."""
    t = C.drive_table(df)
    rng = np.random.default_rng(seed)
    failed = np.array(list(t.index[t["failed"]]))
    healthy = np.array(list(t.index[~t["failed"]]))
    nf = min(len(failed), 40)
    keep = set(rng.choice(failed, nf, replace=False)) | set(rng.choice(healthy, max(n - nf, 1), replace=False))
    return df[df["serial_number"].isin(keep)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=[7, 14, 30])
    ap.add_argument("--models", nargs="+", default=["histgb", "xgb"], choices=["histgb", "xgb", "gb"])
    ap.add_argument("--run-gb", action="store_true", help="GradientBoosting(H=7)도 실행 (오래 걸림)")
    ap.add_argument("--skip-gb", action="store_true", help="GradientBoosting 건너뛰기 (기본값과 같음)")
    ap.add_argument("--smoke", type=int, default=0, help="디스크 수를 이 값으로 줄여 동작만 확인")
    a = ap.parse_args()
    models = list(a.models)
    if a.run_gb and "gb" not in models and not a.skip_gb:
        models.append("gb")
    if a.skip_gb and "gb" in models:
        models.remove("gb")

    t0 = time.time()
    sha = C.git_sha()
    print("[commit] " + str(sha) + "  models=" + str(models), flush=True)
    tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
    va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
    if a.smoke:
        tr, va = smoke_drives(tr, a.smoke), smoke_drives(va, a.smoke)
    need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
            "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
    tr, va = tr[need].copy(), va[need].copy()
    print("[data] train " + format(len(tr), ",") + " rows, Q4 " + format(len(va), ",") + " rows, "
          + str(len(feats)) + " features (" + format(time.time() - t0, ".0f") + "s)", flush=True)

    # holdout 분할은 06과 같다 (라벨과 무관, 디스크 단위)
    table, pool, hold = C.split_drives(tr)
    is_hold = tr["serial_number"].isin(hold).to_numpy()
    hold_df = tr[is_hold].reset_index(drop=True)
    train = tr[~is_hold].reset_index(drop=True)
    del tr
    print("[split] full-data train pool " + format(len(train), ",") + " rows, "
          + str(train["serial_number"].nunique()) + " drives; holdout " + format(len(hold_df), ",") + " rows", flush=True)
    q1_failed = q1_failed_set()

    jobs = [(H, k) for H in a.horizons for k in models if not (k == "gb" and H != 7)]
    rows = []
    suffix = "_smoke" if a.smoke else ""
    out_name = "smoke_full_boost.csv" if a.smoke else "full_boost_all.csv"
    for i, (H, kind) in enumerate(jobs):
        C.set_horizon(H)
        for f in (train, hold_df, va):
            f["label"] = ((f["days_to_failure"] >= 0) & (f["days_to_failure"] < H)).astype("int8")
        t1 = time.time()
        m = fit(kind, train[feats].to_numpy(dtype="float32"), train["label"].to_numpy())
        fit_sec = time.time() - t1
        hs, vs = predict(m, hold_df, feats), predict(m, va, feats)
        rows.append(evaluate_scores("full_within_" + str(H) + "d", H, kind, fit_sec, hold_df, hs, va, vs,
                                    len(train), int(train["label"].sum()), q1_failed, sha,
                                    {"sampling": "full_natural_ratio"}))
        C.save_model(m, "full13_h" + str(H) + "_" + kind + suffix,
                     {"round": "full_data_boosting", "commit": sha, "model": kind, "sampling": "full_natural_ratio",
                      "feature_set": "extended", "feature_list_name": "full", "base_features": base_feats,
                      "features": feats, "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER,
                      "smoke": bool(a.smoke)})
        pd.DataFrame(rows).to_csv(C.RESULTS_DIR / out_name, index=False)
        done = i + 1
        el = time.time() - t0
        print("[progress] " + str(done) + "/" + str(len(jobs)) + " elapsed " + format(el, ".0f")
              + "s, ETA remaining ~" + format(el / done * (len(jobs) - done), ".0f") + "s", flush=True)
    print("done (" + format(time.time() - t0, ".0f") + "s) -> results/" + out_name, flush=True)


if __name__ == "__main__":
    main()

