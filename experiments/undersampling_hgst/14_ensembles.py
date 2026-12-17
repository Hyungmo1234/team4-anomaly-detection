
"""
14단계 (B): 앙상블 4종 — PC(Windows)에서 실행하도록 작성. 평가 함수는 13_full_data_boosting.py 것을 그대로 쓴다.

  (1) h30_rank3        : H=30 LR + H=30 HistGB + H=30 XGB 의 순위(백분위) 평균. 저장된 1:10 모델
                         models/grid06_h30_m10_logreg, boost12_h30_m10_histgb, boost12_h30_m10_xgb 사용
  (2) lr_cross_horizon : H=7, H=14, H=30 LR 의 순위 평균. 저장 모델 grid06_h{7,14,30}_m10_logreg 사용
  (3) h30_lr_bag5      : H=30 LR 을 서로 다른 1:10 매칭 표본 5개로 학습해 확률 평균 (EasyEnsemble 방식).
                         20개 매칭 세트(k번째로 가까운 정상 디스크)를 5묶음으로 나눠 묶음마다 1:10 표본을 만든다.
  (4) h30_stack        : H=30 LR/HistGB/XGB 의 out-of-fold 점수로 로지스틱 회귀(스태킹)를 학습.
                         학습 풀 디스크를 3겹으로 나눠, 각 겹은 나머지 겹으로 학습한 모델의 점수를 받는다.
                         스태킹 입력은 점수 자체와 순위. 메타 모델은 학습 데이터(OOF)로만 맞춘다.
  저장된 모델이 없으면 같은 절차(1:10)로 다시 학습한다.

- holdout(학습 분기 디스크 20%)에서 목표 디스크 재현율 70% 임계값을 정하고 Q4에 고정 적용. Q4-oracle은 참고용.
- 순위는 각 데이터(holdout, Q4) 안에서 따로 매긴다 (라벨은 쓰지 않음).

실행 예: python -u 14_ensembles.py            (전체)
         python -u 14_ensembles.py --smoke 300 --ensembles 1 2 3 4
출력: results/ensembles_b.csv (스모크: results/smoke_ensembles_b.csv), models/ens14_*.joblib/.json
"""
import argparse
import importlib
import time

import joblib
import numpy as np
import pandas as pd

import common as C

F = importlib.import_module("13_full_data_boosting")


def pct_rank(s):
    return pd.Series(np.asarray(s, dtype="float64")).rank(pct=True).to_numpy()


def load_or_fit(name, kind, H, train_fit, feats):
    """저장된 1:10 모델이 있으면 불러오고, 없으면 같은 표본으로 다시 학습한다."""
    p = C.MODELS_DIR / (name + ".joblib")
    if p.exists():
        return joblib.load(p), "saved:" + name, 0.0
    C.set_horizon(H)
    t1 = time.time()
    m, dt = make_kind(kind)
    m.fit(train_fit[feats].to_numpy(dtype=dt), train_fit["label"].to_numpy())
    return m, "refit:" + name, time.time() - t1


def make_kind(kind):
    if kind == "logreg":
        return C.make_logreg(), "float64"
    if kind == "histgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=31,
                                              min_samples_leaf=40, l2_regularization=1.0,
                                              random_state=C.SEED), "float32"
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, learning_rate=0.03, max_leaves=31, grow_policy="lossguide",
                             max_depth=0, min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=1.0, tree_method="hist", random_state=C.SEED, n_jobs=-1,
                             eval_metric="logloss"), "float32"
    raise ValueError(kind)


def score(m, df, feats):
    from sklearn.pipeline import Pipeline
    dt = "float64" if isinstance(m, Pipeline) else "float32"
    out = np.zeros(len(df), dtype="float64")
    for i in range(0, len(df), 250_000):
        out[i:i + 250_000] = m.predict_proba(df.iloc[i:i + 250_000][feats].to_numpy(dtype=dt))[:, 1]
    return out


def label_h(frames, H):
    C.set_horizon(H)
    for f in frames:
        f["label"] = ((f["days_to_failure"] >= 0) & (f["days_to_failure"] < H)).astype("int8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensembles", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument("--bags", type=int, default=5)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--smoke", type=int, default=0, help="디스크 수를 이 값으로 줄여 동작만 확인")
    a = ap.parse_args()
    t0 = time.time()
    sha = C.git_sha()
    print("[commit] " + str(sha), flush=True)

    tr, base_feats, feats = C.prepare_ext(C.TRAIN_QUARTERS)
    va, _, _ = C.prepare_ext([C.VALID_QUARTER], base_feats, history=[C.TRAIN_QUARTERS[-1]])
    if a.smoke:
        tr, va = F.smoke_drives(tr, a.smoke), F.smoke_drives(va, a.smoke)
    need = ["serial_number", "model", "date", "fail_date", "days_to_failure", "label", "is_failed_drive",
            "smart_9_raw"] + [f for f in feats if f != "smart_9_raw"]
    tr, va = tr[need].copy(), va[need].copy()
    print("[data] train " + format(len(tr), ",") + " rows, Q4 " + format(len(va), ",") + " rows ("
          + format(time.time() - t0, ".0f") + "s)", flush=True)
    table, pool, hold = C.split_drives(tr)
    failed_pool = [s for s in pool if table.at[s, "failed"]]
    healthy_pool = [s for s in pool if not table.at[s, "failed"]]
    sets = C.match_controls(tr, failed_pool, healthy_pool, n_sets=max(20, 2 * a.bags))
    is_hold = tr["serial_number"].isin(hold).to_numpy()
    hold_df = tr[is_hold].reset_index(drop=True)
    pool_df = tr[~is_hold].reset_index(drop=True)
    del tr
    q1_failed = F.q1_failed_set()
    suffix = "_smoke" if a.smoke else ""
    rows = []
    out_name = "smoke_ensembles_b.csv" if a.smoke else "ensembles_b.csv"
    n_jobs = len(a.ensembles)
    done = 0

    def finish(res, name, obj, meta):
        rows.append(res)
        C.save_model(obj, name + suffix, meta)
        pd.DataFrame(rows).to_csv(C.RESULTS_DIR / out_name, index=False)

    base_meta = {"feature_set": "extended", "feature_list_name": "full", "base_features": base_feats,
                 "features": feats, "train_quarters": C.TRAIN_QUARTERS, "valid_quarter": C.VALID_QUARTER}

    # ── (1) H=30 LR + HistGB + XGB 순위 평균 ──
    if 1 in a.ensembles:
        t1 = time.time()
        label_h((pool_df, hold_df, va), 30)
        m10 = C.build_matched_rows(pool_df, pd.concat(sets[:10]))
        hs_l, vs_l, src = [], [], []
        members = {}
        for nm, kind in (("grid06_h30_m10_logreg", "logreg"), ("boost12_h30_m10_histgb", "histgb"),
                         ("boost12_h30_m10_xgb", "xgb")):
            m, s, _ = load_or_fit(nm, kind, 30, m10, feats)
            members[kind] = m
            src.append(s)
            hs_l.append(pct_rank(score(m, hold_df, feats)))
            vs_l.append(pct_rank(score(m, va, feats)))
        hs, vs = np.mean(hs_l, axis=0), np.mean(vs_l, axis=0)
        res = F.evaluate_scores("ens_h30_rank3", 30, "h30_rank3", time.time() - t1, hold_df, hs, va, vs,
                                len(m10), int(m10["label"].sum()), q1_failed, sha, {"sources": ";".join(src)})
        finish(res, "ens14_h30_rank3", members, dict(base_meta, round="ensemble", kind="rank_average", sources=src))
        done += 1
        print("[progress] " + str(done) + "/" + str(n_jobs) + " elapsed " + format(time.time() - t0, ".0f") + "s", flush=True)

    # ── (2) H=7 + H=14 + H=30 LR 순위 평균 ──
    if 2 in a.ensembles:
        t1 = time.time()
        hs_l, vs_l, src = [], [], []
        members = {}
        for H in (7, 14, 30):
            label_h((pool_df, hold_df, va), H)
            m10 = C.build_matched_rows(pool_df, pd.concat(sets[:10]))
            m, s, _ = load_or_fit("grid06_h" + str(H) + "_m10_logreg", "logreg", H, m10, feats)
            members["h" + str(H)] = m
            src.append(s)
            hs_l.append(pct_rank(score(m, hold_df, feats)))
            vs_l.append(pct_rank(score(m, va, feats)))
        # 평가는 H=30 창이 아니라 '고장 전 7일 안 경보'로 맞추기 위해 H=7 기준으로 둔다 (기간이 다른 모델을 섞었으므로 공통 잣대)
        label_h((hold_df, va), 7)
        hs, vs = np.mean(hs_l, axis=0), np.mean(vs_l, axis=0)
        res = F.evaluate_scores("ens_lr_cross_horizon", 7, "lr_cross_horizon", time.time() - t1, hold_df, hs, va, vs,
                                len(m10), int(m10["label"].sum()), q1_failed, sha,
                                {"sources": ";".join(src), "eval_window": "7d"})
        finish(res, "ens14_lr_cross_horizon", members, dict(base_meta, round="ensemble", kind="rank_average", sources=src))
        done += 1
        print("[progress] " + str(done) + "/" + str(n_jobs) + " elapsed " + format(time.time() - t0, ".0f") + "s", flush=True)

    # ── (3) H=30 LR 배깅 K개 (서로 다른 1:10 매칭 표본) ──
    if 3 in a.ensembles:
        t1 = time.time()
        label_h((pool_df, hold_df, va), 30)
        K = a.bags
        bags = []
        hs_l, vs_l = [], []
        n_sets = len(sets)
        for b in range(K):
            # 20개 세트를 K묶음으로 나눔: 묶음 b = 세트 b, b+K, b+2K, ... (최대 10개) → 서로 다른 정상 디스크로 된 1:10 표본
            idx = list(range(b, n_sets, K))[:10]
            tr_b = C.build_matched_rows(pool_df, pd.concat([sets[i] for i in idx]))
            m = C.make_logreg()
            m.fit(tr_b[feats].to_numpy(dtype="float64"), tr_b["label"].to_numpy())
            bags.append(m)
            hs_l.append(score(m, hold_df, feats))
            vs_l.append(score(m, va, feats))
            print("    bag " + str(b + 1) + "/" + str(K) + " sets=" + str([i + 1 for i in idx])
                  + " rows=" + format(len(tr_b), ","), flush=True)
        hs, vs = np.mean(hs_l, axis=0), np.mean(vs_l, axis=0)
        res = F.evaluate_scores("ens_h30_lr_bag" + str(K), 30, "h30_lr_bag" + str(K), time.time() - t1,
                                hold_df, hs, va, vs, len(tr_b), int(tr_b["label"].sum()), q1_failed, sha)
        finish(res, "ens14_h30_lr_bag" + str(K), bags, dict(base_meta, round="ensemble", kind="bagging_lr", K=K))
        done += 1
        print("[progress] " + str(done) + "/" + str(n_jobs) + " elapsed " + format(time.time() - t0, ".0f") + "s", flush=True)

    # ── (4) H=30 스태킹: LR/HistGB/XGB OOF 점수 → 로지스틱 회귀 ──
    if 4 in a.ensembles:
        t1 = time.time()
        label_h((pool_df, hold_df, va), 30)
        from sklearn.linear_model import LogisticRegression
        kinds = ["logreg", "histgb", "xgb"]
        # 학습 풀 디스크를 고장/정상 비율을 유지하며 folds개로 나눈다
        pt = C.drive_table(pool_df)
        rng = np.random.default_rng(C.SEED)
        fold_of = {}
        for flag in (True, False):
            srl = np.array(list(pt.index[pt["failed"] == flag]))
            rng.shuffle(srl)
            for j, s in enumerate(srl):
                fold_of[s] = j % a.folds
        fold_ser = pool_df["serial_number"].map(fold_of).to_numpy()
        oof = {k: np.full(len(pool_df), np.nan) for k in kinds}
        for j in range(a.folds):
            in_tr = fold_ser != j
            sub = pool_df[in_tr]
            st = C.drive_table(sub)
            sj = C.match_controls(sub, [s for s in st.index[st["failed"]]], [s for s in st.index[~st["failed"]]],
                                  n_sets=10)
            tr_j = C.build_matched_rows(sub, pd.concat(sj[:10]))
            for k in kinds:
                m, dt = make_kind(k)
                m.fit(tr_j[feats].to_numpy(dtype=dt), tr_j["label"].to_numpy())
                oof[k][fold_ser == j] = score(m, pool_df[fold_ser == j], feats)
            print("    fold " + str(j + 1) + "/" + str(a.folds) + " done (" + format(time.time() - t1, ".0f") + "s)",
                  flush=True)
        # 메타 입력: OOF 점수 + 순위
        def meta_X(cols):
            return np.column_stack(cols + [pct_rank(c) for c in cols])
        Xo = meta_X([oof[k] for k in kinds])
        meta = LogisticRegression(max_iter=3000)
        meta.fit(Xo, pool_df["label"].to_numpy())
        # 최종 기본 모델: 학습 풀 전체의 1:10 표본 (저장 모델이 있으면 그것)
        m10 = C.build_matched_rows(pool_df, pd.concat(sets[:10]))
        base = {}
        for nm, k in (("grid06_h30_m10_logreg", "logreg"), ("boost12_h30_m10_histgb", "histgb"),
                      ("boost12_h30_m10_xgb", "xgb")):
            base[k], _, _ = load_or_fit(nm, k, 30, m10, feats)
        hs = meta.predict_proba(meta_X([score(base[k], hold_df, feats) for k in kinds]))[:, 1]
        vs = meta.predict_proba(meta_X([score(base[k], va, feats) for k in kinds]))[:, 1]
        res = F.evaluate_scores("ens_h30_stack", 30, "h30_stack", time.time() - t1, hold_df, hs, va, vs,
                                len(m10), int(m10["label"].sum()), q1_failed, sha,
                                {"meta_coef": ";".join(format(c, ".3f") for c in meta.coef_[0])})
        finish(res, "ens14_h30_stack", {"base": base, "meta": meta, "kinds": kinds},
               dict(base_meta, round="ensemble", kind="stacking"))
        done += 1
        print("[progress] " + str(done) + "/" + str(n_jobs) + " elapsed " + format(time.time() - t0, ".0f") + "s", flush=True)

    print("done (" + format(time.time() - t0, ".0f") + "s) -> results/" + out_name, flush=True)


if __name__ == "__main__":
    main()

