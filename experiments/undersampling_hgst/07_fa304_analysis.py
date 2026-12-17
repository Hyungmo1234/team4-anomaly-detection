"""
07단계: 1:1 기준선(라운드 1 LightGBM, H=7, best_f1 임계값)이 2025 Q4에서 경보한
        '정상 디스크 304대'(디스크 기준 오경보)는 왜 경보됐나

비교 그룹
  FA  : 검증 기간에 고장 나지 않았는데 한 번이라도 경보한 정상 디스크 (304대)
  TP  : 고장 디스크 중 고장 전 7일 안에 경보한 디스크
  HQ  : 한 번도 경보하지 않은 정상 디스크
  (기준선과 같은 조건: 라운드 1 학습에 쓴 디스크는 Q4에서 제외)

분석
  (1) 경보가 난 날의 SHAP(LightGBM pred_contrib): 특성별 평균 SHAP, 그 특성 때문에 경보가
      '가장 크게 올라간' 디스크 수
  (2) 경보 난 날(TP는 고장 전 7일 안의 경보 날)의 SMART 값: 중앙값, 0이 아닌 비율
  (3) FA 디스크를 규칙으로 묶어 보기 (겹칠 수 있음 + 우선순위 하나로 나눈 묶음)
  (4) 분기 끝 근처에서 사라졌는지(관측 중단), 다음 분기(2026 Q1)에 고장 났는지
  (5) k/n 경보 평활화를 적용하면 FA가 몇 대로 줄어드는지

실행: python 07_fa304_analysis.py [--horizon 7]
출력: results/fa304_*.csv, results/fa304_summary_h{H}.json
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

import common as C

RAW_COLS = ["smart_1_raw", "smart_3_raw", "smart_4_raw", "smart_5_raw", "smart_7_raw", "smart_9_raw",
            "smart_12_raw", "smart_187_raw", "smart_188_raw", "smart_192_raw", "smart_193_raw",
            "smart_194_raw", "smart_196_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw"]


def main():
    ap = argparse.ArgumentParser()
    C.add_horizon_arg(ap)
    H = ap.parse_args().horizon
    C.set_horizon(H)
    T = C.tag()
    sha = C.git_sha()

    meta = json.loads((C.MODELS_DIR / f"round1_lgbm_{T}.json").read_text(encoding="utf-8"))
    model = joblib.load(C.MODELS_DIR / f"round1_lgbm_{T}.joblib")
    feats = meta["features"]
    thr = meta["thresholds"]["best_f1"]

    df, _, _ = C.prepare([C.VALID_QUARTER], meta["base_features"])
    pairs = pd.read_csv(C.RESULTS_DIR / f"round1_pairs_{T}.csv", dtype=str)
    used = set(pairs["failed_serial"]) | set(pairs["control_serial"])
    df = df[~df["serial_number"].astype(str).isin(used)].reset_index(drop=True)
    df["serial_number"] = df["serial_number"].astype(str)
    df["score"] = model.predict_proba(df[feats])[:, 1]
    df["alarm"] = df["score"] >= thr
    q_end = df["date"].max()

    # 디스크별 분류
    g = df.groupby("serial_number")
    drv = pd.DataFrame({"failed": g["is_failed_drive"].max(), "any_alarm": g["alarm"].any(),
                        "last_date": g["date"].max(), "n_alarm_days": g["alarm"].sum(),
                        "model": g["model"].first()})
    tp_hit = df[df["alarm"] & (df["days_to_failure"] < 7)].groupby("serial_number").size().index
    drv["group"] = np.select(
        [~drv.failed & drv.any_alarm, drv.index.isin(tp_hit), ~drv.failed & ~drv.any_alarm],
        ["FA", "TP", "HQ"], default="failed_missed_or_late")
    df["group"] = df["serial_number"].map(drv["group"])
    counts = drv["group"].value_counts().to_dict()
    print(f"[commit] {sha}  H={H}  thr={thr:.4f}  groups={counts}")

    # 분석에 쓰는 '대표 날': FA/HQ는 경보 난 날(없으면 전체 날), TP는 고장 전 7일 안의 경보 날
    fa_days = df[(df.group == "FA") & df.alarm]
    tp_days = df[(df.group == "TP") & df.alarm & (df["days_to_failure"] < 7)]
    hq_days = df[df.group == "HQ"]

    # (1) SHAP
    sv = model.booster_.predict(fa_days[feats], pred_contrib=True)[:, :-1]
    shap_df = pd.DataFrame({"feature": feats, "mean_shap_alarm_days": sv.mean(axis=0),
                            "share_positive": (sv > 0).mean(axis=0)})
    top1 = pd.Series([feats[i] for i in sv.argmax(axis=1)], index=fa_days["serial_number"].to_numpy())
    shap_df["drives_top1_driver"] = shap_df["feature"].map(top1.groupby(top1.index).agg(lambda s: s.value_counts().index[0])
                                                          .value_counts()).fillna(0).astype(int)
    shap_df = shap_df.sort_values("mean_shap_alarm_days", ascending=False)
    shap_df.to_csv(C.RESULTS_DIR / f"fa304_shap_{T}.csv", index=False)
    print("[1] SHAP:\n" + shap_df.head(10).round(3).to_string(index=False))

    # (2) SMART 값 비교
    cols = [c for c in RAW_COLS if c in df.columns]
    rows = []
    for c in cols:
        r = {"feature": c}
        for name, d in (("FA", fa_days), ("TP", tp_days), ("HQ", hq_days)):
            r[f"{name}_median"] = d[c].median()
            r[f"{name}_pct_nonzero"] = (d[c] > 0).mean()
        rows.append(r)
    comp = pd.DataFrame(rows)
    comp.to_csv(C.RESULTS_DIR / f"fa304_smart_compare_{T}.csv", index=False)
    print("[2] SMART 비교:\n" + comp.round(3).to_string(index=False))

    # (3) FA 디스크 묶기 — 디스크마다 경보 난 날들의 특성으로 판단
    fa = drv[drv.group == "FA"].copy()
    agg = fa_days.groupby("serial_number")[cols].max()
    first_alarm = fa_days.groupby("serial_number")["date"].min()
    fa = fa.join(agg)
    fa["first_alarm"] = first_alarm
    # 단일일 급등: 경보 날이 하루뿐이고, 그 앞뒤 날 점수는 임계값의 절반 미만
    df = df.sort_values(["serial_number", "date"])
    df["prev"] = df.groupby("serial_number")["score"].shift(1)
    df["next"] = df.groupby("serial_number")["score"].shift(-1)
    spike = df[(df.group == "FA") & df.alarm]
    single = set()
    for s, d in spike.groupby("serial_number"):
        if len(d) == 1:
            single.add(s)
    age = fa["smart_9_raw"]
    hq_age = df[df.group == "HQ"].groupby("serial_number")["smart_9_raw"].max()
    flags = pd.DataFrame(index=fa.index)
    nz = lambda c: fa[c].fillna(0) > 0 if c in fa.columns else pd.Series(False, index=fa.index)
    flags["pending_197_198_nonzero"] = nz("smart_197_raw") | nz("smart_198_raw")
    flags["realloc_5_196_nonzero"] = nz("smart_5_raw") | nz("smart_196_raw")
    flags["read_error_1_high(>0, 상위 HQ 기준 없음)"] = nz("smart_1_raw")
    flags["power_off_retract_192_high(>HQ 95%)"] = fa.get("smart_192_raw", 0) > hq_days.get("smart_192_raw", pd.Series([np.inf])).quantile(0.95)
    flags["young_<1y"] = age < 8760
    flags["old_>5y"] = age > 5 * 8760
    flags["single_day_spike"] = fa.index.isin(single)
    flags["alarm_1_2_days_only"] = fa["n_alarm_days"] <= 2
    flags["alarm_most_days(>30)"] = fa["n_alarm_days"] > 30
    flag_counts = flags.sum().astype(int).to_dict()

    def primary(s):
        if flags.at[s, "pending_197_198_nonzero"]:
            return "A_pending(197/198)>0 but survived"
        if flags.at[s, "realloc_5_196_nonzero"]:
            return "B_reallocated(5/196)>0 but survived"
        if flags.at[s, "single_day_spike"]:
            return "C_single_day_spike"
        if flags.at[s, "read_error_1_high(>0, 상위 HQ 기준 없음)"]:
            return "D_read_error(1)>0"
        if flags.at[s, "power_off_retract_192_high(>HQ 95%)"]:
            return "E_high_192"
        return "F_other"
    fa["cluster"] = [primary(s) for s in fa.index]
    clusters = fa["cluster"].value_counts().to_dict()
    print("[3] 플래그(중복 허용):", flag_counts)
    print("[3] 우선순위 묶음:", clusters)

    # (4) 관측 중단·다음 분기 고장
    fa["days_last_obs_to_q_end"] = (q_end - fa["last_date"]).dt.days
    gone = fa["days_last_obs_to_q_end"] > 3
    nq_path = C.DATA_DIR / "2026_Q1_HGST.csv.gz"
    nxt = None
    if nq_path.exists():
        n = pd.read_csv(nq_path, usecols=["date", "serial_number", "failure"], parse_dates=["date"])
        present = set(n["serial_number"].astype(str))
        failed_next = set(n.loc[n["failure"] == 1, "serial_number"].astype(str))
        fa["in_next_quarter"] = fa.index.isin(present)
        fa["failed_next_quarter"] = fa.index.isin(failed_next)
        nxt = {"failed_in_2026_Q1": int(fa["failed_next_quarter"].sum()),
               "absent_in_2026_Q1": int((~fa["in_next_quarter"]).sum()),
               "failed_in_2026_Q1_by_cluster": fa.groupby("cluster")["failed_next_quarter"].sum().astype(int).to_dict()}
    censor = {"gone_before_q_end(>3d)": int(gone.sum()), "next_quarter": nxt or "2026 Q1 HGST 파일 없음 → 모름"}
    print("[4]", censor, "q_end", q_end.date())
    fa.drop(columns=["model"]).join(flags).to_csv(C.RESULTS_DIR / f"fa304_drives_{T}.csv")

    # (5) 평활화 적용 시
    smooth = {}
    healthy = df[~df["is_failed_drive"]]
    for k, n in C.SMOOTH_RULES + [(2, 2), (3, 3)]:
        s = C.smooth_scores(df, df["score"].to_numpy(), k, n)
        a = pd.Series(s >= thr, index=df.index)
        by = a.groupby(df["serial_number"])
        anyal = by.any()
        fa_left = int((anyal & ~drv["failed"]).sum())
        tp_left = int(df[a & (df["days_to_failure"] < 7) & df["is_failed_drive"]]["serial_number"].nunique())
        smooth[f"{k}/{n}"] = {"FA_drives": fa_left, "TP_drives_caught_7d": tp_left,
                              "FA_alarm_drive_days": int((a & ~df["is_failed_drive"]).sum())}
    print("[5] 평활화:", smooth)

    C.save_json({"commit": sha, "horizon": H, "threshold": thr, "groups": counts, "flag_counts": flag_counts,
                 "clusters": clusters, "censoring_and_next_quarter": censor, "smoothing": smooth,
                 "hq_age_median": float(hq_age.median()), "fa_age_median": float(age.median())},
                f"fa304_summary_{T}.json")


if __name__ == "__main__":
    main()
