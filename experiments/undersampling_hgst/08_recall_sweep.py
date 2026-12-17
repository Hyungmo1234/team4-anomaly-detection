"""
08단계: 임계값을 바꿔 가며 '디스크 재현율 목표(30~90%)'마다 치러야 하는 오탐을 보기 (H=7, 2025 Q4)

대상 모델
  - 1:1 기준선: models/round1_lgbm_h7 (라운드 1 학습에 쓴 디스크는 Q4에서 제외 — 01과 같은 조건)
  - 06 최고 설정: models/best_model (확장 특성, 경보 평활화 규칙 포함, Q4 전체 디스크)

각 모델마다
  - 디스크 재현율(고장 디스크 중 고장 전 7일 안에 한 번이라도 경보) 목표 30/40/.../90%를 처음 넘는
    가장 높은 임계값을 찾고, 그때의 1,000대·일당 오탐, 경보 난 정상 디스크 수, 정밀도,
    행 기준·디스크 기준 혼동행렬, 선행 시간(중앙값)을 기록
  - 모델에 저장된 운영 임계값(기준선 best_f1, 06 FA<=1) 지점도 같이 기록
  - 곡선 그림: x = 정상 디스크 경보 대수, y = 디스크 재현율

실행: python 08_recall_sweep.py
출력: results/recall_sweep_h7.csv, results/recall_sweep_h7.png
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C

TARGETS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_q4(meta, exclude_pairs: str | None):
    if meta.get("feature_list_name") == "teammate_raw":   # 팀원 raw 열 집합으로 학습한 모델
        df, _, feats, _ = C.prepare_teammate_raw([C.VALID_QUARTER], meta["base_features"], history=[C.TRAIN_QUARTERS[-1]])
    elif meta.get("feature_set") == "extended":
        df, _, feats = C.prepare_ext([C.VALID_QUARTER], meta["base_features"], history=[C.TRAIN_QUARTERS[-1]])
    else:
        df, _, feats = C.prepare([C.VALID_QUARTER], meta["base_features"])
    if exclude_pairs:
        p = pd.read_csv(C.RESULTS_DIR / exclude_pairs, dtype=str)
        used = set(p["failed_serial"]) | set(p["control_serial"])
        df = df[~df["serial_number"].astype(str).isin(used)].reset_index(drop=True)
    # 학습 때 버린 파생 열(팀원 집합의 상수 열 등)이 있으면 메타데이터의 특성 목록을 그대로 쓴다
    if meta.get("features") and set(meta["features"]) <= set(df.columns):
        feats = list(meta["features"])
    return df, feats


def sweep(name, model_name, exclude_pairs, op_threshold_key):
    meta = json.loads((C.MODELS_DIR / f"{model_name}.json").read_text(encoding="utf-8"))
    C.set_horizon(meta.get("horizon_days", 7))
    model = joblib.load(C.MODELS_DIR / f"{model_name}.joblib")
    df, feats = load_q4(meta, exclude_pairs)
    score = C.predict_scores(model, df, feats)
    sm = meta.get("smoothing")
    # 평활화 규칙이 있으면 '최근 n일 중 k일' 기준 점수로 임계값을 건다
    s = C.smooth_scores(df, score, sm["k"], sm["n"]) if sm else score
    n_failed = df.loc[df.is_failed_drive, "serial_number"].nunique()
    n_healthy = df.loc[~df.is_failed_drive, "serial_number"].nunique()

    def point(thr, label):
        m = C.evaluate(df, score, thr, pred=s >= thr)
        return {"model": name, "point": label, "threshold": thr,
                "drive_recall_7d": m["drive_recall_7d"], "drive_recall_H": m["drive_recall_H"],
                "false_alarms_per_1000_drive_days": m["false_alarms_per_1000_drive_days"],
                "healthy_drives_alarmed": m["cm_drives"]["FP_healthy_alarmed"], "healthy_drives": n_healthy,
                "precision": m["precision"], "recall_rows": m["recall"],
                "lead_time_days_median": m["lead_time_days_median"],
                **{f"rows_{a}": b for a, b in m["cm_rows"].items()},
                **{f"drives_{a}": b for a, b in m["cm_drives"].items()}}

    # 임계값 후보: 점수 분위수 (높음 → 낮음)
    cand = np.unique(np.quantile(s[np.isfinite(s)], np.linspace(0, 1, 3001)))[::-1]
    curve = []
    for thr in cand:
        m_dr = df.assign(_a=s >= thr)
        caught = m_dr[m_dr["_a"] & m_dr["is_failed_drive"] & (m_dr["days_to_failure"] < 7)]["serial_number"].nunique()
        curve.append((thr, caught / max(n_failed, 1)))
    rows = []
    op = meta["thresholds"].get(op_threshold_key, meta.get("threshold"))
    rows.append(point(float(op), f"saved:{op_threshold_key}"))
    for t in TARGETS:
        hit = [thr for thr, r in curve if r >= t]
        if hit:
            rows.append(point(float(max(hit)), f"recall>={int(t*100)}%"))
        else:
            rows.append({"model": name, "point": f"recall>={int(t*100)}%", "note": "도달 불가"})
    full = []
    for thr, r in curve[::10]:
        a = pd.Series(s >= thr)
        full.append((r, df[~df.is_failed_drive].assign(a=a[~df.is_failed_drive].to_numpy())
                     .groupby("serial_number", observed=True)["a"].any().sum()))
    return pd.DataFrame(rows), full, n_failed, n_healthy


def fixed_points(specs):
    """학습 분기 holdout에서 정한 목표 재현율 임계값(모델 메타데이터의 thresholds 'recall70_holdout' 등)을
    Q4에 그대로 적용한 결과. 같은 줄에 Q4에서 직접 목표를 맞춘 임계값(Q4-oracle)도 참고로 적는다."""
    rows = []
    for name, mn, ex, _ in specs:
        meta = json.loads((C.MODELS_DIR / f"{mn}.json").read_text(encoding="utf-8"))
        fixed = {k: v for k, v in meta.get("thresholds", {}).items() if k.endswith("_holdout") and k.startswith("recall")}
        if not fixed:
            continue
        C.set_horizon(meta.get("horizon_days", 7))
        model = joblib.load(C.MODELS_DIR / f"{mn}.joblib")
        df, feats = load_q4(meta, ex)
        score = C.predict_scores(model, df, feats)
        sm = meta.get("smoothing")
        s = C.smooth_scores(df, score, sm["k"], sm["n"]) if sm else score
        for key, thr in sorted(fixed.items()):
            m = C.evaluate(df, score, float(thr), pred=s >= float(thr))
            tgt = int(key[6:8]) / 100
            to = C.threshold_for_drive_recall(df, s, tgt)
            mo = C.evaluate(df, score, to, pred=s >= to)
            rows.append({"model": name, "point": f"fixed:{key}", "threshold": float(thr),
                         "drive_recall_H": m["drive_recall_H"],
                         "false_alarms_per_1000_drive_days": m["false_alarms_per_1000_drive_days"],
                         "healthy_drives_alarmed": m["cm_drives"]["FP_healthy_alarmed"],
                         "pr_auc": m["pr_auc"], "lead_time_days_median": m["lead_time_days_median"],
                         "q4_oracle_drive_recall_H": mo["drive_recall_H"],
                         "q4_oracle_fa": mo["false_alarms_per_1000_drive_days"],
                         "q4_oracle_healthy_alarmed": mo["cm_drives"]["FP_healthy_alarmed"]})
    return pd.DataFrame(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    # 목표 디스크 재현율 (예: --target-recall 0.7). 주면 그 목표와 80%를 중심으로 보고한다.
    ap.add_argument("--target-recall", type=float, default=None)
    # 추가로 볼 저장 모델: 이름=모델파일[:제외할 짝 파일] (예: "teammate LR=target_h7_m10_logreg_teammate_raw")
    ap.add_argument("--models", nargs="*", default=[])
    a = ap.parse_args()
    out, fig_data = [], []
    specs = [("1:1 baseline LightGBM", "round1_lgbm_h7", "round1_pairs_h7.csv", "best_f1")]
    if (C.MODELS_DIR / "best_model.json").exists():
        specs.append(("06 best", "best_model", None, "fa1_smoothed"))
    for spec in a.models:
        nm, rest = spec.split("=", 1)
        mn, _, ex = rest.partition(":")
        specs.append((nm, mn, ex or None, "fa1_smoothed"))
    for name, mn, ex, key in specs:
        r, curve, nf, nh = sweep(name, mn, ex, key)
        out.append(r)
        fig_data.append((name, curve))
        print(f"{name}: Q4 failed drives={nf}, healthy drives={nh}")
    res = pd.concat(out, ignore_index=True)
    res.to_csv(C.RESULTS_DIR / "recall_sweep_h7.csv", index=False)
    fx = fixed_points(specs)
    if len(fx):
        fx.to_csv(C.RESULTS_DIR / "recall_sweep_h7_fixed_holdout.csv", index=False)
        print("\n[holdout에서 정한 임계값을 Q4에 고정 적용]")
        print(fx.round(4).to_string(index=False))
    if a.target_recall is not None:
        keep = {f"recall>={int(a.target_recall*100)}%", "recall>=80%"}
        print(f"\n[Q4-oracle 목표 {sorted(keep)}]")
        print(res[res["point"].isin(keep)].round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, curve in fig_data:
        ax.plot([c[1] for c in curve], [c[0] * 100 for c in curve], label=name)
    ax.set_xlabel("healthy drives with >=1 alarm (Q4)")
    ax.set_ylabel("drive recall within 7 days (%)")
    ax.set_title("Recall vs false-alarm drives, H=7, 2025 Q4")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / "recall_sweep_h7.png", dpi=110)
    cols = ["model", "point", "threshold", "drive_recall_7d", "false_alarms_per_1000_drive_days",
            "healthy_drives_alarmed", "healthy_drives", "precision", "lead_time_days_median",
            "rows_TP", "rows_FP", "rows_FN", "rows_TN", "drives_TP_caught_7d", "drives_FN_missed",
            "drives_FP_healthy_alarmed", "drives_TN_healthy_quiet"]
    print(res[[c for c in cols if c in res.columns]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
