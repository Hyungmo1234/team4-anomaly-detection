"""
04단계: 고장 전조 신호 분석 — "고장 훨씬 전에 어떤 SMART 값이 어떻게 변하기 시작하나,
        그 조건이 맞으면 실제로 H일 안 고장 확률이 몇 %인가"

원칙
  * 발견(학습 분기 2025 Q2+Q3)과 확률 계산(검증 분기 2025 Q4)을 완전히 나눈다.
    학습 분기에서는 '어떤 특성이 언제부터 벌어지나'만 찾고, 확률은 계산하지 않는다.
  * 전조는 '고장 순간의 값'이 아니라 '미리 보이는 신호'여야 하므로, 학습 쪽에서는
    고장 직전 7일(GAP, days_to_failure 0~6)을 빼고 본다.

[학습 쪽: 전조 찾기]  (라운드 1의 1:1 매칭 짝 results/round1_pairs_h{H}.csv 사용)
  A) 정렬 비교: 고장 디스크와 짝지은 정상 디스크를 '고장일 기준 며칠 전(t)'으로 줄 세우고
     t-60 ~ t-8 구간에서 날마다 두 그룹을 비교한다.
       - 중앙값·평균, 구간 시작(t-60 쪽 첫 관측) 대비 값이 늘어난 디스크 비율(delta>0 %)
       - 분리도 AUC = P(고장 디스크 값 > 정상 디스크 값) (0.5 = 차이 없음)
     → 특성마다 '벌어지기 시작한 날(onset)' = |AUC-0.5| >= 0.1 이 t-8까지 계속 유지되는 가장 이른 날,
       '세기' = t-8 시점 AUC 와 t-30~t-8 평균 AUC. 일찍·크게 벌어지는 순으로 순위.
     출력: precursor_divergence_daily_h{H}.csv, precursor_ranking_h{H}.csv, precursor_curves_h{H}.png
  B) 전조 모델(SHAP용): 양성 = 고장 디스크의 7 <= t < 7+H 구간(고장 직전 7일을 뺀 H일),
     음성 = 짝지은 정상 디스크의 같은 날들. 이 데이터로 LightGBM을 학습하고
     TreeSHAP(LightGBM 내장 pred_contrib = shap.TreeExplainer와 같은 알고리즘)으로 전역 중요도와
     값이 어디서부터 고장 쪽(SHAP>0)으로 기우는지(turning_point)를 구한다.
     출력: shap_importance_h{H}.csv, shap_dependence_h{H}_*.png
  C) 얕은 결정트리(깊이 3·4, class_weight=balanced)를 같은 데이터로 학습 → 사람이 읽는 규칙.

[검증 쪽: 확률 계산]  2025 Q4 전체 HGST (실제 비율), 학습에 쓴 디스크 제외
  - 상위 전조 특성의 값 구간(경계는 학습 분기 값 분포에서만 정함)별
    P(H일 안 고장 | 구간), 기준 비율 대비 lift, 디스크 수, 고장 디스크 수, 선행 시간
  - 결정트리 잎(규칙)별 같은 지표
  - 임계값 스캔: "X > a"(또는 고장 쪽이 낮으면 "X < a")일 때 확률이 1% / 5% / 10%를 처음 넘는 a
  출력: precursor_q4_bins_h{H}.csv, precursor_q4_rules_h{H}_d{3,4}.csv/.txt,
        precursor_q4_thresholds_h{H}.csv, precursor_summary_h{H}.json

실행 (01_round1_matched_1to1.py --horizon H 를 먼저 실행해 둘 것 — 같은 짝을 쓰기 위해):
  python 04_precursor_analysis.py --horizon 7
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")                     # 화면 없이 PNG 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

import common as C

GAP = 7              # 고장 직전 7일은 전조 찾기에서 뺀다
T_MIN, T_MAX = 8, 60  # 정렬 비교 구간: 고장 60일 전 ~ 8일 전
AUC_GAP = 0.10       # |AUC-0.5| 가 이 이상이면 '벌어졌다'
TOP_N = 12           # 검증 쪽에서 확률을 계산할 상위 전조 특성 수
N_PLOTS = 6
LEVELS = [0.01, 0.05, 0.10]   # '쓸모 있는' 확률 수준
LEAD_WINDOW = 60     # 선행 시간: 고장 전 60일 안에서 조건이 처음 맞은 날


# ── 학습 쪽 A) 정렬 비교 ───────────────────────────────────────────
def aligned_panel(tr: pd.DataFrame, pairs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """짝마다 고장 디스크·정상 디스크 행을 '고장일 기준 t일 전'으로 정렬한다.
    정상 디스크의 t = 짝의 고장일 - 그 날짜 (같은 달력 날짜 기준이라 환경이 같다)."""
    f = tr[tr["serial_number"].isin(set(pairs["failed_serial"]))][["serial_number", "date", "days_to_failure"] + cols]
    f = f.rename(columns={"days_to_failure": "t"}).assign(group="failed")
    f["pair"] = f["serial_number"].astype(str)
    c = tr[tr["serial_number"].isin(set(pairs["control_serial"]))][["serial_number", "date"] + cols].copy()
    m = pairs.set_index("control_serial")
    key = c["serial_number"].astype(str)
    c["t"] = (key.map(m["fail_date"]).astype("datetime64[ns]") - c["date"]).dt.days
    c["pair"] = key.map(m["failed_serial"])
    c = c.assign(group="control")
    p = pd.concat([f, c], ignore_index=True)
    p["serial_number"] = p["serial_number"].astype(str)
    return p


def divergence(panel: pd.DataFrame, cols: list[str]):
    """날짜(t)별로 두 그룹을 비교하고, 특성별 onset·세기를 구한다."""
    w = panel[(panel["t"] >= T_MIN) & (panel["t"] <= T_MAX)].copy()
    # 구간 시작값 대비 변화(delta): 디스크마다 가장 이른(=t가 가장 큰) 관측값을 기준으로
    w = w.sort_values(["serial_number", "t"], ascending=[True, False])
    first = w.groupby("serial_number")[cols].transform("first")
    rows = []
    for col in cols:
        delta_pos = (w[col] - first[col]) > 0
        for t, g in w.assign(_d=delta_pos).groupby("t"):
            a = g.loc[g.group == "failed", col].dropna(); b = g.loc[g.group == "control", col].dropna()
            if len(a) < 20 or len(b) < 20:
                continue
            y = np.r_[np.ones(len(a)), np.zeros(len(b))]
            auc = roc_auc_score(y, np.r_[a, b]) if np.unique(np.r_[a, b]).size > 1 else 0.5
            rows.append({"feature": col, "t": int(t), "n_failed": len(a), "n_control": len(b),
                         "median_failed": a.median(), "median_control": b.median(),
                         "mean_failed": a.mean(), "mean_control": b.mean(),
                         "pct_delta_pos_failed": g.loc[g.group == "failed", "_d"].mean(),
                         "pct_delta_pos_control": g.loc[g.group == "control", "_d"].mean(),
                         "auc": auc})
    daily = pd.DataFrame(rows)
    rank = []
    for col, g in daily.groupby("feature"):
        g = g.sort_values("t")                              # t=8 부터 먼 과거로
        sep = (g["auc"] - 0.5).abs() >= AUC_GAP
        # t-8부터 거꾸로 올라가며 연속으로 벌어져 있는 가장 먼 날 = onset
        onset = None
        for t, s in zip(g["t"], sep):
            if s:
                onset = int(t)
            else:
                break
        near = g[g["t"] <= 30]
        r8 = g.iloc[0]
        rank.append({"feature": col, "onset_days_before_failure": onset or 0,
                     "auc_t8": r8["auc"], "mean_auc_t8_t30": near["auc"].mean(),
                     "direction": "higher_in_failed" if near["auc"].mean() >= 0.5 else "lower_in_failed",
                     "median_failed_t8": r8["median_failed"], "median_control_t8": r8["median_control"],
                     "pct_delta_pos_failed_t8": r8["pct_delta_pos_failed"],
                     "pct_delta_pos_control_t8": r8["pct_delta_pos_control"]})
    rank = pd.DataFrame(rank)
    rank["strength"] = (rank["mean_auc_t8_t30"] - 0.5).abs()
    rank = rank.sort_values(["onset_days_before_failure", "strength"], ascending=False).reset_index(drop=True)
    return daily, rank


# ── 학습 쪽 B) SHAP 전환점 ─────────────────────────────────────────
def turning_point(x: np.ndarray, sv: np.ndarray, nbins: int = 20):
    """값을 분위수 구간으로 나눠 구간별 평균 SHAP이 처음 0을 넘는 구간의 하한 (그 값부터 고장 쪽으로 기움)"""
    ok = ~np.isnan(x)
    x, sv = x[ok], sv[ok]
    if len(x) < 50:
        return None
    qs = np.unique(np.quantile(x, np.linspace(0, 1, nbins + 1)))
    if len(qs) < 2:
        return None
    idx = np.clip(np.searchsorted(qs, x, side="right") - 1, 0, len(qs) - 2)
    for i in range(len(qs) - 1):
        m = sv[idx == i]
        if len(m) >= 20 and m.mean() > 0:
            return float(qs[i])
    return None


def make_edges(s: pd.Series) -> list[float]:
    """구간 경계 (학습 분기 값으로만 정함).
    0이 절반 넘는 카운터형: 0 / (0, 양수 중앙값] / (중앙값, 양수 90%] / 그 이상, 그 외: 5분위수"""
    s = s.dropna()
    if len(s) == 0:
        return []
    if (s == 0).mean() > 0.5:
        pos = s[s > 0]
        if len(pos) == 0:
            return []
        q50, q90 = np.quantile(pos, [0.5, 0.9])
        edges = [-np.inf, 0, q50, q90, np.inf]
    else:
        edges = [-np.inf, *np.quantile(s, [0.2, 0.4, 0.6, 0.8]), np.inf]
    return sorted(set(float(e) for e in edges))


# ── 검증 쪽 공통: 조건 → 확률·선행 시간 ────────────────────────────
def condition_stats(va: pd.DataFrame, mask: np.ndarray, base: float) -> dict:
    """조건(mask)이 맞는 Q4 디스크·일에서 P(H일 안 고장), lift, 디스크 수, 선행 시간"""
    sub = va[mask]
    fd = sub[sub["is_failed_drive"] & (sub["days_to_failure"] < LEAD_WINDOW)]
    lead = fd.groupby("serial_number", observed=True)["days_to_failure"].max()
    n_failed_total = va.loc[va["is_failed_drive"], "serial_number"].nunique()
    p = float(sub["label"].mean()) if len(sub) else np.nan
    return {"rows": int(len(sub)), "drives": int(sub["serial_number"].nunique()),
            "pos_rows": int(sub["label"].sum()), "p_fail_within_H": p, "lift": p / base if base else np.nan,
            "failed_drives_flagged_60d": int(len(lead)),
            "share_of_q4_failures": len(lead) / max(n_failed_total, 1),
            "lead_time_median_days": float(lead.median()) if len(lead) else None}


def leaf_rules(tree: DecisionTreeClassifier, feats: list[str]) -> dict[int, str]:
    t = tree.tree_
    rules = {}

    def walk(node, conds):
        if t.children_left[node] == -1:
            rules[node] = " AND ".join(conds) if conds else "(전체)"
            return
        f, thr = feats[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f"{f} <= {thr:.4g}"])
        walk(t.children_right[node], conds + [f"{f} > {thr:.4g}"])
    walk(0, [])
    return rules


def main():
    ap = argparse.ArgumentParser()
    C.add_horizon_arg(ap)
    a = ap.parse_args()
    C.set_horizon(a.horizon)
    T, H = C.tag(), C.HORIZON
    sha = C.git_sha()
    print(f"[commit] {sha}  H={H}")
    meta = json.loads((C.MODELS_DIR / f"round1_lgbm_{T}.json").read_text(encoding="utf-8"))
    feats, base_feats = meta["features"], meta["base_features"]

    # ════ 학습 쪽 (2025 Q2+Q3): 전조 찾기만, 확률 계산 없음 ════
    tr, _, _ = C.prepare(C.TRAIN_QUARTERS, base_feats)
    pairs = pd.read_csv(C.RESULTS_DIR / f"round1_pairs_{T}.csv", parse_dates=["start", "fail_date"],
                        dtype={"failed_serial": str, "control_serial": str})
    panel = aligned_panel(tr, pairs, feats)
    del tr
    # A) 정렬 비교
    daily, rank = divergence(panel, feats)
    daily.to_csv(C.RESULTS_DIR / f"precursor_divergence_daily_{T}.csv", index=False)
    rank.to_csv(C.RESULTS_DIR / f"precursor_ranking_{T}.csv", index=False)
    print("[A] 일찍·크게 벌어지는 특성:\n" + rank.head(12).round(3).to_string(index=False))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, f in zip(axes.flat, rank["feature"].head(N_PLOTS)):
        g = daily[daily.feature == f].sort_values("t")
        ax.plot(-g["t"], g["median_failed"], c="red", label="failed (median)")
        ax.plot(-g["t"], g["median_control"], c="steelblue", label="matched control (median)")
        ax2 = ax.twinx(); ax2.plot(-g["t"], g["auc"], c="gray", ls=":", label="AUC"); ax2.set_ylim(0, 1)
        on = rank.loc[rank.feature == f, "onset_days_before_failure"].iloc[0]
        if on:
            ax.axvline(-on, c="orange", ls="--")
        ax.set_title(f"{f} (onset t-{on})", fontsize=9); ax.set_xlabel("days before failure")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"Failed vs matched control, t-{T_MAX}..t-{T_MIN} (train 2025 Q2+Q3)")
    fig.tight_layout(); fig.savefig(C.RESULTS_DIR / f"precursor_curves_{T}.png", dpi=110); plt.close(fig)

    # B) 전조 모델 데이터: 고장 직전 7일 제외
    pos = panel[(panel.group == "failed") & (panel.t >= GAP) & (panel.t < GAP + H)]
    neg = panel[(panel.group == "control") & (panel.t >= GAP) & (panel.t < GAP + H)]
    pre = pd.concat([pos.assign(y=1), neg.assign(y=0)], ignore_index=True)
    print(f"[B] 전조 학습 데이터 (t {GAP}~{GAP+H-1}일 전): 양성 {len(pos):,}행 / 음성 {len(neg):,}행")
    model, name = C.make_tree()
    model.fit(pre[feats], pre["y"])
    contrib = model.booster_.predict(pre[feats], pred_contrib=True) if hasattr(model, "booster_") else None
    imp = None
    if contrib is not None:
        sv = contrib[:, :-1]
        imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(axis=0)})
        imp["turning_point"] = [turning_point(pre[f].to_numpy(dtype="float64"), sv[:, i]) for i, f in enumerate(feats)]
        imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        imp.to_csv(C.RESULTS_DIR / f"shap_importance_{T}.csv", index=False)
        print("[B] SHAP 상위:\n" + imp.head(10).round(4).to_string(index=False))
        for i, f in enumerate(imp["feature"].head(N_PLOTS)):
            j = feats.index(f); x = pre[f].to_numpy(dtype="float64"); y = pre["y"].to_numpy()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(x[y == 0], sv[y == 0, j], s=4, alpha=0.3, label="control")
            ax.scatter(x[y == 1], sv[y == 1, j], s=6, alpha=0.5, c="red", label=f"failed, t-{GAP}..t-{GAP+H-1}")
            if np.nanmax(x) > 100 and np.nanmin(x) >= 0:
                ax.set_xscale("symlog")
            ax.axhline(0, c="gray", lw=0.8)
            tp = imp.loc[imp.feature == f, "turning_point"].iloc[0]
            if tp is not None and not pd.isna(tp):
                ax.axvline(tp, c="orange", ls="--", label=f"SHAP>0 from {tp:.4g}")
            ax.set_xlabel(f); ax.set_ylabel("SHAP (log-odds)"); ax.legend(fontsize=7)
            ax.set_title(f"{f}  precursor model H={H}")
            fig.tight_layout(); fig.savefig(C.RESULTS_DIR / f"shap_dependence_{T}_{i+1}_{f}.png", dpi=110); plt.close(fig)

    # C) 얕은 결정트리 (같은 데이터)
    fill = lambda X: X.fillna(0)      # diff7 앞부분 결측 = 변화 없음(0)
    trees = {}
    for depth in (3, 4):
        dt = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", min_samples_leaf=50,
                                    random_state=C.SEED)
        dt.fit(fill(pre[feats]).to_numpy(dtype="float32"), pre["y"])
        trees[depth] = dt

    # 상위 전조 특성 = 정렬 비교 순위 + SHAP 순위를 합친 목록, 구간 경계는 학습 분기 값(정렬 패널)에서만
    top = list(dict.fromkeys(list(rank["feature"].head(TOP_N)) + (list(imp["feature"].head(6)) if imp is not None else [])))
    ref = panel[(panel.t >= GAP)]
    edges = {f: make_edges(ref[f]) for f in top}
    direction = dict(zip(rank["feature"], rank["direction"]))
    # 임계값 후보: 학습 분기 고장 디스크(t>=7) 값의 분위수
    cand = {f: np.unique(np.nanquantile(pos[f].to_numpy(dtype="float64"), np.linspace(0.05, 0.99, 60)))
            for f in top if pos[f].notna().any()}
    del panel, pre

    # ════ 검증 쪽 (2025 Q4, 실제 비율): 확률은 여기서만 ════
    va, _, _ = C.prepare([C.VALID_QUARTER], base_feats)
    used = set(pairs["failed_serial"]) | set(pairs["control_serial"])
    va = va[~va["serial_number"].astype(str).isin(used)].reset_index(drop=True)
    base = float(va["label"].mean())
    print(f"[Q4] rows={len(va):,} drives={va.serial_number.nunique():,} "
          f"failed={va.loc[va.is_failed_drive,'serial_number'].nunique()} base P(fail within {H}d)={base:.5f}")

    rows = []
    for f in top:
        e = edges[f]
        if len(e) < 3:
            continue
        b = pd.cut(va[f], e, include_lowest=True)
        for iv in b.cat.categories:
            rows.append({"feature": f, "bin": str(iv), **condition_stats(va, (b == iv).to_numpy(), base)})
    bins = pd.DataFrame(rows)
    bins.insert(1, "horizon_days", H)
    bins.to_csv(C.RESULTS_DIR / f"precursor_q4_bins_{T}.csv", index=False)

    thr_rows = []
    for f, cs in cand.items():
        up = direction.get(f, "higher_in_failed") == "higher_in_failed"
        x = va[f].to_numpy(dtype="float64")
        scan = []
        for c in cs:
            m = (x > c) if up else (x < c)
            if m.sum() >= 100:
                scan.append((c, condition_stats(va, m, base)))
        row = {"feature": f, "condition": f"{f} {'>' if up else '<'} a", "horizon_days": H}
        for lv in LEVELS:
            hit = [(c, s) for c, s in scan if s["p_fail_within_H"] >= lv]
            if hit:
                c, s = hit[0] if up else hit[-1]
                row.update({f"a_for_p{int(lv*100)}": c, f"p_at_a{int(lv*100)}": s["p_fail_within_H"],
                            f"lift_at_a{int(lv*100)}": s["lift"], f"drives_at_a{int(lv*100)}": s["drives"],
                            f"failures_caught_at_a{int(lv*100)}": s["failed_drives_flagged_60d"],
                            f"lead_median_at_a{int(lv*100)}": s["lead_time_median_days"]})
        if scan:
            best = max(scan, key=lambda z: z[1]["p_fail_within_H"])
            row.update({"max_p": best[1]["p_fail_within_H"], "a_at_max_p": best[0], "lift_at_max_p": best[1]["lift"],
                        "drives_at_max_p": best[1]["drives"]})
        thr_rows.append(row)
    thr = pd.DataFrame(thr_rows)
    thr.to_csv(C.RESULTS_DIR / f"precursor_q4_thresholds_{T}.csv", index=False)
    show = [c for c in ["condition", "a_for_p1", "p_at_a1", "lift_at_a1", "drives_at_a1", "failures_caught_at_a1",
                        "lead_median_at_a1", "a_for_p5", "p_at_a5", "max_p", "a_at_max_p"] if c in thr.columns]
    print("[Q4] 임계값 스캔:\n" + thr[show].round(4).to_string(index=False))

    tree_summary = []
    for depth, dt in trees.items():
        rules = leaf_rules(dt, feats)
        leaf = dt.apply(fill(va[feats]).to_numpy(dtype="float32"))
        st = pd.DataFrame([{"leaf": int(l), "rule": rules[int(l)], **condition_stats(va, leaf == l, base)}
                           for l in np.unique(leaf)]).sort_values("p_fail_within_H", ascending=False)
        st.insert(0, "horizon_days", H)
        st.to_csv(C.RESULTS_DIR / f"precursor_q4_rules_{T}_d{depth}.csv", index=False)
        with open(C.RESULTS_DIR / f"precursor_q4_rules_{T}_d{depth}.txt", "w", encoding="utf-8") as fh:
            fh.write(f"# 전조 결정트리 (깊이 {depth}) — 학습: 2025 Q2+Q3 매칭 짝, 고장 {GAP}~{GAP+H-1}일 전 vs 정상 같은 날\n")
            fh.write(f"# 확률: 2025 Q4 실제 비율에서 그 규칙에 맞는 디스크·일 중 {C.label_name()}=1 비율 "
                     f"(기준 {base:.5f}), commit {sha}\n\n")
            fh.write(export_text(dt, feature_names=feats, decimals=3) + "\n")
            for _, r in st.iterrows():
                fh.write(f"IF {r['rule']}\n   → Q4 P(고장 {H}일 안) {r['p_fail_within_H']:.3%} (x{r['lift']:.1f}), "
                         f"{r['rows']:,}행 / {r['drives']:,}대, 고장 {r['failed_drives_flagged_60d']}대 포착 "
                         f"(Q4 고장의 {r['share_of_q4_failures']:.0%}), 선행 중앙값 {r['lead_time_median_days']}일\n")
        t0 = st.iloc[0]
        tree_summary.append({"depth": depth, **t0.to_dict()})
        print(f"[Q4 tree d{depth}] 최고 위험 규칙: {t0['rule']} → P={t0['p_fail_within_H']:.3%} "
              f"(x{t0['lift']:.1f}, {t0['drives']}대, 고장 {t0['failed_drives_flagged_60d']}대, 선행 {t0['lead_time_median_days']}일)")

    C.save_json({"commit": sha, "horizon_days": H, "gap_days": GAP, "q4_base_rate": base,
                 "ranking_top": rank.head(12).to_dict("records"),
                 "shap_top": imp.head(10).to_dict("records") if imp is not None else None,
                 "q4_thresholds": thr.to_dict("records"), "q4_tree_top_rules": tree_summary},
                f"precursor_summary_{T}.json")


if __name__ == "__main__":
    main()
