"""
공통 모듈: 데이터 로딩, 라벨링, 추세 특성, 디스크 단위 매칭, 평가 지표.

라운드 1(01_round1_matched_1to1.py)과 라운드 2(02_round2_easyensemble.py)가
똑같은 로딩·매칭·평가 규칙을 쓰도록 여기에 모아 둔다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # 저장소 루트
DATA_DIR = ROOT / "data" / "hgst"           # 분기별 HGST csv.gz 위치 (git에는 안 올림)
RESULTS_DIR = HERE / "results"

# ── 데이터 범위 ────────────────────────────────────────────────
# 학습: 2025 Q2(형모 담당) + 바로 다음 분기 2025 Q3 → HGST 고장 약 400건 확보
# 검증: 그 다음 분기 2025 Q4 (학습과 기간이 겹치지 않는 '미래' 분기, 실제 비율 그대로)
TRAIN_QUARTERS = ["2025_Q2", "2025_Q3"]
VALID_QUARTER = "2025_Q4"

# 라벨 기간 H (일). 기본 7 → fail_within_7d. 스크립트의 --horizon 인자나 환경변수 HGST_HORIZON으로 바꾼다.
# 라벨 = 고장일 당일 + 그 전 H-1일 = 1, 나머지 = 0
HORIZON = int(os.environ.get("HGST_HORIZON", 7))


def set_horizon(h: int) -> None:
    """라벨 기간을 바꾼다. add_labels/evaluate 등이 이 전역값을 읽는다."""
    global HORIZON
    HORIZON = int(h)


def label_name() -> str:
    return f"fail_within_{HORIZON}d"


def tag() -> str:
    """결과·모델 파일 이름에 붙이는 라벨 기간 표시 (예: h30)"""
    return f"h{HORIZON}"


def add_horizon_arg(ap) -> None:
    """각 스크립트 공통 --horizon 인자"""
    ap.add_argument("--horizon", type=int, default=HORIZON,
                    help="라벨 기간(일): 고장 전 H일 안의 날을 양성으로 (기본 7, 환경변수 HGST_HORIZON)")
SEED = 42
HOLDOUT_FRAC = 0.2   # 학습 분기 디스크 중 20%는 임계값 조정용(실제 비율)으로 떼어 둔다

META = ["date", "serial_number", "model", "failure"]
# 나이(사용 시간) 계열은 매칭 기준이므로 특성에서 뺀다.
# → 모델이 '나이'가 아니라 SMART 값의 차이로 고장을 구분하게 하기 위함.
AGE_COLS = {"smart_9_raw", "smart_9_normalized", "smart_240_raw", "smart_240_normalized"}
# 7일 변화량(diff7)을 만들 핵심 누적 카운터 (HGST에서 실제로 값이 찍히는 것만 자동 선택)
TREND_BASE = ["smart_1_raw", "smart_2_raw", "smart_3_raw", "smart_5_raw", "smart_7_raw",
              "smart_8_raw", "smart_10_raw", "smart_22_raw", "smart_192_raw", "smart_193_raw",
              "smart_194_raw", "smart_196_raw", "smart_197_raw", "smart_198_raw", "smart_199_raw"]
# 규칙 기반 비교선: 재할당/보류/교정불가 섹터 중 하나라도 0보다 크면 경보
RULE_COLS = ["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]


# ── 1. 로딩 ───────────────────────────────────────────────────
def load_quarters(quarters: list[str], columns: list[str] | None = None,
                  tail_days: dict | None = None) -> pd.DataFrame:
    """분기 csv.gz를 읽어 하나로 합친다 (메모리 절약형).
    - SMART 값은 float32, 50만 행씩 나눠 읽는다.
    - columns: 필요한 SMART 열만 읽기 (없으면 전부 읽고, 파일 전체가 빈 열은 버림)
    - tail_days: {분기이름: 일수} — 그 분기는 마지막 N일만 남긴다 (Q4 특성 계산용 Q3 꼬리)"""
    frames = []
    for q in quarters:
        # '2025_Q4' 같은 분기 이름이면 data/hgst/ 에서 찾고, 파일 경로를 주면 그 파일을 그대로 읽는다
        path = Path(q) if str(q).endswith((".csv", ".csv.gz")) else DATA_DIR / f"{q}_HGST.csv.gz"
        name = Path(str(q)).name
        head = pd.read_csv(path, nrows=0).columns
        smart = [c for c in head if c.startswith("smart_") and (columns is None or c in columns)]
        keep_n = (tail_days or {}).get(name) or (tail_days or {}).get(str(q))
        parts = []
        for ch in pd.read_csv(path, usecols=META + smart, chunksize=500_000,
                              dtype={c: "float32" for c in smart} | {"failure": "int8"},
                              parse_dates=["date"]):
            parts.append(ch)
            if keep_n:   # 파일은 날짜순이므로, 지금까지 본 마지막 날 기준 N일보다 오래된 행은 바로 버린다
                last = ch["date"].max()
                parts = [p[p["date"] > last - pd.Timedelta(days=keep_n)] for p in parts]
        df = pd.concat(parts, ignore_index=True)
        del parts
        if columns is None:   # 이 분기에서 값이 하나도 없는 SMART 열은 버린다
            df = df.drop(columns=[c for c in smart if df[c].isna().all()])
        df["serial_number"] = df["serial_number"].astype("category")
        df["model"] = df["model"].astype("category")
        df["quarter"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    del frames
    # 같은 디스크·같은 날짜가 중복된 행이 있으면 하나만 남긴다
    df = df.drop_duplicates(["serial_number", "date"]).sort_values(["serial_number", "date"])
    df["serial_number"] = df["serial_number"].astype("category")
    df["model"] = df["model"].astype("category")
    return df.reset_index(drop=True)


# ── 2. 라벨 ───────────────────────────────────────────────────
def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """디스크별 고장일을 찾아 fail_within_{H}d 라벨을 'label' 열에 붙인다.

    - 고장 디스크: failure==1 이 찍힌 날(마지막 관측일)이 고장일.
    - days_to_failure = 고장일 - 해당 날짜 (정상 디스크는 NaN)
    - 0 <= days_to_failure < 7 인 날만 1, 나머지는 0.
    - 고장일 이후에 다시 찍힌 행(드물게 있음)은 버린다.
    """
    fail_date = df.loc[df["failure"] == 1].groupby("serial_number", observed=True)["date"].max()
    df["fail_date"] = df["serial_number"].map(fail_date).astype("datetime64[ns]")
    days = (df["fail_date"] - df["date"]).dt.days
    df = df[~(days < 0)].copy()
    df["days_to_failure"] = days[~(days < 0)].astype("float32")
    df["label"] = ((df["days_to_failure"] >= 0) & (df["days_to_failure"] < HORIZON)).astype("int8")
    df["is_failed_drive"] = df["fail_date"].notna()
    return df


# ── 3. 특성 ───────────────────────────────────────────────────
def pick_features(df: pd.DataFrame) -> list[str]:
    """학습 분기에서 값이 실제로 있는 SMART 열만 특성으로 고른다.
    (결측 50% 이상이거나 값이 하나뿐인 열은 정보가 없으므로 제외)"""
    cols = []
    for c in df.columns:
        if not c.startswith("smart_") or c in AGE_COLS:
            continue
        s = df[c]
        if s.isna().mean() < 0.5 and s.nunique(dropna=True) > 1:
            cols.append(c)
    return cols


def add_trend_features(df: pd.DataFrame, base_cols: list[str]) -> list[str]:
    """디스크별 7일 변화량(diff7)을 붙인다.
    고장은 '값이 크다'보다 '최근에 늘고 있다'에서 먼저 드러나는 경우가 많기 때문.
    (행이 날짜순으로 정렬돼 있다는 전제. 하루 빠진 날이 있으면 근사치)"""
    g = df.groupby("serial_number", observed=True, sort=False)
    new = []
    for c in base_cols:
        if c not in df.columns:
            continue
        df[f"{c}_diff7"] = (df[c] - g[c].shift(7)).astype("float32")
        new.append(f"{c}_diff7")
    return new


def prepare(quarters: list[str], base_feats: list[str] | None = None):
    """로딩 → 라벨 → 특성까지 한 번에. base_feats를 주면 그 목록을 그대로 쓴다(검증 분기용)."""
    df = add_labels(load_quarters(quarters))
    if base_feats is None:
        base_feats = pick_features(df)
    for c in base_feats:                       # 검증 분기에 없는 열은 결측으로
        if c not in df.columns:
            df[c] = np.float32(np.nan)
    # 쓰지 않는 SMART 열은 메모리 절약을 위해 버린다 (나이·규칙 비교선 열은 남김)
    keep_extra = {"smart_9_raw"} | set(RULE_COLS)
    drop = [c for c in df.columns if c.startswith("smart_") and c not in base_feats and c not in keep_extra]
    df = df.drop(columns=drop)
    trend = add_trend_features(df, [c for c in TREND_BASE if c in base_feats])
    return df, base_feats, base_feats + trend


# ── 모델 ─────────────────────────────────────────────────────
def make_tree(seed: int = SEED, n_estimators: int = 400):
    """트리 모델: LightGBM이 있으면 LightGBM, 없으면 sklearn HistGradientBoosting.
    트리 모델은 결측(NaN)을 그대로 다루므로 diff7의 앞부분 결측도 문제없다."""
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.03, num_leaves=31,
                                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                                  verbose=-1), "LightGBM"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, random_state=seed), "HistGradientBoosting"


def _signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def make_logreg():
    """비교선 모델: 로지스틱 회귀. 결측은 0으로 채우고, 값 범위가 큰 카운터는 log 변환 후 표준화."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=0),
                         FunctionTransformer(_signed_log), StandardScaler(),
                         LogisticRegression(max_iter=3000))


# ── 4. 디스크 단위 매칭 ──────────────────────────────────────────
def drive_table(df: pd.DataFrame) -> pd.DataFrame:
    """디스크 1대 = 1행 요약 (모델, 첫/마지막 관측일, 고장 여부, 마지막 나이)."""
    t = df.groupby("serial_number", observed=True).agg(
        model=("model", "first"), first_date=("date", "min"), last_date=("date", "max"),
        failed=("is_failed_drive", "max"), age_last=("smart_9_raw", "last"))
    return t


def match_controls(df: pd.DataFrame, failed_serials, healthy_serials, n_sets: int = 1,
                   max_date_gap: int = 3, seed: int = SEED) -> list[pd.DataFrame]:
    """고장 디스크마다 '같은 모델 + 고장 시점 나이가 가장 비슷한' 정상 디스크를 짝짓는다.

    - 비교 시점: 고장 디스크의 고장일 T. 정상 디스크의 T일 나이(smart_9_raw)와
      고장 디스크의 고장일 나이 차이가 가장 작은 것을 고른다.
      (T일에 기록이 없으면 ±max_date_gap일 안의 가장 가까운 날로 대신)
    - 같은 날짜를 기준으로 비교하므로 계절·데이터센터 환경 차이도 같이 맞춰진다.
    - 복원 없음: 한 번 쓴 정상 디스크는 다른 짝이나 다른 세트에 다시 쓰지 않는다.
    - n_sets>1 이면 1번 세트=가장 가까운 짝, 2번 세트=그다음 가까운 짝 ... (라운드 2 EasyEnsemble용)
    - 후보가 적은 모델의 고장 디스크부터 먼저 짝지어 후보가 바닥나는 일을 줄인다.
    """
    rng = np.random.default_rng(seed)
    failed_serials, healthy_serials = set(failed_serials), set(healthy_serials)
    fr = df[df["serial_number"].isin(failed_serials)]
    fails = fr.groupby("serial_number", observed=True).agg(
        model=("model", "first"), start=("date", "min"), fail_date=("fail_date", "first"),
        age_f=("smart_9_raw", "last")).reset_index()
    fails["serial_number"] = fails["serial_number"].astype(str)
    h = df.loc[df["serial_number"].isin(healthy_serials), ["serial_number", "model", "date", "smart_9_raw"]].copy()
    h["serial_number"] = h["serial_number"].astype(str)
    h = h.dropna(subset=["smart_9_raw"])
    h_first = h.groupby("serial_number")["date"].min()
    h["first_date"] = h["serial_number"].map(h_first)
    groups = {k: v for k, v in h.groupby(["model", "date"], observed=True)}

    # 후보 수가 적은 모델부터 처리
    model_cnt = h.groupby("model", observed=True)["serial_number"].nunique()
    fails["n_cand"] = fails["model"].map(model_cnt).fillna(0)
    fails = fails.sample(frac=1, random_state=seed).sort_values("n_cand", kind="stable")

    used: set = set()
    sets = [[] for _ in range(n_sets)]
    for k in range(n_sets):                      # k번째로 가까운 짝 = k번째 세트
        for f in fails.itertuples():
            cand = None
            for gap in range(max_date_gap + 1):  # T일 → T±1일 → ... 순서로 찾기
                for d in ([0] if gap == 0 else [-gap, gap]):
                    key = (f.model, f.fail_date + pd.Timedelta(days=d))
                    if key in groups:
                        c = groups[key]
                        c = c[~c["serial_number"].isin(used)]
                        # 정상 디스크가 고장 디스크의 관측 시작일(+3일)부터 있어야 같은 길이 비교 가능
                        c = c[c["first_date"] <= f.start + pd.Timedelta(days=3)]
                        if len(c):
                            cand = c if cand is None else pd.concat([cand, c])
                if cand is not None and len(cand):
                    break
            if cand is None or not len(cand) or pd.isna(f.age_f):
                continue
            gaps = (cand["smart_9_raw"] - f.age_f).abs().to_numpy()
            gaps = gaps + rng.uniform(0, 1e-3, len(gaps))   # 동점은 무작위로
            best = cand.iloc[int(np.nanargmin(gaps))]
            used.add(best["serial_number"])
            sets[k].append(dict(failed_serial=f.serial_number, control_serial=best["serial_number"],
                                model=f.model, start=f.start, fail_date=f.fail_date,
                                age_failed=float(f.age_f), age_control=float(best["smart_9_raw"]),
                                age_gap_h=float(abs(best["smart_9_raw"] - f.age_f))))
    return [pd.DataFrame(s) for s in sets]


def build_matched_rows(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """짝 목록 → 학습 행.
    고장 디스크는 관측 기간 전체(시작일~고장일)를, 짝지은 정상 디스크는 '같은 기간'의 행을 쓴다.
    → 두 디스크의 경과를 같은 길이로 통째로 비교하는 셈."""
    f_rows = df[df["serial_number"].isin(set(pairs["failed_serial"]))]
    span = pairs.set_index("control_serial")[["start", "fail_date"]]
    c_rows = df[df["serial_number"].isin(set(pairs["control_serial"]))].copy()
    key = c_rows["serial_number"].astype(str)
    s = key.map(span["start"]).astype("datetime64[ns]")
    e = key.map(span["fail_date"]).astype("datetime64[ns]")
    c_rows = c_rows[(c_rows["date"] >= s) & (c_rows["date"] <= e)]
    return pd.concat([f_rows, c_rows], ignore_index=True)


def split_drives(df: pd.DataFrame, frac: float = HOLDOUT_FRAC, seed: int = SEED):
    """학습 분기 디스크를 '학습 풀'과 '임계값 조정용(holdout)'으로 디스크 단위로 나눈다.
    고장/정상 각각 같은 비율로 떼어 holdout은 실제 고장 비율을 그대로 유지한다."""
    t = drive_table(df)
    rng = np.random.default_rng(seed)
    hold = set()
    for flag in (True, False):
        s = t.index[t["failed"] == flag].to_numpy()
        hold |= set(rng.choice(s, int(round(len(s) * frac)), replace=False))
    pool = set(t.index) - hold
    return t, pool, hold


# ── 5. 평가 ───────────────────────────────────────────────────
def tune_threshold(y, score) -> dict:
    """holdout(실제 비율)에서 임계값 두 가지를 고른다.
    - best_f1: F1이 가장 높은 임계값 (재현율·정밀도 균형)
    - fa1: 오탐이 1,000대·일당 1건 이하가 되는 가장 낮은 임계값 (운영 예산 기준)"""
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    best_f1 = float(t[i])
    neg = (np.asarray(y) == 0)
    n = len(y)
    fa1 = None
    for thr in np.unique(np.quantile(score, np.linspace(0.90, 1.0, 2001))):
        if ((score >= thr) & neg).sum() / n * 1000 <= 1.0:
            fa1 = float(thr)
            break
    return {"best_f1": best_f1, "fa1": fa1 if fa1 is not None else float(np.max(score))}


def evaluate(df: pd.DataFrame, score: np.ndarray, thr: float, lead_window: int = 30,
             pred: np.ndarray | None = None) -> dict:
    """실제 비율 데이터에서의 지표. 정확도는 불균형 때문에 쓰지 않는다.

    행(디스크·일) 기준: 재현율, 정밀도, F1, PR-AUC, ROC-AUC,
                       오탐 = 1,000대·일당 오탐 수 (오탐 행 수 / 전체 행 수 × 1000)
    디스크 기준: 고장 디스크 중 고장 전 7일 안에 한 번이라도 경보한 비율(drive_recall),
               정상 디스크 중 한 번이라도 경보가 울린 비율(healthy_drive_alarm_rate),
               선행 시간 = 고장 전 30일 안에서 처음 경보한 날 ~ 고장일 (일)
    """
    y = df["label"].to_numpy()
    # pred를 따로 주면(예: k/n일 경보 평활화 결과) 그걸 경보로 쓰고, PR-AUC는 원래 점수로 계산
    pred = (score >= thr) if pred is None else np.asarray(pred, dtype=bool)
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    out = {
        "rows": int(len(y)), "pos_rows": int(y.sum()),
        "drives": int(df["serial_number"].nunique()),
        "failed_drives": int(df.loc[df["is_failed_drive"], "serial_number"].nunique()),
        "threshold": float(thr),
        "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
        "pr_auc": float(average_precision_score(y, score)) if y.sum() else None,
        "roc_auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None,
        "false_alarms_per_1000_drive_days": fp / max(len(y), 1) * 1000,
        "pos_rate_baseline_pr_auc": float(y.mean()),
    }
    # 행(디스크·일) 기준 혼동행렬: 양성 = 고장 전 7일 안의 날
    out["cm_rows"] = {"TP": tp, "FP": fp, "FN": fn, "TN": int(len(y) - tp - fp - fn)}
    out["f1"] = 2 * out["recall"] * out["precision"] / max(out["recall"] + out["precision"], 1e-12)
    d = pd.DataFrame({"s": df["serial_number"].astype(str).to_numpy(), "pred": pred, "y": y,
                      "dtf": df["days_to_failure"].to_numpy(), "failed": df["is_failed_drive"].to_numpy()})
    fd = d[d["failed"]]
    # ── 라벨 기간(H)과 상관없는 공통 잣대 ──
    # 디스크 재현율: 고장 전 7일(0~6일) / 30일(0~29일) 안에 한 번이라도 경보했는가
    caught = fd[fd["pred"] & (fd["dtf"] < 7)]["s"].unique()
    out["drive_recall_7d"] = len(caught) / max(fd["s"].nunique(), 1)
    early = fd[fd["pred"] & (fd["dtf"] < lead_window)].groupby("s")["dtf"].max()
    out["drive_recall_30d"] = len(early) / max(fd["s"].nunique(), 1)
    # 라벨 기간 H 안(고장 전 0~H-1일)에 잡았는가 — 모델 선정 기준
    out["drive_recall_H"] = fd[fd["pred"] & (fd["dtf"] < HORIZON)]["s"].nunique() / max(fd["s"].nunique(), 1)
    # 정상 디스크(검증 기간에 고장 안 남)에 울린 경보 = 확실한 오탐. 1,000대·일당
    out["fa_healthy_per_1000_drive_days"] = float((d["pred"] & ~d["failed"]).sum() / max(len(d), 1) * 1000)
    out["horizon_days"] = HORIZON
    out["lead_time_days_median"] = float(early.median()) if len(early) else None
    out["lead_time_days_mean"] = float(early.mean()) if len(early) else None
    hd = d[~d["failed"]]
    h_alarm = hd.groupby("s")["pred"].any()
    out["healthy_drive_alarm_rate"] = float(h_alarm.mean()) if len(hd) else None
    # 디스크 기준 혼동행렬
    #   고장 디스크: 고장 전 7일 안에 한 번이라도 경보 = 잡음(TP), 아니면 놓침(FN)
    #   정상 디스크: 기간 중 한 번이라도 경보 = 오경보(FP), 한 번도 없음 = 정상(TN)
    n_fd = int(fd["s"].nunique())
    out["cm_drives"] = {"TP_caught_7d": int(len(caught)), "FN_missed": n_fd - int(len(caught)),
                        "caught_30d": int(len(early)),
                        "FP_healthy_alarmed": int(h_alarm.sum()), "TN_healthy_quiet": int((~h_alarm).sum())}
    return out


def format_confusion(name: str, m: dict) -> str:
    """혼동행렬 두 개(행 기준, 디스크 기준)를 읽기 쉬운 표로 만든다."""
    r, d = m["cm_rows"], m["cm_drives"]
    w = max(len(f"{v:,}") for v in list(r.values()) + list(d.values())) + 2
    f = lambda v: f"{v:>{w},}"
    return "\n".join([
        f"── {name}  (H={m.get('horizon_days', HORIZON)}, threshold={m['threshold']:.4f})",
        f"  [행 기준: 디스크·일]          예측 경보     예측 정상",
        f"    실제 고장 전 H일 (양성)  {f(r['TP'])}  {f(r['FN'])}",
        f"    실제 그 외 (음성)        {f(r['FP'])}  {f(r['TN'])}",
        f"  [디스크 기준]                 경보 있음     경보 없음",
        f"    고장 디스크 (7일 안)     {f(d['TP_caught_7d'])}  {f(d['FN_missed'])}",
        f"    정상 디스크 (기간 중)    {f(d['FP_healthy_alarmed'])}  {f(d['TN_healthy_quiet'])}",
    ])


def rule_score(df: pd.DataFrame) -> np.ndarray:
    """규칙 기반 비교선: smart_5/187/197/198 raw 중 하나라도 > 0 이면 1."""
    cols = [c for c in RULE_COLS if c in df.columns]
    return (df[cols].fillna(0) > 0).any(axis=1).astype("float32").to_numpy()


def save_json(obj, name: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# ── 모델 저장·불러오기 ───────────────────────────────────────────
MODELS_DIR = HERE / "models"
def label_def() -> str:
    return (f"{label_name()}: 고장일(failure==1인 마지막 관측일) 포함 {HORIZON}일 이내의 날 = 1, "
            f"그 외 = 0 (디스크·일 단위)")


def git_sha() -> str:
    """지금 실행 중인 코드의 커밋 SHA. 커밋 안 된 수정이 있으면 '-dirty'를 붙인다."""
    import subprocess
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "*.py", "*.json", "*.csv"],
                                cwd=HERE) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def lib_versions() -> dict:
    import sklearn
    v = {"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__}
    try:
        import lightgbm
        v["lightgbm"] = lightgbm.__version__
    except ImportError:
        pass
    return v


def save_model(obj, name: str, meta: dict) -> None:
    """모델(또는 모델 리스트)을 joblib으로, 옆에 메타데이터 JSON을 같이 저장한다.
    메타데이터만 있으면 03_validate_saved_model.py가 같은 특성을 다시 만들어 검증할 수 있다."""
    import joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, MODELS_DIR / f"{name}.joblib", compress=3)
    meta = {"name": name, "label": label_def(), "label_name": label_name(), "horizon_days": HORIZON, "libs": lib_versions(), **meta}
    (MODELS_DIR / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")


def predict_scores(obj, frame: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """모델 하나면 그 확률, 리스트(EasyEnsemble)면 확률 평균.
    로지스틱 회귀 파이프라인은 학습 때처럼 float64 배열로 넣는다."""
    from sklearn.pipeline import Pipeline
    models = obj if isinstance(obj, list) else [obj]
    out = np.zeros(len(frame), dtype="float64")
    step = 250_000   # 메모리 절약: 25만 행씩 나눠 예측 (LR 파이프라인은 변환마다 사본을 만든다)
    for i in range(0, len(frame), step):
        part = frame.iloc[i:i + step][feats]
        for m in models:
            X = part.to_numpy(dtype="float64" if isinstance(m, Pipeline) else "float32")
            out[i:i + step] += m.predict_proba(X)[:, 1]
    return out / len(models)


# ── 확장 특성 (06 모델 선정용) ─────────────────────────────────────
# 핵심 SMART 속성마다 과거 창만 쓰는 특성을 만든다 (미래 정보 누출 없음: shift/rolling/cummax는 모두 과거 방향)
#   _d7 / _d30 : 7일·30일 전 대비 변화량
#   _max30     : 최근 30일 최대값
#   _ever      : 관측 시작 이후 한 번이라도 0보다 컸는가 (0/1)
KEY_ATTRS = [5, 187, 188, 197, 198, 9, 12, 192, 193, 194, 1, 3, 4, 7, 10, 22, 196, 199]


def add_extended_features(df: pd.DataFrame):
    """확장 특성을 계산해 (df, 새 열 이름 목록)을 돌려준다. 열을 한꺼번에 붙여 메모리 조각화를 줄인다."""
    g = df.groupby("serial_number", observed=True, sort=False)
    cols = {}
    for a in KEY_ATTRS:
        c = f"smart_{a}_raw"
        if c not in df.columns or df[c].isna().mean() > 0.5:
            continue
        cols[f"{c}_d7"] = (df[c] - g[c].shift(7)).astype("float32")
        cols[f"{c}_d30"] = (df[c] - g[c].shift(30)).astype("float32")
        cols[f"{c}_max30"] = (g[c].rolling(30, min_periods=1).max()
                              .reset_index(level=0, drop=True).astype("float32"))
        cols[f"{c}_ever"] = ((df[c].fillna(0) > 0).astype("int8")
                             .groupby(df["serial_number"], observed=True).cummax().astype("float32"))
    df = pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)
    return df, list(cols)


def prepare_ext(quarters, base_feats: list[str] | None = None, history=None, history_days: int = 35):
    """확장 특성 버전의 prepare.
    history: 특성 계산용으로만 앞에 붙이는 이전 분기(예: Q4 검증 때 Q3). 그 행들은 마지막에 버린다.
             → Q4 첫 30일도 30일 변화량·30일 최대값을 제대로 계산할 수 있다.
    나이(smart_9)도 여기서는 특성에 넣는다 (1:1 매칭이 아닌 표본에서는 의미 있는 정보)."""
    hist = list(history or [])
    names = {Path(str(q)).name for q in hist}
    need = None
    if base_feats is not None:   # 검증 때는 필요한 열만 읽어 메모리를 아낀다
        need = set(base_feats) | {"smart_9_raw"} | set(RULE_COLS) | {f"smart_{a}_raw" for a in KEY_ATTRS}
    df = load_quarters(hist + list(quarters), columns=need,
                       tail_days={n: history_days for n in names} if hist else None)
    df = add_labels(df)
    if base_feats is None:
        base_feats = pick_features(df) + [c for c in ("smart_9_raw", "smart_9_normalized")
                                          if c in df.columns and df[c].notna().mean() > 0.5]
    for c in base_feats:
        if c not in df.columns:
            df[c] = np.float32(np.nan)
    keep_extra = {"smart_9_raw"} | set(RULE_COLS)
    df = df.drop(columns=[c for c in df.columns if c.startswith("smart_") and c not in base_feats
                          and c not in keep_extra and not any(c == f"smart_{a}_raw" for a in KEY_ATTRS)])
    df = df.reset_index(drop=True)
    df, ext = add_extended_features(df)
    if hist:
        df = df[~df["quarter"].isin(names)].reset_index(drop=True)
    return df, base_feats, base_feats + ext



# ── 팀원 HGST 열 집합 (raw만, normalized 없음) ─────────────────────────
# 팀원이 HGST에서 쓰는 열: serial_number, model, capacity_bytes, datacenter, cluster_id, vault_id, pod_id,
# pod_slot_num, is_legacy_format, manufacturer + 아래 SMART raw. 모델 특성에는 SMART raw만 쓰고,
# 우리 확장 특성(7일·30일 변화량, 30일 최대, 한 번이라도 0 초과)을 같은 방식으로 붙인다.
TEAMMATE_RAW_IDS = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 18, 22, 183, 184, 187, 188, 189, 190, 191,
                    192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 240, 241, 242, 254]


def add_derived_features(df: pd.DataFrame, base_cols: list[str]):
    """주어진 raw 열마다 _d7, _d30, _max30, _ever 를 붙인다 (add_extended_features와 같은 정의, 과거 창만 사용)."""
    g = df.groupby("serial_number", observed=True, sort=False)
    cols = {}
    for c in base_cols:
        cols[f"{c}_d7"] = (df[c] - g[c].shift(7)).astype("float32")
        cols[f"{c}_d30"] = (df[c] - g[c].shift(30)).astype("float32")
        cols[f"{c}_max30"] = (g[c].rolling(30, min_periods=1).max()
                              .reset_index(level=0, drop=True).astype("float32"))
        cols[f"{c}_ever"] = ((df[c].fillna(0) > 0).astype("int8")
                             .groupby(df["serial_number"], observed=True).cummax().astype("float32"))
    df = pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)
    return df, list(cols)


def prepare_teammate_raw(quarters, base_feats: list[str] | None = None, history=None, history_days: int = 35):
    """팀원 raw 열 집합으로 (df, base_feats, feats, dropped)를 만든다.
    base_feats=None(학습 분기)이면 학습 분기에서 전부 결측이거나 값이 하나뿐(상수)인 raw 열을 버리고 기록한다.
    검증 분기에서는 학습 때 정한 base_feats를 그대로 넘긴다."""
    hist = list(history or [])
    names = {Path(str(q)).name for q in hist}
    want = [f"smart_{a}_raw" for a in TEAMMATE_RAW_IDS]
    df = load_quarters(hist + list(quarters), columns=want + ["smart_9_raw"],
                       tail_days={n: history_days for n in names} if hist else None)
    df = add_labels(df)
    dropped = {}
    if base_feats is None:
        train_rows = ~df["quarter"].isin(names)
        base_feats = []
        for c in want:
            if c not in df.columns or df.loc[train_rows, c].isna().all():
                dropped[c] = "all_nan"
            elif df.loc[train_rows, c].nunique(dropna=True) <= 1:
                dropped[c] = "constant"
            else:
                base_feats.append(c)
    for c in base_feats:
        if c not in df.columns:
            df[c] = np.float32(np.nan)
    df = df.drop(columns=[c for c in df.columns if c.startswith("smart_") and c not in base_feats
                          and c != "smart_9_raw"])
    df = df.reset_index(drop=True)
    df, ext = add_derived_features(df, base_feats)
    if hist:
        df = df[~df["quarter"].isin(names)].reset_index(drop=True)
    return df, base_feats, base_feats + ext, dropped


# ── 범주형 열 원-핫 인코딩 (--onehot) ─────────────────────────────────
# model(학습 분기에서 디스크 100대 미만인 희귀 모델은 'other'로 묶음), datacenter 를 원-핫, is_legacy_format 은 0/1.
# serial_number, vault_id, pod_id, pod_slot_num, cluster_id 는 개별 디스크·위치를 가리키는 고윳값 많은 ID라 과적합·누출 위험으로 쓰지 않는다.
# manufacturer 는 HGST 안에서 상수라 쓰지 않는다. 인코더는 학습 분기(Q2+Q3)에서만 맞추고, 처음 보는 값은 무시(전부 0)한다.
ONEHOT_COLS = ["model", "datacenter", "is_legacy_format"]
RARE_MODEL_MIN_DRIVES = 100


def attach_onehot_source(df: pd.DataFrame, quarters, history=None, history_days: int = 35) -> pd.DataFrame:
    """prepare_* 가 읽지 않는 datacenter, is_legacy_format 을 (serial_number, date)로 붙인다."""
    hist = list(history or [])
    names = {Path(str(q)).name for q in hist}
    parts = []
    for q in hist + list(quarters):
        path = DATA_DIR / f"{q}_HGST.csv.gz"
        x = pd.read_csv(path, usecols=["date", "serial_number", "datacenter", "is_legacy_format"], parse_dates=["date"],
                        dtype={"serial_number": str})
        if Path(str(q)).name in names:
            x = x[x["date"] > x["date"].max() - pd.Timedelta(days=history_days)]
        parts.append(x)
    x = pd.concat(parts, ignore_index=True).drop_duplicates(["serial_number", "date"])
    key = pd.DataFrame({"serial_number": df["serial_number"].astype(str).to_numpy(), "date": df["date"].to_numpy()})
    m = key.merge(x, on=["serial_number", "date"], how="left")
    df = df.copy()
    df["datacenter"] = m["datacenter"].to_numpy()
    df["is_legacy_format"] = m["is_legacy_format"].to_numpy()
    return df


class OneHotFeatures:
    """학습 분기에서 맞춘 원-핫 변환기. 저장 모델과 함께 메타데이터로 남길 수 있게 범주 목록을 들고 있는다."""

    def __init__(self):
        self.rare_models: set = set()
        self.columns: list[str] = []
        self.enc = None

    def _prep(self, df):
        mdl = df["model"].astype(str).where(~df["model"].astype(str).isin(self.rare_models), "other")
        return pd.DataFrame({"model": mdl.to_numpy(), "datacenter": df["datacenter"].astype(str).to_numpy()})

    def fit(self, df):
        from sklearn.preprocessing import OneHotEncoder
        cnt = df.groupby(df["model"].astype(str), observed=True)["serial_number"].nunique()
        self.rare_models = set(cnt[cnt < RARE_MODEL_MIN_DRIVES].index)
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="float32")
        self.enc.fit(self._prep(df))
        self.columns = [f"oh_{c}" for c in self.enc.get_feature_names_out(["model", "datacenter"])] + ["legacy_flag"]
        return self

    def transform(self, df):
        z = self.enc.transform(self._prep(df))
        legacy = df["is_legacy_format"].astype(str).str.lower().isin(["true", "1"]).astype("float32").to_numpy()
        out = pd.DataFrame(z, columns=self.columns[:-1], index=df.index)
        out["legacy_flag"] = legacy
        return out

    def add_to(self, df):
        return pd.concat([df, self.transform(df)], axis=1)

    def spec(self) -> dict:
        return {"rare_models": sorted(self.rare_models), "columns": self.columns,
                "categories": {k: list(map(str, v)) for k, v in zip(["model", "datacenter"], self.enc.categories_)}}


# ── 경보 평활화: 최근 n일 중 k일 이상 점수가 임계값을 넘으면 경보 ──────────────
SMOOTH_RULES = [(1, 1), (2, 3), (3, 7)]


def smooth_scores(df: pd.DataFrame, score: np.ndarray, k: int, n: int) -> np.ndarray:
    """'최근 n일 중 k일 이상 >= thr' 은 '최근 n일 점수 중 k번째로 큰 값 >= thr' 과 같다.
    그래서 디스크별 최근 n일의 k번째 큰 점수를 미리 구해 두면 임계값을 바꿔 가며 빠르게 볼 수 있다.
    (df는 디스크·날짜순 정렬 전제. 관측이 k일 미만이면 경보 없음)"""
    if n == 1:
        return np.asarray(score, dtype="float64")
    s = pd.Series(np.asarray(score, dtype="float64"))
    g = s.groupby(df["serial_number"].astype(str).to_numpy(), sort=False)
    lags = np.column_stack([g.shift(j).to_numpy() for j in range(n)])
    lags = np.where(np.isnan(lags), -np.inf, lags)
    return -np.sort(-lags, axis=1)[:, k - 1]


def threshold_for_fa(df: pd.DataFrame, s: np.ndarray, budget: float = 1.0) -> float:
    """오탐(라벨 0인 날의 경보)이 1,000대·일당 budget건 이하가 되는 가장 낮은 임계값."""
    y = df["label"].to_numpy()
    neg = np.sort(s[y == 0])[::-1]
    allowed = int(np.floor(budget * len(s) / 1000))
    if allowed >= len(neg):
        return float(-np.inf)
    return float(np.nextafter(neg[allowed], np.inf))



def threshold_for_drive_recall(df: pd.DataFrame, s: np.ndarray, target: float = 0.7) -> float:
    """디스크 재현율(고장 디스크 중 고장 전 H일 안에 한 번이라도 경보)이 target 이상이 되는 '가장 높은' 임계값.
    임계값이 높을수록 오탐이 적으므로, 목표 재현율을 지키면서 오탐을 가장 적게 하는 임계값이다.
    고장 디스크마다 '고장 전 H일 안의 최고 점수'를 구해 큰 순서로 늘어놓고, 목표 대수만큼 잡히는 지점을 고른다.
    임계값은 학습 분기의 holdout에서 정하고, Q4에는 그 값을 그대로 적용한다 (Q4를 보고 고르지 않기)."""
    d = pd.DataFrame({"sn": df["serial_number"].astype(str).to_numpy(), "s": np.asarray(s, dtype="float64"),
                      "dtf": df["days_to_failure"].to_numpy(), "failed": df["is_failed_drive"].to_numpy()})
    n_failed = d.loc[d["failed"], "sn"].nunique()
    win = d[d["failed"] & (d["dtf"] >= 0) & (d["dtf"] < HORIZON)]
    best = np.sort(win.groupby("sn")["s"].max().to_numpy())[::-1]
    need = int(np.ceil(target * n_failed - 1e-9))
    if need <= 0:
        return float(np.inf)
    if len(best) < need:
        return float(-np.inf)   # 창 안에 관측이 없는 고장 디스크가 많아 목표를 못 채우는 경우: 전부 경보
    return float(best[need - 1])


# ── 특성 가지치기 결과로 정한 축소 특성 집합 (09_feature_pruning.py 결과, LOG.md 참고) ──
def load_feature_list(name: str) -> list[str] | None:
    """--features full 이면 None(전체), reduced 이면 feature_sets.json 의 reduced 목록."""
    if name in (None, "full"):
        return None
    path = HERE / "feature_sets.json"
    sets = json.loads(path.read_text(encoding="utf-8"))
    if name == "teammate_raw" and name not in sets:
        return None
    return sets[name]
