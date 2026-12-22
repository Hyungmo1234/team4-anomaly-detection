r"""HGST 최종 모델 HistGB(A:IF피처) 저장 스크립트.

원본: HGST_Ensemble_IsolationForest_FullData.ipynb (코드 커밋 a782230, PC 실행 결과 9cc8174).
원본 실행은 모델 파일을 저장하지 않았으므로, 같은 설계·피처·시드·중앙값으로
IsolationForest + HistGB 만 다시 학습해 2단계 최종 모델을 joblib 하나로 저장한다.

설계 (원본과 동일)
  - 1단계: 2025 Q2 ~ 2026 Q1 학습 → 2026 Q2 검증에서 목표 Drive Recall 70%(고위험)·80%(주의) 임계값 고정
  - 2단계: 2025 Q2 ~ 2026 Q2 재학습 → 2026 Q3 에 Q2 고정 임계값 그대로 적용
  - 피처 44개 = 기본 SMART 17 + 7일/14일 변화량 20 + 섹터 증가 플래그 6 + IsolationForest 이상 점수 1
  - 결측 대체: 2025 Q2 ~ 2026 Q1 중앙값 (1·2단계 모두 동일)

원본과의 차이 (결과에 영향 없음)
  - XGBoost·LR(SGD)·앙상블은 학습하지 않는다 (HistGB 점수 계산에 쓰이지 않음).
  - 1단계 IsolationForest 객체도 버리지 않고 변수에 담아 두었다가 함께 저장한다.
  - 노트북 표시(display)·그림 코드를 print 로 바꿨다.

사용법 (저장소 루트 또는 이 폴더에서):
  python experiments/hyohyun_full_data/save_hgst_histgb_if.py
데이터: C:\Users\LT-013\team4-data\HGST (환경변수 HGST_DATA_ROOT 로 바꿀 수 있음)
"""

import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

RUN_T0 = time.time()
KST = timezone(timedelta(hours=9))
RUN_START = datetime.now(KST)

# ============================================================
# 실행 설정
# ============================================================
DATA_ROOT = Path(os.environ.get("HGST_DATA_ROOT", r"C:\Users\LT-013\team4-data\HGST"))
# 저장 위치: 이 스크립트가 있는 폴더의 models/ (기존 results/hgst_ensemble 결과는 건드리지 않는다)
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"
MODEL_PATH = MODEL_DIR / "hgst_histgb_if.joblib"
META_PATH = MODEL_DIR / "hgst_histgb_if.json"
RUN_METRICS_PATH = MODEL_DIR / "hgst_histgb_if_run_metrics.csv"

CHUNK_SIZE = 200_000
RANDOM_STATE = 42
WINDOW_DAYS = 30

# 시간 기준 분할 (days since 1970-01-01)
VAL_SPLIT_DATE = "2026-04-01"    # 2025 Q2 ~ 2026 Q1 학습 / 2026 Q2 검증
TEST_SPLIT_DATE = "2026-07-01"   # 2025 Q2 ~ 2026 Q2 최종 학습 / 2026 Q3 최종 테스트
VAL_SPLIT_ORD = int(np.datetime64(VAL_SPLIT_DATE, "D").astype("int64"))
TEST_SPLIT_ORD = int(np.datetime64(TEST_SPLIT_DATE, "D").astype("int64"))

# Delta 피처 대상 핵심 전조 SMART 10개
DELTA_TARGET_COLS = [
    "smart_5_raw", "smart_196_raw", "smart_197_raw", "smart_198_raw",
    "smart_1_raw", "smart_7_raw", "smart_192_raw", "smart_193_raw",
    "smart_194_raw", "smart_199_raw",
]
SECTOR_FLAG_COLS = ["smart_5_raw", "smart_196_raw", "smart_197_raw", "smart_198_raw"]

# IsolationForest 및 배치 설정
IFOREST_SAMPLE = 500_000
BATCH_SIZE = 500_000

# 기준선 (효현 단일 RF 전 데이터 실행 결과, 커밋 e2831bc)
BASELINE_RF = {
    "pr_auc": 0.0471,
    "roc_auc": 0.9384,
    "r70_fa": 17.14, "r70_fp_d": 649, "r70_dprec": 0.1472,
    "r80_fa": 29.09, "r80_fp_d": 971, "r80_dprec": 0.1165,
    "thr050_drec": 0.9119, "thr050_fa": 52.21, "thr050_fp_d": 1643, "thr050_dprec": 0.0811, "thr050_rprec": 0.0177,
}

files = sorted([
    p for p in DATA_ROOT.rglob("*")
    if p.is_file()
    and (p.name.lower().endswith(".csv") or p.name.lower().endswith(".csv.gz"))
    and not p.name.lower().startswith("hgst_sample")
    and not p.name.lower().startswith("hgst_failed")
])
if not files:
    raise FileNotFoundError(f"원본 파일을 찾지 못했습니다: {DATA_ROOT}")

print(f"데이터 폴더: {DATA_ROOT} ({len(files)}개 파일)")
print(f"결과 저장 폴더: {RESULT_DIR}")
print(pd.DataFrame({
    "상대경로": [str(p.relative_to(DATA_ROOT)) for p in files],
    "크기(MB)": [round(p.stat().st_size / 1_000_000, 1) for p in files],
}))



t0 = time.time()

drop_ids = [
    13, 15, 16, 17, 23, 24, 27, 71, 82,
    160, 161, 163, 164, 165, 166, 167, 168, 169,
    170, 171, 172, 173, 175, 176, 177, 178, 179, 180, 181, 182,
    202, 206, 210, 211, 212, 218, 220, 222, 223, 224, 225, 226,
    230, 231, 232, 233, 234, 235, 244, 245, 246, 247, 248,
    250, 251, 252, 255,
]
remove_ids = set(drop_ids + [22, 90])

seen_cols, seen_set = [], set()
for path in files:
    for col in pd.read_csv(path, nrows=0).columns:
        if col not in seen_set:
            seen_set.add(col)
            seen_cols.append(col)

cand_smart_cols = [
    col for col in seen_cols
    if col.strip().lower().startswith("smart_")
    and col.strip().lower().endswith("_raw")
    and len(col.strip().lower().split("_")) >= 3
    and col.strip().lower().split("_")[1].isdigit()
    and int(col.strip().lower().split("_")[1]) not in remove_ids
]

first_fail_ord = {}
non_null_counts = {c: 0 for c in cand_smart_cols}
total_raw_rows = 0
scan_cols = {"date", "serial_number", "failure"} | set(cand_smart_cols)

for i, path in enumerate(files, 1):
    for chunk in pd.read_csv(path, usecols=lambda c: c in scan_cols, chunksize=CHUNK_SIZE, na_values=[" ", ""], low_memory=False):
        total_raw_rows += len(chunk)
        for c in cand_smart_cols:
            if c in chunk.columns:
                non_null_counts[c] += int(chunk[c].notna().sum())
        f_num = pd.to_numeric(chunk["failure"], errors="coerce").fillna(0).to_numpy(dtype=np.int8)
        f_idx = np.flatnonzero(f_num == 1)
        if len(f_idx) > 0:
            sub_sn = chunk["serial_number"].iloc[f_idx].astype(str).to_numpy()
            sub_ord = pd.to_datetime(chunk["date"].iloc[f_idx], format="%Y-%m-%d", errors="coerce").to_numpy(dtype="datetime64[D]").astype("int64")
            for sn, d_ord in zip(sub_sn, sub_ord):
                if sn and sn != "nan":
                    prev = first_fail_ord.get(sn)
                    if prev is None or int(d_ord) < prev:
                        first_fail_ord[sn] = int(d_ord)
    print(f"[1차 스캔 {i}/{len(files)}] {path.name} 완료 (고유 고장 장비 {len(first_fail_ord):,}대)", flush=True)

valid_rates = pd.Series({c: non_null_counts[c] / max(total_raw_rows, 1) * 100.0 for c in cand_smart_cols})
smart_cols = valid_rates[valid_rates >= 90.0].index.tolist()
delta_cols = [c for c in DELTA_TARGET_COLS if c in smart_cols]
sector_cols = [c for c in SECTOR_FLAG_COLS if c in smart_cols]

# 3개 시간 블록 유효 행 수 사전 집계
n_b0 = 0  # 2025 Q2 ~ 2026 Q1
n_b1 = 0  # 2026 Q2 (검증)
n_b2 = 0  # 2026 Q3 (최종 테스트)
for path in files:
    for chunk in pd.read_csv(path, usecols=["date", "serial_number"], chunksize=CHUNK_SIZE, low_memory=False):
        d_ord = pd.to_datetime(chunk["date"], format="%Y-%m-%d", errors="coerce").to_numpy(dtype="datetime64[D]").astype("int64")
        f_ord = chunk["serial_number"].astype(str).map(first_fail_ord).to_numpy(dtype=np.float64)
        keep = np.isnan(f_ord) | (d_ord < f_ord)
        d_k = d_ord[keep]
        n_b0 += int((d_k < VAL_SPLIT_ORD).sum())
        n_b1 += int(((d_k >= VAL_SPLIT_ORD) & (d_k < TEST_SPLIT_ORD)).sum())
        n_b2 += int((d_k >= TEST_SPLIT_ORD).sum())

n_tr_val = n_b0
n_tr_full = n_b0 + n_b1
n_total = n_b0 + n_b1 + n_b2

feature_names = (
    list(smart_cols)
    + [f"{c}_d7" for c in delta_cols]
    + [f"{c}_d14" for c in delta_cols]
    + [f"{c}_pos_d7" for c in sector_cols]
    + ["any_sector_inc_7d", "any_sector_inc_14d", "iforest_anomaly_score"]
)
n_feat = len(feature_names)
if_col_idx = n_feat - 1

print(f"\n유효 SMART: {len(smart_cols)}개 | 최종 피처 수: {n_feat}개")
print(f"블록별 유효 행 수 -> [Q2~26Q1: {n_b0:,}] | [26Q2 검증: {n_b1:,}] | [26Q3 테스트: {n_b2:,}] | 총 {n_total:,}행")
print(f"X_all 단일 float32 배열 크기: {n_total * n_feat * 4 / 1e9:.2f} GB ({time.time()-t0:.1f}s)")



t0 = time.time()

X_all = np.zeros((n_total, n_feat), dtype=np.float32)
y_all = np.empty(n_total, dtype=np.int8)
sn_id_all = np.empty(n_total, dtype=np.int32)
date_ord_all = np.empty(n_total, dtype=np.int32)
dtf_all = np.empty(n_total, dtype=np.int32)  # 999999 = 정상 장비

sn_to_id = {}
pos0, pos1, pos2 = 0, n_tr_val, n_tr_full
load_cols = {"date", "serial_number"} | set(smart_cols)
n_base = len(smart_cols)

for i, path in enumerate(files, 1):
    f_t0 = time.time()
    for chunk in pd.read_csv(path, usecols=lambda c: c in load_cols, chunksize=CHUNK_SIZE, na_values=[" ", ""], low_memory=False):
        sn_str = chunk["serial_number"].astype(str)
        d_ord = pd.to_datetime(chunk["date"], format="%Y-%m-%d", errors="coerce").to_numpy(dtype="datetime64[D]").astype("int64")
        f_ord = sn_str.map(first_fail_ord).to_numpy(dtype=np.float64)

        keep = np.isnan(f_ord) | (d_ord < f_ord)
        if not keep.any():
            continue

        n_k = int(keep.sum())
        X_blk = np.full((n_k, n_base), np.nan, dtype=np.float32)
        for j, c in enumerate(smart_cols):
            if c in chunk.columns:
                X_blk[:, j] = pd.to_numeric(chunk[c].iloc[keep], errors="coerce").to_numpy(dtype=np.float32)

        d_k = d_ord[keep]
        f_k = f_ord[keep]
        dtf_k = d_k - f_k
        y_k = ((dtf_k >= -WINDOW_DAYS) & (dtf_k <= -1)).astype(np.int8)
        dtf_int = np.where(np.isnan(dtf_k), 999999, dtf_k).astype(np.int32)

        sn_k = sn_str.iloc[keep].to_numpy()
        ids_k = np.empty(n_k, dtype=np.int32)
        for k, s in enumerate(sn_k):
            sid = sn_to_id.get(s)
            if sid is None:
                sid = len(sn_to_id)
                sn_to_id[s] = sid
            ids_k[k] = sid

        m0 = d_k < VAL_SPLIT_ORD
        m1 = (d_k >= VAL_SPLIT_ORD) & (d_k < TEST_SPLIT_ORD)
        m2 = d_k >= TEST_SPLIT_ORD

        for mask, p_name in ((m0, 0), (m1, 1), (m2, 2)):
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            if p_name == 0:
                s_idx = pos0; pos0 += cnt
            elif p_name == 1:
                s_idx = pos1; pos1 += cnt
            else:
                s_idx = pos2; pos2 += cnt
            e_idx = s_idx + cnt
            X_all[s_idx:e_idx, :n_base] = X_blk[mask]
            y_all[s_idx:e_idx] = y_k[mask]
            sn_id_all[s_idx:e_idx] = ids_k[mask]
            date_ord_all[s_idx:e_idx] = d_k[mask].astype(np.int32)
            dtf_all[s_idx:e_idx] = dtf_int[mask]

    print(f"[2차 적재 {i}/{len(files)}] {path.name} 완료 ({time.time()-f_t0:.1f}s)", flush=True)

assert pos0 == n_tr_val and pos1 == n_tr_full and pos2 == n_total
n_all_drives = len(sn_to_id)
del sn_to_id
gc.collect()

# 1) 기본 17개 SMART 결측치: 2025 Q2~2026 Q1 중앙값으로 in-place 대체 (누수 차단)
base_medians = {}  # 저장용: 추론 때 같은 중앙값으로 결측 대체
for j in range(n_base):
    med = float(np.nanmedian(X_all[:n_tr_val, j]))
    if np.isnan(med):
        med = 0.0
    base_medians[smart_cols[j]] = med
    m_na = np.isnan(X_all[:, j])
    if m_na.any():
        X_all[m_na, j] = med

# 2) 장비별 시간 순 정렬 인덱스 (X_all 복사 없이 1컬럼씩 차분 계산)
t_d = time.time()
order = np.lexsort((date_ord_all, sn_id_all)).astype(np.int32)
s_sn = sn_id_all[order]
s_dt = date_ord_all[order]

# 7일 / 14일 lag 유효 마스크 (동일 장비 & 실제 날짜 차가 10일/18일 이내)
valid_7 = np.zeros(n_total, dtype=bool)
valid_7[7:] = (s_sn[7:] == s_sn[:-7]) & ((s_dt[7:] - s_dt[:-7]) <= 10)

valid_14 = np.zeros(n_total, dtype=bool)
valid_14[14:] = (s_sn[14:] == s_sn[:-14]) & ((s_dt[14:] - s_dt[:-14]) <= 18)

col_to_base_idx = {c: idx for idx, c in enumerate(smart_cols)}
d7_start = n_base
d14_start = d7_start + len(delta_cols)
pos7_start = d14_start + len(delta_cols)
any7_idx = pos7_start + len(sector_cols)
any14_idx = any7_idx + 1

any_inc_7 = np.zeros(n_total, dtype=np.float32)
any_inc_14 = np.zeros(n_total, dtype=np.float32)

for k, c in enumerate(delta_cols):
    b_idx = col_to_base_idx[c]
    vals = X_all[order, b_idx]

    d7 = np.zeros(n_total, dtype=np.float32)
    d7[7:] = np.where(valid_7[7:], vals[7:] - vals[:-7], 0.0)
    X_all[order, d7_start + k] = d7

    d14 = np.zeros(n_total, dtype=np.float32)
    d14[14:] = np.where(valid_14[14:], vals[14:] - vals[:-14], 0.0)
    X_all[order, d14_start + k] = d14

    if c in sector_cols:
        s_k = sector_cols.index(c)
        p7 = (d7 > 0).astype(np.float32)
        X_all[order, pos7_start + s_k] = p7
        any_inc_7 = np.maximum(any_inc_7, p7)
        any_inc_14 = np.maximum(any_inc_14, (d14 > 0).astype(np.float32))

X_all[order, any7_idx] = any_inc_7
X_all[order, any14_idx] = any_inc_14

del order, s_sn, s_dt, valid_7, valid_14, any_inc_7, any_inc_14
gc.collect()

print(f"Delta 피처 생성 완료 ({time.time()-t_d:.1f}s) | 전체 적재·전처리 {time.time()-t0:.1f}s")
print(f"  - Q2 검증셋: {n_b1:,}행 (target_30d=1: {int(y_all[n_tr_val:n_tr_full].sum()):,}행, {y_all[n_tr_val:n_tr_full].mean()*100:.4f}%)")
print(f"  - Q3 테스트: {n_b2:,}행 (target_30d=1: {int(y_all[n_tr_full:].sum()):,}행, {y_all[n_tr_full:].mean()*100:.4f}%)")



from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

def fit_and_score_iforest(X_fit, y_fit, X_score_targets, sample_n=IFOREST_SAMPLE):
    """정상 행 서브샘플로 IsolationForest 학습 후, 대상 뷰들에 -score_samples를 배치 산출"""
    rng = np.random.default_rng(RANDOM_STATE)
    norm_idx = np.flatnonzero(y_fit == 0)
    if len(norm_idx) > sample_n:
        pick = rng.choice(norm_idx, size=sample_n, replace=False)
    else:
        pick = norm_idx
    X_sub = np.array(X_fit[pick, :if_col_idx], dtype=np.float32, copy=True)

    iforest = IsolationForest(
        n_estimators=100,
        max_samples=256,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iforest.fit(X_sub)
    del X_sub
    gc.collect()

    scores = []
    for X_tgt in X_score_targets:
        out = np.empty(len(X_tgt), dtype=np.float32)
        for s in range(0, len(X_tgt), BATCH_SIZE):
            e = min(s + BATCH_SIZE, len(X_tgt))
            out[s:e] = (-iforest.score_samples(X_tgt[s:e, :if_col_idx])).astype(np.float32)
        scores.append(out)
    return iforest, scores


def fit_and_predict_histgb(X_tr, y_tr, X_ev, tag=""):
    """원본 fit_and_predict_all_models 의 HistGB 부분과 같은 설정으로 학습·예측"""
    # HistGradientBoostingClassifier (원본과 동일)
    t = time.time()
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=6,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    hgb.fit(X_tr, y_tr)
    p_hgb = np.empty(len(X_ev), dtype=np.float32)
    for s in range(0, len(X_ev), BATCH_SIZE):
        e = min(s + BATCH_SIZE, len(X_ev))
        p_hgb[s:e] = hgb.predict_proba(X_ev[s:e])[:, 1].astype(np.float32)
    print(f"[{tag}] HistGB 완료 ({time.time()-t:.1f}s)", flush=True)

    return hgb, p_hgb



class DriveEvalHelper:
    """특정 분할(Q2 검증 또는 Q3 테스트)에 대한 고속 드라이브·행 단위 평가기"""
    def __init__(self, sn_ids, y, dtf):
        uniq_sn, inv = np.unique(sn_ids, return_inverse=True)
        self.sn_local = inv.astype(np.int32)
        self.n_drives = len(uniq_sn)
        self.y = y
        self.dtf = dtf
        self.pos_mask = (y == 1)
        self.fail_drive_ids = np.unique(self.sn_local[self.pos_mask])
        self.n_fail = len(self.fail_drive_ids)
        self.n_normal = self.n_drives - self.n_fail
        self.is_fail_drive = np.zeros(self.n_drives, dtype=bool)
        self.is_fail_drive[self.fail_drive_ids] = True
        self.normal_row_mask = ~self.is_fail_drive[self.sn_local]

    def threshold_for_recall(self, score, target_recall):
        max_p = np.full(self.n_drives, -1e9, dtype=np.float32)
        np.maximum.at(max_p, self.sn_local[self.pos_mask], score[self.pos_mask])
        vals = np.sort(max_p[self.fail_drive_ids])[::-1]
        k = min(max(int(np.ceil(target_recall * len(vals))), 1), len(vals))
        return float(vals[k - 1])

    def eval_at(self, score, thr):
        pred = score >= thr
        caught_m = pred & self.pos_mask
        caught_ids = np.unique(self.sn_local[caught_m])
        tp_d = len(caught_ids)
        fn_d = self.n_fail - tp_d

        fp_norm_rows = pred & self.normal_row_mask
        fp_d = len(np.unique(self.sn_local[fp_norm_rows]))
        tn_d = self.n_normal - fp_d

        tp_r = int(caught_m.sum())
        fn_r = int(self.pos_mask.sum()) - tp_r
        fp_r = int((pred & ~self.pos_mask).sum())
        tn_r = len(self.y) - tp_r - fn_r - fp_r

        fa_1k = fp_r / max(len(self.y), 1) * 1000.0
        r_prec = tp_r / max(tp_r + fp_r, 1)
        r_rec = tp_r / max(tp_r + fn_r, 1)
        d_rec = tp_d / max(self.n_fail, 1)
        d_prec = tp_d / max(tp_d + fp_d, 1)

        if tp_d > 0:
            max_lead = np.zeros(self.n_drives, dtype=np.int32)
            np.maximum.at(max_lead, self.sn_local[caught_m], -self.dtf[caught_m])
            leads = max_lead[caught_ids]
            lead_mean = round(float(leads.mean()), 1)
            lead_med = round(float(np.median(leads)), 1)
        else:
            lead_mean, lead_med = 0.0, 0.0

        return {
            "thr": round(float(thr), 5),
            "Drive_Recall": round(d_rec, 4),
            "Drive_Precision": round(d_prec, 4),
            "Row_Recall": round(r_rec, 4),
            "Row_Precision": round(r_prec, 4),
            "TP_d": int(tp_d), "FN_d": int(fn_d), "FP_d": int(fp_d), "TN_d": int(tn_d),
            "FA_1k": round(fa_1k, 2),
            "Lead_Mean": lead_mean, "Lead_Med": lead_med,
            "TP_r": tp_r, "FN_r": fn_r, "FP_r": fp_r, "TN_r": tn_r,
        }

val_eval = DriveEvalHelper(sn_id_all[n_tr_val:n_tr_full], y_all[n_tr_val:n_tr_full], dtf_all[n_tr_val:n_tr_full])
test_eval = DriveEvalHelper(sn_id_all[n_tr_full:], y_all[n_tr_full:], dtf_all[n_tr_full:])
print(f"Q2 검증 장비: 전체 {val_eval.n_drives:,}대 (고장 {val_eval.n_fail}대 / 정상 {val_eval.n_normal:,}대)")
print(f"Q3 테스트 장비: 전체 {test_eval.n_drives:,}대 (고장 {test_eval.n_fail}대 / 정상 {test_eval.n_normal:,}대)")


# ============================================================
# 1단계: 2025 Q2 ~ 2026 Q1 학습 → 2026 Q2 검증에서 임계값 고정
# ============================================================
t_p1 = time.time()
X_tr_val = X_all[:n_tr_val]
y_tr_val = y_all[:n_tr_val]
X_val = X_all[n_tr_val:n_tr_full]
y_val = y_all[n_tr_val:n_tr_full]

print("=== [1단계] Q2 검증용 IsolationForest 학습 및 스코어링 ===", flush=True)
iforest_stage1, [if_tr_val, if_val] = fit_and_score_iforest(X_tr_val, y_tr_val, [X_tr_val, X_val])
X_tr_val[:, if_col_idx] = if_tr_val
X_val[:, if_col_idx] = if_val
del if_tr_val
gc.collect()

print("=== [1단계] Q2 검증용 HistGB 학습 ===", flush=True)
hgb_stage1, p_hgb_val = fit_and_predict_histgb(X_tr_val, y_tr_val, X_val, tag="Phase1-Q2Val")
sc_val = p_hgb_val  # 원본 build_ensemble_scores 의 "HistGB(A:IF피처)" = HistGB 확률 그대로

TARGET_RECALLS = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90]
q2_thresholds = {}
q2_rows = []
q2_pr = float(average_precision_score(y_val, sc_val))
q2_roc = float(roc_auc_score(y_val, sc_val))
for tr in TARGET_RECALLS:
    thr = val_eval.threshold_for_recall(sc_val, tr)
    q2_thresholds[tr] = thr
    m = val_eval.eval_at(sc_val, thr)
    q2_rows.append({"단계": "Q2검증", "목표_Recall": f"{int(tr*100)}%", "thr_full": repr(thr), **m})
    print(f"  Q2 목표 {int(tr*100)}%: thr={thr!r} | Drive Recall {m['Drive_Recall']} | FP_d {m['FP_d']} | FA {m['FA_1k']}", flush=True)
print(f"=== [1단계 완료 ({time.time()-t_p1:.1f}s)] Q2 PR-AUC {q2_pr:.4f} | ROC-AUC {q2_roc:.4f} ===", flush=True)

del p_hgb_val, sc_val, if_val
gc.collect()

# ============================================================
# 2단계: 2025 Q2 ~ 2026 Q2 재학습 → 2026 Q3 평가 (최종 모델)
# ============================================================
t_p2 = time.time()
X_tr_full = X_all[:n_tr_full]
y_tr_full = y_all[:n_tr_full]
X_test = X_all[n_tr_full:]
y_test = y_all[n_tr_full:]

print("=== [2단계] 최종 5개 분기 전체 IsolationForest 학습 및 스코어링 ===", flush=True)
iforest_stage2, [if_tr_full, if_test] = fit_and_score_iforest(X_tr_full, y_tr_full, [X_tr_full, X_test])
X_tr_full[:, if_col_idx] = if_tr_full
X_test[:, if_col_idx] = if_test
del if_tr_full
gc.collect()

print("=== [2단계] 최종 5개 분기 전체 HistGB 학습 ===", flush=True)
hgb_stage2, p_hgb_test = fit_and_predict_histgb(X_tr_full, y_tr_full, X_test, tag="Phase2-Full5Q")
sc_test = p_hgb_test

q3_pr = float(average_precision_score(y_test, sc_test))
q3_roc = float(roc_auc_score(y_test, sc_test))
q3_rows = []
for tr in TARGET_RECALLS:
    m_fix = test_eval.eval_at(sc_test, q2_thresholds[tr])
    q3_rows.append({"단계": "Q3_Q2고정", "목표_Recall": f"{int(tr*100)}%", "thr_full": repr(q2_thresholds[tr]), **m_fix})
for tr in TARGET_RECALLS:
    thr_or = test_eval.threshold_for_recall(sc_test, tr)
    m_or = test_eval.eval_at(sc_test, thr_or)
    q3_rows.append({"단계": "Q3_oracle", "목표_Recall": f"{int(tr*100)}%", "thr_full": repr(thr_or), **m_or})
print(f"=== [2단계 완료 ({time.time()-t_p2:.1f}s)] Q3 PR-AUC {q3_pr:.4f} | ROC-AUC {q3_roc:.4f} ===", flush=True)
metrics_df = pd.DataFrame(q2_rows + q3_rows)
print(metrics_df.to_string(index=False), flush=True)


# ============================================================
# 저장: 2단계 최종 모델 (IF + HistGB + 중앙값 + 피처 순서) 한 파일 + 짝 json
# ============================================================
def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except Exception as e:  # git 이 없으면 기록만 비움
        return f"unknown ({e})"

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

MODEL_DIR.mkdir(parents=True, exist_ok=True)
if MODEL_PATH.exists() or META_PATH.exists():
    raise FileExistsError(f"이미 저장된 모델이 있습니다(덮어쓰지 않음): {MODEL_PATH}")

bundle = {
    "model_name": "HistGB(A:IF피처)",
    "maker": "HGST",
    "iforest": iforest_stage2,          # 2단계 IsolationForest (5개 분기 정상 행 50만 서브샘플 학습)
    "histgb": hgb_stage2,              # 2단계 HistGB (IF 점수 포함 44개 피처)
    "iforest_stage1": iforest_stage1,  # 참고용: 1단계(임계값 선정) IF
    "histgb_stage1": hgb_stage1,       # 참고용: 1단계 HistGB
    "scaler": None,                    # HistGB·IF 모두 스케일러를 쓰지 않음
    "feature_names": list(feature_names),           # HistGB 입력 순서 (44개, 마지막이 iforest_anomaly_score)
    "iforest_input_features": list(feature_names[:if_col_idx]),  # IF 입력 순서 (43개)
    "base_smart_cols": list(smart_cols),
    "base_medians": dict(base_medians),  # 기본 SMART 결측 대체값 (2025 Q2 ~ 2026 Q1 중앙값)
    "delta_cols": list(delta_cols),
    "sector_cols": list(sector_cols),
    "thresholds": {
        "high_risk": q2_thresholds[0.70],   # 고위험: Q2 목표 Drive Recall 70%
        "caution": q2_thresholds[0.80],     # 주의: Q2 목표 Drive Recall 80%
    },
    "q2_thresholds_all": {f"{int(k*100)}%": v for k, v in q2_thresholds.items()},
}
joblib.dump(bundle, MODEL_PATH, compress=3)

def pick(rows, stage, target):
    return next(r for r in rows if r["단계"] == stage and r["목표_Recall"] == target)

code_sha = git_head()
meta = {
    "model_name": "HistGB(A:IF피처) — HGST 최종 모델 (IsolationForest 이상 점수를 입력 피처로 사용)",
    "maker": "HGST",
    "model_file": MODEL_PATH.name,
    "model_sha256": sha256_of(MODEL_PATH),
    "model_bytes": MODEL_PATH.stat().st_size,
    "code_commit": code_sha,
    "original_code_commit": "a782230",
    "original_result_commit": "9cc8174",
    "source_notebook": "experiments/hyohyun_full_data/HGST_Ensemble_IsolationForest_FullData.ipynb",
    "periods": {
        "stage1_train": "2025 Q2 ~ 2026 Q1 (date < 2026-04-01)",
        "stage1_validation_threshold": "2026 Q2 (2026-04-01 <= date < 2026-07-01)",
        "stage2_train": "2025 Q2 ~ 2026 Q2 (date < 2026-07-01)",
        "test": "2026 Q3 (date >= 2026-07-01)",
    },
    "label": "30일 내 고장 (D-30 ~ D-1, 고장 당일 이후 행 제외)",
    "features": list(feature_names),
    "iforest_input_features": list(feature_names[:if_col_idx]),
    "base_smart_cols": list(smart_cols),
    "base_medians": dict(base_medians),
    "feature_build": {
        "base": "기본 SMART 17개 raw 값. 결측은 base_medians 로 대체 (float32)",
        "sort": "디스크(serial_number)별 날짜 오름차순 정렬 후 행 위치 기준으로 계산",
        "_d7": "{col}_d7 = 현재값 - 7행 전 값. 7행 전이 같은 디스크이고 (현재일 - 7행 전 날짜) <= 10일이면 유효, 아니면 0",
        "_d14": "{col}_d14 = 현재값 - 14행 전 값. 14행 전이 같은 디스크이고 (현재일 - 14행 전 날짜) <= 18일이면 유효, 아니면 0",
        "delta_cols": list(delta_cols),
        "_pos_d7": "{col}_pos_d7 = 1 if {col}_d7 > 0 else 0",
        "sector_cols": list(sector_cols),
        "any_sector_inc_7d": "sector_cols 의 _pos_d7 중 하나라도 1이면 1",
        "any_sector_inc_14d": "sector_cols 의 _d14 중 하나라도 > 0 이면 1",
        "iforest_anomaly_score": "-iforest.score_samples(iforest_input_features 순서의 43개) (높을수록 이상), float32",
        "history_missing": "기록 시작 직후처럼 7행/14행 전 기록이 없으면 변화량·플래그는 0",
        "quarter_boundary": "분기 경계의 lag 는 직전 분기 기록을 이어서 계산",
    },
    "thresholds": {
        "high_risk": {"value": q2_thresholds[0.70], "rule": "score >= 임계값", "source": "1단계 2026 Q2 검증 목표 Drive Recall 70%", "tier": "고위험"},
        "caution": {"value": q2_thresholds[0.80], "rule": "score >= 임계값", "source": "1단계 2026 Q2 검증 목표 Drive Recall 80%", "tier": "주의 이상"},
        "all_q2_targets": {f"{int(k*100)}%": v for k, v in q2_thresholds.items()},
    },
    "metrics": {
        "q2_validation": {"pr_auc": q2_pr, "roc_auc": q2_roc,
                          "high_risk": pick(q2_rows, "Q2검증", "70%"), "caution": pick(q2_rows, "Q2검증", "80%")},
        "q3_test_fixed_q2_threshold": {"pr_auc": q3_pr, "roc_auc": q3_roc,
                          "high_risk": pick(q3_rows, "Q3_Q2고정", "70%"), "caution": pick(q3_rows, "Q3_Q2고정", "80%")},
        "q3_test_all": q3_rows,
        "drive_counts": {"q2_drives": int(val_eval.n_drives), "q2_fail_drives": int(val_eval.n_fail),
                         "q3_drives": int(test_eval.n_drives), "q3_fail_drives": int(test_eval.n_fail),
                         "q3_normal_drives": int(test_eval.n_normal)},
        "rows": {"stage1_train": int(n_b0), "q2_val": int(n_b1), "stage2_train": int(n_tr_full), "q3_test": int(n_b2)},
    },
    "libs": {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "joblib": joblib.__version__,
    },
    "run": {
        "machine": platform.node(),
        "start_kst": RUN_START.isoformat(timespec="seconds"),
        "end_kst": datetime.now(KST).isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - RUN_T0, 1),
    },
    "bundle_keys": list(bundle.keys()),
}
try:
    import scipy
    meta["libs"]["scipy"] = scipy.__version__
except Exception:
    pass
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2, default=float)
metrics_df.to_csv(RUN_METRICS_PATH, index=False, encoding="utf-8-sig")

print(f"\n모델 저장: {MODEL_PATH} ({MODEL_PATH.stat().st_size/1e6:.2f} MB) sha256={meta['model_sha256']}")
print(f"메타 저장: {META_PATH}")
print(f"지표 저장: {RUN_METRICS_PATH}")
print(f"코드 커밋: {code_sha}")
print(f"고위험 임계값 {q2_thresholds[0.70]!r} | 주의 임계값 {q2_thresholds[0.80]!r}")
print(f"전체 소요 {time.time()-RUN_T0:.1f}s", flush=True)
