"""저장된 HGST HistGB(A:IF피처) 모델을 새 프로세스에서 다시 불러와 2026 Q3 를 채점하고 원본 결과와 비교한다.

- 데이터 적재·7일/14일 변화량 피처 생성은 save_hgst_histgb_if.py 와 같은 코드다.
- 기본 SMART 결측은 저장된 번들의 base_medians 로 대체하고, 데이터에서 다시 계산한 중앙값과 같은지 확인한다.
- IsolationForest 이상 점수는 저장된 2단계 IF 로 계산하고, HistGB 확률을 저장된 2단계 HistGB 로 낸다.
- 임계값은 저장된 Q2 고정값(고위험·주의)을 그대로 쓴다. Q3 로 임계값을 고르지 않는다.
- 결과는 models/hgst_histgb_if_verify.json 과 models/hgst_histgb_if_q3_scores.npz 에 새로 저장한다(기존 파일은 덮어쓰지 않음).

사용법: python experiments/hyohyun_full_data/verify_hgst_histgb_if.py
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
VERIFY_PATH = MODEL_DIR / "hgst_histgb_if_verify.json"
SCORES_PATH = MODEL_DIR / "hgst_histgb_if_q3_scores.npz"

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


from sklearn.metrics import average_precision_score, roc_auc_score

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
# 저장된 모델 불러오기 (새 프로세스)
# ============================================================
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

if VERIFY_PATH.exists() or SCORES_PATH.exists():
    raise FileExistsError(f"검증 결과 파일이 이미 있습니다(덮어쓰지 않음): {VERIFY_PATH}")

bundle = joblib.load(MODEL_PATH)
model_sha = sha256_of(MODEL_PATH)
meta = json.loads(META_PATH.read_text(encoding="utf-8"))
print(f"모델 불러옴: {MODEL_PATH} sha256={model_sha}", flush=True)
assert model_sha == meta["model_sha256"], "joblib SHA-256 이 json 기록과 다릅니다"
assert list(bundle["feature_names"]) == list(feature_names), "피처 이름·순서가 다릅니다"
assert list(bundle["base_smart_cols"]) == list(smart_cols), "기본 SMART 열이 다릅니다"

# 1) 기본 SMART 결측: 저장된 중앙값으로 대체 (다시 계산한 2025 Q2~2026 Q1 중앙값과 비교)
median_check = {}
for j, c in enumerate(smart_cols):
    saved = float(bundle["base_medians"][c])
    recomputed = float(np.nanmedian(X_all[:n_tr_val, j]))
    if np.isnan(recomputed):
        recomputed = 0.0
    median_check[c] = {"saved": saved, "recomputed": recomputed, "same": saved == recomputed}
    m_na = np.isnan(X_all[:, j])
    if m_na.any():
        X_all[m_na, j] = saved
print(f"중앙값 일치: {sum(v['same'] for v in median_check.values())}/{len(median_check)}", flush=True)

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




# ============================================================
# 저장된 IF 로 이상 점수 → 저장된 HistGB 로 Q3 확률
# ============================================================
X_test = X_all[n_tr_full:]
y_test = y_all[n_tr_full:]
iforest = bundle["iforest"]
histgb = bundle["histgb"]
t = time.time()
for s in range(0, len(X_test), BATCH_SIZE):
    e = min(s + BATCH_SIZE, len(X_test))
    X_test[s:e, if_col_idx] = (-iforest.score_samples(X_test[s:e, :if_col_idx])).astype(np.float32)
score = np.empty(len(X_test), dtype=np.float32)
for s in range(0, len(X_test), BATCH_SIZE):
    e = min(s + BATCH_SIZE, len(X_test))
    score[s:e] = histgb.predict_proba(X_test[s:e])[:, 1].astype(np.float32)
print(f"Q3 채점 완료 ({time.time()-t:.1f}s)", flush=True)

thr_high = float(bundle["thresholds"]["high_risk"])
thr_caution = float(bundle["thresholds"]["caution"])
q3_pr = float(average_precision_score(y_test, score))
q3_roc = float(roc_auc_score(y_test, score))
m_high = test_eval.eval_at(score, thr_high)
m_caution = test_eval.eval_at(score, thr_caution)

# 원본 결과 (results/hgst_ensemble/q3_fixed_threshold_metrics.csv, 커밋 9cc8174)
ORIGINAL = {
    "high_risk": {"thr": 0.94030, "TP_d": 131, "FN_d": 28, "FP_d": 706, "TN_d": 24522,
                  "Drive_Recall": 0.8239, "Drive_Precision": 0.1565, "FA_1k": 6.36, "Lead_Mean": 19.0, "Lead_Med": 21.0},
    "caution": {"thr": 0.89741, "TP_d": 143, "FN_d": 16, "FP_d": 1007, "TN_d": 24221,
                "Drive_Recall": 0.8994, "Drive_Precision": 0.1243, "FA_1k": 11.99, "Lead_Mean": 20.6, "Lead_Med": 22.0},
    "pr_auc": 0.0934, "roc_auc": 0.9445,
}

def compare(m, orig):
    keys = ["TP_d", "FN_d", "FP_d", "TN_d", "Drive_Recall", "Drive_Precision", "FA_1k", "Lead_Mean", "Lead_Med"]
    return {k: {"verify": m[k], "original": orig[k], "same": m[k] == orig[k]} for k in keys}

cmp_high = compare(m_high, ORIGINAL["high_risk"])
cmp_caution = compare(m_caution, ORIGINAL["caution"])

# 참고: 저장된 학습 실행 당시 Q3 점수와 비교할 수 있도록 점수 저장
np.savez_compressed(SCORES_PATH, score=score, y=y_test, sn_id=sn_id_all[n_tr_full:],
                    date_ord=date_ord_all[n_tr_full:], dtf=dtf_all[n_tr_full:])

try:
    code_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
except Exception as e:
    code_sha = f"unknown ({e})"

out = {
    "model_file": MODEL_PATH.name,
    "model_sha256": model_sha,
    "code_commit": code_sha,
    "trained_code_commit": meta.get("code_commit"),
    "thresholds": {"high_risk": thr_high, "caution": thr_caution},
    "q3": {"pr_auc": q3_pr, "roc_auc": q3_roc, "high_risk": m_high, "caution": m_caution,
           "drives": int(test_eval.n_drives), "fail_drives": int(test_eval.n_fail), "normal_drives": int(test_eval.n_normal)},
    "original": ORIGINAL,
    "compare_high_risk": cmp_high,
    "compare_caution": cmp_caution,
    "compare_pr_auc": {"verify": round(q3_pr, 4), "original": ORIGINAL["pr_auc"], "same": round(q3_pr, 4) == ORIGINAL["pr_auc"]},
    "median_check": median_check,
    "libs": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "numpy": np.__version__,
             "pandas": pd.__version__, "joblib": joblib.__version__, "platform": platform.platform()},
    "run": {"machine": platform.node(), "start_kst": RUN_START.isoformat(timespec="seconds"),
            "end_kst": datetime.now(KST).isoformat(timespec="seconds"), "elapsed_sec": round(time.time() - RUN_T0, 1)},
}
with open(VERIFY_PATH, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2, default=float)

print("\n=== 저장 모델 재로드 → 2026 Q3 채점 결과 vs 원본 ===")
print(f"Q3 PR-AUC {q3_pr:.4f} (원본 {ORIGINAL['pr_auc']}) | ROC-AUC {q3_roc:.4f} (원본 {ORIGINAL['roc_auc']})")
for name, thr, m, cmp_ in (("고위험", thr_high, m_high, cmp_high), ("주의 이상", thr_caution, m_caution, cmp_caution)):
    print(f"[{name}] thr={thr!r}")
    for k, v in cmp_.items():
        print(f"   {k}: 검증 {v['verify']} | 원본 {v['original']} | {'일치' if v['same'] else '다름'}")
print(f"검증 결과 저장: {VERIFY_PATH}")
print(f"전체 소요 {time.time()-RUN_T0:.1f}s", flush=True)
