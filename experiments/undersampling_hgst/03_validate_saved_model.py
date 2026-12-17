"""
03단계: 저장된 모델을 불러와 원하는 분기 데이터로 따로 검증하기

라운드 1·2에서 저장한 모델(models/*.joblib)과 메타데이터(models/*.json)를 불러와,
00_prepare_hgst.py로 만든 HGST 분기 파일 하나(또는 여러 개)에 대해
학습 때와 똑같은 라벨·특성(common.py)을 만들고, 저장된 임계값으로 지표를 계산한다.

지표 (실제 고장 비율 그대로, 정확도는 쓰지 않음)
  - 재현율(recall), 정밀도(precision), F1, PR-AUC
  - 1,000대·일당 오탐 수
  - 디스크 기준: 고장 전 7일 안에 잡은 비율, 고장 전 30일 안 선행 시간(일), 정상 디스크 경보 비율

사용 예 (experiments/undersampling_hgst 폴더에서):
  python 03_validate_saved_model.py --model models/round1_lgbm_h7.joblib --data ../../data/hgst/2025_Q4_HGST.csv.gz
  python 03_validate_saved_model.py --model models/round2_ensemble_h7.joblib --data ../../data/hgst/2025_Q4_HGST.csv.gz --threshold fa1
  python 03_validate_saved_model.py --model models/best_model.joblib --data ../../data/hgst/2025_Q4_HGST.csv.gz --history ../../data/hgst/2025_Q3_HGST.csv.gz --threshold fa1_smoothed
  python 03_validate_saved_model.py --model models/round1_lgbm_h30.joblib --data ../../data/hgst/2026_Q1_HGST.csv.gz --no-exclude

옵션
  --threshold  best_f1(기본) | fa1 | 숫자   (메타데이터에 저장된 임계값 중 선택, 또는 직접 지정)
  --no-exclude 학습에 쓴 디스크를 빼지 않고 전부 평가 (기본은 학습 짝 목록의 디스크를 제외)
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import common as C


def main():
    pd.options.display.float_format = "{:.4f}".format
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="models/ 안의 .joblib 파일")
    ap.add_argument("--data", required=True, nargs="+", help="전처리된 HGST csv.gz (여러 개면 이어 붙여 평가)")
    ap.add_argument("--threshold", default="best_f1")
    ap.add_argument("--no-exclude", action="store_true")
    ap.add_argument("--history", nargs="*", default=None,
                    help="확장 특성 모델용: 30일 창 계산을 위해 앞에 붙일 직전 분기 파일 (평가에서는 빠짐)")
    a = ap.parse_args()

    # 1) 모델 + 메타데이터 불러오기
    mpath = Path(a.model)
    meta = json.loads(mpath.with_suffix(".json").read_text(encoding="utf-8"))
    model = joblib.load(mpath)
    thr = float(a.threshold) if a.threshold.replace(".", "", 1).isdigit() else float(meta["thresholds"][a.threshold])
    print(f"[model] {meta['name']} ({meta['model']}), trained on {meta['train_quarters']}, "
          f"commit {meta['commit']}, threshold={thr:.4f} ({a.threshold})")

    # 2) 학습 때와 같은 라벨 기간(H)·특성으로 다시 만들기 (H는 메타데이터에서 읽음)
    C.set_horizon(meta.get("horizon_days", 7))
    #    (특성 목록은 메타데이터의 base_features를 그대로 사용)
    if meta.get("feature_list_name") == "teammate_raw":   # 팀원 raw 열 집합으로 학습한 모델
        df, _, feats, _ = C.prepare_teammate_raw(a.data, meta["base_features"], history=a.history)
    elif meta.get("feature_set") == "extended":      # 06 모델 선정의 확장 특성 모델
        df, _, feats = C.prepare_ext(a.data, meta["base_features"], history=a.history)
    else:                                           # 라운드 1·2 모델
        df, _, feats = C.prepare(a.data, meta["base_features"])
    if feats != meta["features"] and set(meta["features"]) <= set(df.columns):
        feats = list(meta["features"])   # 학습 때 버린 열이 있으면 메타데이터 목록을 따른다
    assert feats == meta["features"], "특성 목록이 학습 때와 다릅니다"

    # 3) 학습에 쓴 디스크 제외 (같은 디스크가 다음 분기에도 계속 찍히므로 정보 누출 방지)
    excluded = 0
    pairs_file = C.HERE / meta.get("train_pairs_file", "")
    if not a.no_exclude and pairs_file.is_file():
        p = pd.read_csv(pairs_file, dtype=str)
        used = set(p["failed_serial"]) | set(p["control_serial"])
        before = df["serial_number"].nunique()
        df = df[~df["serial_number"].astype(str).isin(used)].reset_index(drop=True)
        excluded = before - df["serial_number"].nunique()

    # 4) 점수 → 지표
    score = C.predict_scores(model, df, feats)
    sm = meta.get("smoothing")
    if sm:   # 최근 n일 중 k일 이상 점수>=thr 일 때만 경보 (06에서 고른 규칙)
        s_kn = C.smooth_scores(df, score, sm["k"], sm["n"])
        m = C.evaluate(df, score, thr, pred=s_kn >= thr)
    else:
        m = C.evaluate(df, score, thr)
    m.update({"model_file": mpath.name, "data": [Path(d).name for d in a.data],
              "threshold_name": a.threshold, "excluded_train_drives": excluded, "model_commit": meta["commit"],
              "validated_with_commit": C.git_sha()})
    rule = C.evaluate(df, C.rule_score(df), 0.5)
    keys = ["drives", "failed_drives", "rows", "recall", "precision", "f1", "pr_auc",
            "false_alarms_per_1000_drive_days", "fa_healthy_per_1000_drive_days", "drive_recall_H", "drive_recall_7d", "drive_recall_30d", "lead_time_days_median",
            "healthy_drive_alarm_rate"]
    print(pd.DataFrame({"model": {k: m[k] for k in keys}, "rule(5/187/197/198>0)": {k: rule[k] for k in keys}}).round(4).to_string())
    print(C.format_confusion(f"{meta['name']} @ {a.threshold}", m))
    print(C.format_confusion("rule(5/187/197/198>0)", rule))
    tag = "_".join(Path(d).name.replace(".csv.gz", "") for d in a.data)
    C.save_json({"model": m, "rule_baseline": rule}, f"validate_{meta['name']}_{tag}_{a.threshold}.json")


if __name__ == "__main__":
    main()
