# HGST 고장 예측 — 매칭 언더샘플링 · 전조 분석 · 모델 선정 실험

4조 「SMART 데이터 기반 HDD 이상 탐지 및 고장 예측」 중 형모 담당 실험(브랜치 `dev/Hyungmo1234`).
Backblaze Drive Stats HGST 디스크로, 고장 디스크와 같은 모델·비슷한 수명의 정상 디스크를 짝지어 학습하는
언더샘플링 방식을 시험하고, 고장 전조 신호를 찾고, 여러 샘플링·모델 조합 중 실제 운영 비율에서 가장 쓸 만한 것을 고른다.

결과 요약과 회차별 기록은 [LOG.md](LOG.md)에 있다.

## 데이터

| 용도 | 분기 | HGST 행 | 디스크 | 고장 |
|---|---|---|---|---|
| 학습 | 2025 Q2 (형모 담당) | 2,473,872 | 27,544 | 204 |
| 학습 | 2025 Q3 | 2,507,071 | 27,412 | 189 |
| 검증 | 2025 Q4 | 2,486,929 | 27,247 | 194 |

- **왜 이렇게 골랐나:** Q2 하나로는 HGST 고장이 204건뿐이라 학습이 빈약해서 바로 다음 분기 Q3를 붙여 약 400건을 확보했다.
  검증은 학습과 기간이 겹치지 않는 그다음 분기 Q4로, 실제 고장 비율(디스크·일 기준 약 0.04%) 그대로 쓴다. "다음 분기에도 통하나"를 보는 셈이다.
- 같은 디스크가 여러 분기에 걸쳐 찍히므로 Q2+Q3는 디스크별로 이어 붙여 6개월 경과로 본다(`common.load_quarters`).
- 데이터 파일(`data/hgst/`, `data/raw/`)은 커서 git에 올리지 않는다. 아래 00단계가 만든다.

## 전처리 — `00_prepare_hgst.py` (실험 데이터를 만드는 유일한 경로)

1. Backblaze 공식 주소에서 분기 zip 다운로드 → `data/raw/` (팀 드라이브 분기 파일은 1GB가 넘어 커넥터로 못 받음)
2. SSD 모델 행 제거 (`SSD_models.csv`)
3. SMART 57개 ID 열 삭제 → `keep_columns.json`의 83개 열(기본 11 + 36개 ID의 normalized/raw)
4. 제조사 분류 (`model_manufacturer.csv`), 목록 밖은 Other
5. Other로 빠지던 **HGST HMS5C4040ALE640/BLE640을 HGST로 합침** (모델명이 `HGST`로 시작)
6. HGST만 분기별 `data/hgst/{분기}_HGST.csv.gz`로 저장, 분기별 통계는 `results/prep_stats.json`

팀 공통 전처리(`bb_q2_2025/process.py`)와 같은 규칙이다.

## 실험 단계

| 스크립트 | 내용 |
|---|---|
| `common.py` | 로딩, 라벨(fail_within_{H}d), 특성, 디스크 단위 매칭, 평가 지표, 혼동행렬, 모델 저장 |
| `01_round1_matched_1to1.py` | 라운드 1: 같은 모델·고장 시점 나이가 가장 가까운 정상 디스크 1:1 매칭 → LightGBM + 로지스틱 회귀 + 규칙 비교선 |
| `02_round2_easyensemble.py` | 라운드 2: k번째로 가까운 짝으로 1:1 세트 10개 → 모델 10개 확률 평균 (EasyEnsemble) |
| `03_validate_saved_model.py` | 저장된 모델 + 메타데이터로 아무 분기 파일이나 다시 검증 |
| `04_precursor_analysis.py` | 전조 신호 분석: 학습 분기에서 전조 찾기(고장 직전 7일 제외), 확률은 Q4에서만 계산 |
| `05_compare_horizons.py` | 라벨 기간 H = 7/14/30일 결과를 공통 잣대로 한 표에 |
| `06_model_selection.py` | 모델 선정: 샘플링(1:1, 1:10, 1:20, 전체+가중치) × 모델(LightGBM, RandomForest, LR) × H × 경보 평활화 |
| `run_all.bat` | 형모 님 PC에서 00~06 전체 실행 (로그는 `logs/`, 커밋 SHA는 `logs/run_sha.txt`) |

### 공통 규칙
- **단위는 디스크.** 학습 행은 하루 단위지만 뽑고 나누는 단위는 디스크(serial_number). 고장 디스크는 관측 기간 전체를,
  짝지은 정상 디스크는 같은 달력 기간을 쓴다. 학습/검증 분리도 디스크 단위로 한다.
- **라벨:** `fail_within_{H}d` = 고장일(failure==1인 마지막 관측일) 당일 + 그 전 H-1일은 1, 나머지는 0. 기본 H=7, `--horizon`으로 바꾼다.
- **매칭:** 고장일 T에, 같은 모델 정상 디스크 중 T일의 나이(smart_9_raw)가 고장 디스크의 고장일 나이와 가장 가까운 것. 복원 없음.
  같은 날짜에서 비교하므로 계절·환경도 같이 맞춰진다. 1:1 매칭에서는 나이(smart_9)를 특성에서 뺀다(매칭 기준이라 정보가 없음).
- **임계값:** 학습 분기에서 디스크 20%를 떼어 둔 holdout(실제 비율)에서 정한다. `best_f1`(F1 최대)과 `fa1`(오탐 ≤ 1건/1,000대·일).
- **지표 (실제 비율, 정확도는 쓰지 않음):** 재현율·정밀도·PR-AUC(행 기준), 1,000대·일당 오탐, 디스크 재현율(고장 전 7일/30일/H일 안 경보),
  선행 시간(고장 전 30일 안에서 처음 경보한 날 ~ 고장일), 정상 디스크 경보 비율, 행 기준·디스크 기준 혼동행렬.

## 실행 방법

```bat
cd experiments\undersampling_hgst
run_all.bat
```
또는 단계별로:
```bat
python 00_prepare_hgst.py --quarters 2025_Q2 2025_Q3 2025_Q4
python 01_round1_matched_1to1.py --horizon 7
python 02_round2_easyensemble.py --horizon 7
python 04_precursor_analysis.py --horizon 7
python 05_compare_horizons.py
python 06_model_selection.py --horizons 7 14 30
```

## 저장된 모델을 따로 검증하기

`models/` 에 joblib 파일과 같은 이름의 메타데이터 JSON(특성 목록, 임계값, 라벨 정의, H, 학습 분기, 커밋 SHA)이 있다.

```bat
python 03_validate_saved_model.py --model models\round1_lgbm_h7.joblib --data ..\..\data\hgst\2025_Q4_HGST.csv.gz
python 03_validate_saved_model.py --model models\round2_ensemble_h7.joblib --data ..\..\data\hgst\2025_Q4_HGST.csv.gz --threshold fa1
python 03_validate_saved_model.py --model models\best_model.joblib --data ..\..\data\hgst\2025_Q4_HGST.csv.gz --history ..\..\data\hgst\2025_Q3_HGST.csv.gz --threshold fa1_smoothed
```
- 메타데이터의 H로 라벨을 다시 만들고, 같은 특성을 계산해서 저장된 임계값으로 지표와 혼동행렬을 출력하고 `results/validate_*.json`에 저장한다.
- 라운드 1·2 모델은 학습에 쓴 디스크(짝 목록)를 기본으로 빼고 평가한다(`--no-exclude`로 끔).
- `best_model`(06)은 확장 특성(30일 창)을 쓰므로 직전 분기를 `--history`로 붙여야 학습 때와 같은 특성이 된다. 경보 평활화(최근 n일 중 k일)도 메타데이터대로 적용한다.
- 다른 분기로 검증하려면 00으로 그 분기를 만든 뒤 `--data`에 넣으면 된다(예: `--quarters 2026_Q1`).

## 결과

결과 표와 해석은 [LOG.md](LOG.md), 원자료는 `results/`에 있다.
- `round1_metrics_h*.json/csv`, `round2_metrics_h*.json/csv` — 라운드별 지표·혼동행렬
- `horizon_comparison.csv/md` — H별 비교
- `precursor_*`, `shap_*` — 전조 분석 (그림 PNG 포함)
- `model_selection.csv/md/json` — 모델 선정 순위
