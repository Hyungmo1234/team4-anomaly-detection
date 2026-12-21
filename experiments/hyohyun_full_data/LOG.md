# 백효현 모델(RandomForest 30d) 6개 분기 전 데이터 실험 기록 (LOG)

작성: 2026-12-21 (KST). 브랜치 `dev/Hyungmo1234`.
참고 원본: `origin/dev/BaekBiBim` (commit `621e560`) `HGST_RandomForest_30d_예측및관제.ipynb`.

## 1. 커밋 SHA
| 커밋 | 내용 | 비고 |
|---|---|---|
| `a355383` | `Hyohyun_HGST_FullData.ipynb`, `Hyohyun_WD_FullData.ipynb` 작성 (샘플링 제거, 6개 분기 전체 자연비율, `float32` 2-pass 스트리밍, 행·드라이브 단위 지표 및 혼동행렬) | PC 실행에 사용한 코드 커밋 |
| (이번 커밋) | HGST 전 데이터 PC 실행 결과(`Hyohyun_HGST_FullData_executed.ipynb`, `results/hgst/*`) 및 `LOG.md` 기록 | 실행 커밋 `a355383` |

## 2. 효현 씨 원본 대비 유지된 점 vs 변경된 점
- **유지된 점**:
  - 팀 공통 제외 SMART ID 59개(`drop_ids` 57개 + 22, 90) 제거 후 유효율 90% 이상 `smart_*_raw` 자동 선별 (17개)
  - 30일 고장 위험 라벨(`D-30 ~ D-1`, 고장 당일 `D-0` 및 이후 제외)
  - 시간 기준 분할 (`<= 2026-06-30` 학습 / `>= 2026-07-01` 2026 Q3 테스트)
  - 학습 데이터 중앙값으로 결측치 대체 (테스트 누수 방지)
  - 모델 하이퍼파라미터: `RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42)`
  - 30일 집중 관제 상태 머신 시뮬레이션(`simulate_30d_watchlist`)
- **변경된 점 (전 데이터 자연비율 적용)**:
  - 정상 장비 1,000대 샘플링 제거 → 6개 분기 100% 전체 자연비율 데이터 사용
  - 중첩 분기 폴더 재귀 탐색(`rglob`), `usecols` + 2-pass 스트리밍 + `float32` 사전 할당 + in-place 중앙값 대체 + 배치 예측으로 15.3 GB RAM PC에서 안전하게 실행
  - 정확도(Accuracy)를 앞세우지 않고 행 단위(Recall, Precision, F1, PR-AUC, ROC-AUC, FA/1,000 drive-days, 혼동행렬)와 드라이브 단위(Recall, Precision, 정상 오탐 수, FA, 리드타임, 혼동행렬) 및 임계값 비교(`0.50`, `0.30`, Q3-oracle Recall 70%·80%)를 함께 출력

## 3. HGST 6개 분기 전 데이터 PC 실행 결과 (실행 커밋 `a355383`)
- **실행 환경**: 형모 님 PC (Windows, RAM 15.29 GB, 8스레드, Python 3.11)
- **실행 시각**: 2026-12-21 09:41:41 ~ 09:55:10 KST (총 808.6초 ≈ 13분 29초, 오류 없음)
- **데이터 규모**:
  - 학습 (`2025 Q2 ~ 2026 Q2`): **12,104,514행** | 장비 **27,443대** (30일 내 고장 1,130대) | `target_30d=1`: **25,869행 (0.2137%)**
  - 테스트 (`2026 Q3`): **2,311,858행** | 장비 **25,387대** (고장 **159대** / 정상 **25,228대**) | `target_30d=1`: **2,579행 (0.1116%)**
  - 자동 선별 SMART 피처 (17개): `smart_1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 192, 193, 194, 196, 197, 198, 199_raw`
  - 상위 피처 중요도: `smart_197_raw` (33.5%), `smart_198_raw` (21.8%), `smart_196_raw` (14.0%), `smart_5_raw` (11.0%)

### 3-1. 행 단위 지표 (2026 Q3 전체 자연비율)
| 모델 | 임계값 | Recall | Precision | F1 | PR-AUC | ROC-AUC | FA/1,000 drive-days | TP | FN | FP | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy (무경보 기준선) | 0.50 | 0.00% | 0.00% | 0.0000 | 0.0011 | 0.5000 | 0.00 | 0 | 2,579 | 0 | 2,309,279 |
| **RandomForestClassifier** | **0.50** | **84.14%** | **1.77%** | **0.0346** | **0.0471** | **0.9384** | **52.21** | **2,170** | **409** | **120,701** | **2,188,578** |
| RandomForestClassifier | 0.30 | 90.11% | 1.40% | 0.0275 | 0.0471 | 0.9384 | 70.86 | 2,324 | 255 | 163,815 | 2,145,464 |

- **효현 씨 기존 샘플링 결과(정상 1,000대)와 비교**:
  - 기존 행 단위(`thr=0.50`): Recall **81.81%**, Precision **27.04%**, F1 **0.4065**, ROC-AUC **0.9345** (테스트 양성 비율 약 2.7%)
  - 전 데이터 자연비율(`thr=0.50`): Recall **84.14%**·ROC-AUC **0.9384**로 분리력은 유지·소폭 상승했으나, 정상 장비가 1,000대 → **25,228대**로 늘어나며 자연 양성 비율이 **0.1116%**로 희소해져 행 단위 Precision이 **27.04% → 1.77%**로 크게 하락함.

### 3-2. 드라이브 단위 지표 (2026 Q3 전체 25,387대 = 고장 159대 + 정상 25,228대)
| 기준 | 임계값 | Drive Recall | Drive Precision | 고장 포착(TP) | 고장 미포착(FN) | 정상 오탐(FP) | 정상 무경보(TN) | FA/1,000 drive-days | 평균/중앙 리드타임(일) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **운영 기본 (`thr=0.50`)** | **0.5000** | **91.19%** | **8.11%** | **145** | **14** | **1,643** | **23,585** | **52.21** | **22.4 / 27.0** |
| 임계값 완화 (`thr=0.30`) | 0.3000 | 93.71% | 6.04% | 149 | 10 | 2,319 | 22,909 | 70.86 | 22.9 / 28.0 |
| 참고(Q3-oracle) Recall 70% | 0.8605 | 70.44% | 14.72% | 112 | 47 | 649 | 24,579 | 17.14 | 21.5 / 24.0 |
| 참고(Q3-oracle) Recall 80% | 0.7438 | 80.50% | 11.65% | 128 | 31 | 971 | 24,257 | 29.09 | 21.8 / 25.5 |

- **효현 씨 30일 집중 관제 상태 머신 시뮬레이션 (`thr=0.50`)**: 관제 지정 1,790대, 사전 백업 성공 **128대 (80.50%)**, 미포착 31대, 정상 백업 후 해제 1,643대, 30일 경과 해제 3,043회, 평균 사전 확보일 14.9일.

### 3-3. 저장된 결과 파일
- 실행 노트북: `experiments/hyohyun_full_data/Hyohyun_HGST_FullData_executed.ipynb`
- 혼동행렬 이미지: `experiments/hyohyun_full_data/results/hgst/confusion_matrix_hgst_thr050.png`
- 사전 감지·피처 중요도 이미지: `experiments/hyohyun_full_data/results/hgst/lead_time_and_importance_hgst.png`
- 요약 CSV/JSON: `results/hgst/summary_row_metrics_hgst.csv`, `summary_drive_thresholds_hgst.csv`, `summary_watchlist_sim_hgst.csv`, `feature_importance_hgst.csv`, `dataset_stats_hgst.json`


---

## 4. 후속 실험: 7일·14일 Delta 피처 + IsolationForest(방식 A/B) + 앙상블(XGBoost·HistGB·LR) (실행 커밋 `a782230`)
- **코드 커밋**: `a782230` (`experiments/hyohyun_full_data/HGST_Ensemble_IsolationForest_FullData.ipynb`)
- **실행 환경·시각**: 형모 님 PC (Windows, RAM 15.29 GB, 8스레드, Python 3.11, XGBoost 3.2.0) / 2026-12-21 11:47:47 ~ 12:08:00 KST (총 1,213초 ≈ 20분 13초, 오류 없음)
- **설계**:
  - **1단계 (누수 없는 임계값 선정)**: `2025 Q2 ~ 2026 Q1` 학습 → `2026 Q2` 검증에서 목표 Drive Recall(70/75/80/85/88/90%) 임계값 고정
  - **2단계 (최종 모델)**: `2025 Q2 ~ 2026 Q2` **5개 분기 100% 전체(12,104,514행)** 학습 → `2026 Q3` **100% 전체(2,311,858행, 고장 159대 + 정상 25,228대)** 평가
  - **피처 (총 44개)**: 기본 SMART 17개 + 핵심 전조 10개의 7일/14일 변화량(20개) + 섹터 4개 7일 증가 여부 및 7d/14d 통합 증가 플래그(6개) + `IsolationForest` 이상 점수(1개, 정상 50만 행 학습)
  - **상위 XGBoost 피처 중요도**: `smart_197_raw` (39.3%) > **`iforest_anomaly_score` (10.5%, 2위)** > `smart_193_raw_d14` (3.5%) > `smart_5_raw` (3.0%) > `smart_192_raw_d14` (2.6%)

### 4-1. 2026 Q3 전체 자연비율 모델 비교 (기준선 효현 단일 RF 대비)
| 모델 | Q3 PR-AUC | Q3 ROC-AUC | Oracle FA@70 (FP_d) | Oracle FA@80 (FP_d) | Oracle FA@85 (FP_d) | Oracle FA@90 (FP_d) |
|---|---:|---:|---:|---:|---:|---:|
| *(기준선)* 효현 단일 RF (`e2831bc`) | 0.0471 | 0.9384 | 17.14 (649) | 29.09 (971) | — | 52.21 (1,643, R=91.2%) |
| **HistGB (방식 A: IF 피처)** | **0.0934** | 0.9445 | **3.15 (445)** | **5.99 (675)** | **8.25 (825)** | **13.39 (1,072)** |
| **Ens_A3_Prob2 (XGB+HGB 확률평균)** | 0.0925 | 0.9443 | 3.78 (492) | 6.82 (701) | 9.81 (862) | 17.04 (1,182) |
| **Ens_A2_Rank2 (XGB+HGB 순위평균)** | 0.0923 | 0.9423 | 3.80 (496) | 6.74 (702) | 9.55 (845) | 14.91 (1,109) |
| XGBoost (방식 A: IF 피처) | 0.0888 | 0.9383 | 3.37 (448) | 6.46 (676) | 13.78 (1,076) | 20.86 (1,420) |
| Ens_A1_Rank3 (XGB+HGB+LR) | 0.0882 | **0.9458** | 4.93 (552) | 7.47 (724) | 10.54 (905) | 14.34 (1,115) |
| Ens_B1_Blend95_5 (Rank2+IF) | 0.0860 | 0.9429 | 3.79 (487) | 6.57 (685) | 9.32 (843) | 14.60 (1,092) |
| **Ens_B2_Blend90_10 (Rank2+IF)** | 0.0810 | 0.9429 | 4.22 (517) | 6.43 (670) | 9.12 (832) | 14.53 (1,099) |
| LR (SGD, 방식 A: IF 피처) | 0.0562 | 0.9314 | 8.58 (852) | 13.87 (1,155) | 20.50 (1,621) | 25.90 (2,440) |
| IsolationForest 단독 | 0.0423 | 0.9184 | 13.74 (1,111) | 20.69 (1,421) | 22.41 (1,500) | 30.11 (1,833) |

- **방식 A vs 방식 B 결론**:
  - `iforest_anomaly_score`를 **피처로 결합(방식 A)**한 것 자체가 XGBoost 2위 중요도(10.5%)로 기여하며 PR-AUC를 **0.0471 → 0.0934(약 2배)**, FA를 **60~80% 감소**시킴.
  - **스코어 블렌딩(방식 B, 90:10)**은 PR-AUC는 소폭 낮아지나(0.0923 → 0.0810), **Recall 80~90% 고재현율 구간**에서는 Rank2 단독 대비 FA/정상 오탐을 추가로 소폭 개선(FA@85: 9.55 → 9.12, 정상 오탐 845 → 832대).

### 4-2. Q2 고정 임계값 → Q3 실제 운영 성능 (최고 앙상블 `Ens_B2_Blend90_10` & 최고 단일 `HistGB`)
- **`Ens_B2_Blend90_10(Rank2+IF)`** (앙상블 중 FA@85 최저):
  - Q2 목표 75% 고정(`thr=0.98829`, 2티어 고위험): Q3 Drive Recall **86.16%** (137/159), Drive Prec **13.99%**, Row Prec **5.96%**, 정상 오탐 **842대**, FA **9.29/1k**, 리드타임 19.8/21.0일
  - Q2 목표 80% 고정(`thr=0.98449`, 1티어 주의): Q3 Drive Recall **89.94%** (143/159), Drive Prec **12.19%**, Row Prec **4.93%**, 정상 오탐 **1,030대**, FA **12.95/1k**, 리드타임 20.5/22.0일
  - Q2 목표 85% 고정(`thr=0.98025`): Q3 Drive Recall **90.57%** (144/159), Drive Prec **10.72%**, Row Prec **4.16%**, 정상 오탐 **1,199대**, FA **17.25/1k**, 리드타임 21.1/24.0일
- **`HistGB(A:IF피처)`** (전체 PR-AUC·FA 1위):
  - Q2 목표 70% 고정(`thr=0.94030`, 2티어 고위험): Q3 Drive Recall **82.39%** (131/159), Drive Prec **15.65%**, Row Prec **7.39%**, 정상 오탐 **706대**, FA **6.36/1k**, 리드타임 19.0/21.0일
  - Q2 목표 80% 고정(`thr=0.89741`, 1티어 주의): Q3 Drive Recall **89.94%** (143/159), Drive Prec **12.43%**, Row Prec **5.18%**, 정상 오탐 **1,007대**, FA **11.99/1k**, 리드타임 20.6/22.0일

### 4-3. 저장된 결과 파일
- 실행 노트북: `experiments/hyohyun_full_data/HGST_Ensemble_IsolationForest_FullData_executed.ipynb`
- 2티어 혼동행렬: `experiments/hyohyun_full_data/results/hgst_ensemble/confusion_matrix_2tier_hgst_ensemble.png`
- 기준선 대비 개선 비교 차트: `experiments/hyohyun_full_data/results/hgst_ensemble/baseline_vs_ensemble_hgst.png`
- 요약 CSV: `results/hgst_ensemble/q2_val_summary.csv`, `q3_model_comparison.csv`, `q3_fixed_threshold_metrics.csv`, `q3_oracle_metrics.csv`, `feature_importance_xgb.csv`
