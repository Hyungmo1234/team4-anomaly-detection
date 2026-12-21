# Toshiba 6개 분기 전 데이터 | 7일·14일 Delta + IsolationForest(방식 A/B) + 앙상블(XGBoost·HistGB·LR) 실험 기록

작성: 2026-12-21 (KST). 브랜치 `dev/Hyungmo1234`. `LOG.md` 충돌을 피하기 위해 별도 파일로 기록.
설계 기준: `HGST_Ensemble_IsolationForest_FullData.ipynb` (a782230)와 동일.

## 1. 커밋
| 커밋 | 내용 |
|---|---|
| `26746e0` | `Toshiba_Ensemble_IsolationForest_FullData.ipynb` 코드 추가 |
| (이번 커밋) | 박스 실행 결과(`Toshiba_Ensemble_IsolationForest_FullData_executed.ipynb`, `results/toshiba_ensemble/*`)와 본 기록 |

- **실행 환경**: 박스(Linux, RAM 15 GiB, 8스레드). **박스에서 실행 완료. PC 재실행은 하지 않음(대기).**
- **실행 경과**: 12:00 KST 최초 nbconvert 실행은 12:34 KST 메모리 부족(OOM)으로 중단. sklearn `HistGradientBoostingClassifier`가 입력을 float64로 강제 변환(약 5,070만 행 × 46 ≈ 18.6 GB)해 15 GB RAM을 넘었음. 전처리 결과 memmap을 재사용(메타 배열은 `date, serial_number, failure`만 다시 읽어 재구성, `smart_9_raw` 기준 62,515,373행 전부 일치 확인)하고, HistGB 학습 입력만 디스크 float64 memmap으로 바꿔 동일 로직으로 재실행 → 13:49 KST 완료.
- **주의 (PC 재실행 시)**: 현재 노트북 코드는 HistGB에 float32 memmap을 그대로 넘기므로 15 GB RAM PC에서도 같은 OOM이 날 수 있음. PC에서 돌리려면 WD 노트북(`ffb14d8`)처럼 HistGB용 float64 memmap 처리가 필요함. 또한 박스의 2026 Q1은 드라이브 원본 `Toshiba.csv`(manifest ID `1lmBS6dqBjklLj6KnCyVDaGIv6TgGAL-Q`)가 404라서, 같은 폴더의 `workspace/Toshiba_labeled.parquet`에서 2026 Q1 구간(10,190,493행)을 추출하고 `failure_7d=1` 마지막 날 + 1일로 고장일 표식 280개를 복원해 사용함(2026 Q2 초 고장 장비 26대는 제외). PC에는 원본 2026 Q1 CSV가 있으면 그것을 쓰면 됨.

## 2. 데이터 규모 (전체 자연비율)
- 원본 행 62,518,220 / 유효 행(고장 당일 이후 제외) 62,515,387 / 전체 장비 138,809대
- 학습 (2025 Q2 ~ 2026 Q2, 5개 분기 100%): **50,663,581행**, 장비 126,811대(30일 내 고장 1,816대), `target_30d=1` 48,141행 (**0.0950%**)
- 임계값 검증 (2026 Q2): 11,117,911행, 125,370대 (고장 522 / 정상 124,848)
- 테스트 (2026 Q3): **11,851,806행**, 136,901대 (**고장 256대 / 정상 136,645대**, 드라이브 고장 비율 0.187%), `target_30d=1` 4,951행 (**0.0418%**)
- 피처 46개: 유효율 90% 이상 SMART raw 19개 + delta_7d 10 + delta_14d 10 + pos_delta_7d 4 + 섹터 통합 증가 2 + IF 이상점수 1 (ID 원-핫 없음)
- XGBoost gain 상위: `iforest_anomaly_score` 26.9%, `smart_197_raw` 10.8%, `smart_5_raw` 6.4%, `any_sector_inc_14d` 5.7%, `smart_9_raw` 4.3%, `smart_197_raw_d14` 3.9%

## 3. 2026 Q3 모델 비교 (PR-AUC 및 Q3-oracle FA)
| 모델 | Q3 PR-AUC | Q3 ROC-AUC | Oracle FA@70 | Oracle FA@85 | Oracle FA@90 | Q2고정 DRec@85 |
|---|---:|---:|---:|---:|---:|---:|
| Ens_B3_Blend95_5(Rank3+IF) | 0.0699 | 0.8521 | 17.73 | 108.73 | 188.32 | 83.59% |
| Ens_A1_Rank3(XGB+HGB+LR) | 0.0699 | 0.8505 | 18.22 | 110.43 | 199.72 | 83.20% |
| Ens_B2_Blend90_10(Rank2+IF) | 0.0665 | 0.8406 | 13.86 | 120.08 | 252.23 | 82.42% |
| Ens_B1_Blend95_5(Rank2+IF) | 0.0651 | 0.8374 | 13.78 | 119.81 | 232.12 | 83.20% |
| HistGB(A:IF피처) | 0.0615 | 0.8287 | 15.44 | 118.16 | 221.82 | 83.59% |
| Ens_A3_Prob2(XGB+HGB) | 0.0572 | 0.8486 | 23.04 | **100.04** | 190.52 | 84.77% |
| Ens_A2_Rank2(XGB+HGB) | 0.0569 | 0.8335 | 22.64 | 124.77 | 220.16 | 83.20% |
| LR(A:IF피처) | 0.0562 | 0.8347 | 12.87 | 106.52 | 220.84 | 76.95% |
| XGB(A:IF피처) | 0.0532 | 0.8355 | 16.20 | 126.58 | 229.23 | 83.20% |
| IF_단독 | 0.0437 | 0.8447 | 16.76 | 130.11 | 297.90 | 83.98% |

- 최고 앙상블 선정 규칙(앙상블 중 Q3-oracle FA@85 최저)에 따라 **`Ens_A3_Prob2(XGB+HGB)`** 선정. 단 이 선정은 Q3를 본 기준이므로, 운영 선택 기준으로는 Q2 검증 FA@85(HistGB 90.96, B2 81.27, A1 82.05)를 함께 봐야 함.

## 4. 최고 앙상블 Ens_A3_Prob2(XGB+HGB) — Q2 고정 임계값 → Q3 적용
| Q2 목표 | thr | Drive Recall | Drive Precision | Row Recall | Row Precision | 정상 오탐(대) | FA/1k | 리드타임 평균/중앙(일) | 드라이브 TP/FN/FP/TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 70% | 0.78790 | 67.19% | 3.34% | 49.28% | 1.40% | 4,983 | 14.55 | 18.4 / 20.0 | 172/84/4,983/131,662 |
| **75% (2단계 고위험)** | 0.69092 | **71.88%** | 2.21% | 53.50% | 0.85% | 8,134 | 26.05 | 18.3 / 19.5 | 184/72/8,134/128,511 |
| 80% | 0.50797 | 78.12% | 1.15% | 60.41% | 0.47% | 17,249 | 53.15 | 18.7 / 21.0 | 200/56/17,249/119,396 |
| 85% | 0.37421 | 84.77% | 0.71% | 69.78% | 0.30% | 30,423 | 95.42 | 19.2 / 22.0 | 217/39/30,423/106,222 |
| **88% (1단계 주의)** | 0.33064 | **87.11%** | 0.58% | 71.50% | 0.24% | 38,354 | 125.91 | 19.4 / 22.0 | 223/33/38,354/98,291 |
| 90% | 0.26749 | 90.23% | 0.42% | 77.28% | 0.16% | 55,404 | 203.30 | 20.0 / 23.0 | 231/25/55,404/81,241 |

Q3-oracle 참고: 75% → DRec 75.00%, FP 12,653, FA 39.97 / 85% → DRec 85.16%, FP 31,674, FA 100.04 / 88% → DRec 88.28%, FP 45,124, FA 155.28.

## 5. 결과 파일 (`results/toshiba_ensemble/`)
- `q2_val_summary.csv`, `q3_model_comparison.csv`, `q3_fixed_threshold_metrics.csv`, `q3_oracle_metrics.csv`, `feature_importance_xgb.csv`, `dataset_stats_toshiba.json`
- `confusion_matrix_2tier_toshiba_ensemble.png`, `model_comparison_toshiba_ensemble.png`
