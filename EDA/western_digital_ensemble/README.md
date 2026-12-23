# Western Digital 4구간 고장 시점 실험

기존 Western Digital 전체 기간 전처리 배열을 읽어 `1일 뒤`, `2~3일 뒤`, `4~7일 뒤`, `7일 내 고장 기록 없음`을 예측한다. `failure=1`로 기록된 첫 날짜를 기준으로 하며, 학습·평가 구간 경계를 넘는 7일 노출 기간과 추적이 부족한 음성 후보는 기존 적격 배열에서 제외되어 있다. [기존 데이터 구축 기록](../western_digital_experiments/experiment_report.md)

## 실행 순서

EDA 폴더에서 실행한다. LightGBM 4.6.0과 CatBoost 1.2.8은 이 폴더의 `.deps`에 설치하며, 기존 가상환경의 pandas, NumPy, scikit-learn 1.7.2, XGBoost 3.2.0을 사용한다. 먼저 메모리 안에서 5종 분류기와 Isolation Forest의 NaN 지원을 검사한다.

```bash
python train_western_digital_timing.py --verify-only
python train_western_digital_timing.py --family xgb lgbm rf et catboost
python evaluate_western_digital_ensemble.py
```

현재값과 시계열 입력의 조합 10개를 각자 학습한다. 2025년 7~9월의 월별 순차 OOF를 사용하고, 2025년 4분기에 경보 기준과 모델 조합을 고른 뒤 2026년을 평가한다. 학습 스크립트는 완료된 날짜별 예측 파일을 재사용하므로 중단 이후 같은 명령으로 재개할 수 있다. 데이터와 모델 입력의 순서를 보존하려면 기존 `features.npy`, `rows.npy`, `dataset_info.json`을 한 세트로 유지한다.

## 결과 읽는 법

| 파일 | 내용 |
|---|---|
| `metrics.csv`, `pr_curves.csv`, `pr_validation.png`, `pr_test.png` | 관측행 기준 PR 지표, 고장 이벤트 포착, 경보 임계값, 시점 오차 |
| `metrics_by_hdd_model.csv`, `timing_confusion.csv` | HDD 모델별 이벤트 포착과 고장 시점 구간 혼동 |
| `complementarity.csv`, `unique_or_missed_events.csv` | 대표 모델 사이 TP·FP·FN 중복률과 고유 포착·공통 누락 고장 키 |
| `validation_ensemble_trials.csv`, `selection_before_test.json` | 검증에서만 비교한 조합과 2026년 결과를 계산하기 전에 고정한 결정 |
| `selected_test_alerts.csv`, `experiment_report.md` | 선택 모델의 평가 구간 경보·예상 구간과 전체 실험 정리 |

4구간 확률에서 앞선 세 고장 구간을 합한 값이 7일 내 위험도다. `conditional_expected_days`는 **7일 안에 고장이 기록된다는 조건**으로 계산한 일수이며 7일 내 고장 확률과 함께 해석한다. 같은 날짜의 예산 비교는 관측 10만 행당 최대 경보 20건을 순위 기준으로 배정한다. 2025년 검증에서 고른 고정 기준을 2026년에 그대로 적용한 결과도 별도로 기록한다.
