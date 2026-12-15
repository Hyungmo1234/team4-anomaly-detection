# 설비 운영 데이터 이상탐지

현대 AI 인사이트 캠퍼스 4조. 마감 2026-12-23.

공기압축기, 유압 시험대, 합성 제조 설비 CSV를 올리고 전처리한 뒤, 비지도 이상탐지와 지도학습을 같은 리더보드에서 비교한다. 화면 문구는 한국어다.

## 온라인 데모

Streamlit Community Cloud에서 이 저장소의 `main`을 배포한다. 메인 파일은 루트의 `app.py`다. Advanced settings에서 Python **3.12**를 고른다. `scikit-learn` 1.10은 3.12 이상에서만 설치된다. `runtime.txt`에도 `python-3.12`를 적어 두었다.

데모 주소: `https://<앱-이름>.streamlit.app`

로컬에서 같은 화면:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`data/samples/` 에 데모 CSV가 gzip으로 들어 있다. 화면은 풀어서 읽는다. 원본 zip으로 다시 만들려면 `python scripts/download_all.py`. shap이 필요하면 `pip install -r requirements-optional.txt`. 테스트는 `pip install -r requirements-dev.txt` 뒤에 `pytest`.

## 샘플

| 파일 | 내용 |
| --- | --- |
| `metropt3_sample.csv.gz` | MetroPT-3를 1분 평균으로 줄인 252,720행. 2020-02-01 00:00 ~ 2020-09-01 03:59. `failure`는 UCI 고장 구간, `pre_failure`는 각 시작 24시간 전 |
| `hydraulic_features.csv.gz` | UCI 447. 사이클 2,205개의 센서 평균·표준편차·최소·최대와 cooler, valve, pump, accumulator, stable |
| `ai4i2020.csv.gz` | UCI 601. 1만 행. 고장 모드 열은 `Machine failure`를 만들 때 빼야 한다 |
| `generic_iot_sample.csv.gz` | 업로드 연습용 합성 2,401행. Kaggle 원본이 아니다 |
| `toshiba_q3_2024_dashboard_sample.csv.gz` | Backblaze Drive Stats, Toshiba, 2024 Q3. 435,263행, 드라이브 5,053대(고장 364대 전체 + 정상 5%, 시드 42). 지도학습 기본 타깃 `fail_within_7d`, 분할은 `serial_number` |

원본 MetroPT-3는 10초 간격이다. UCI 본문의 1Hz와 속성 설명의 0.1Hz가 다르고, 행 수와 실제 간격은 10초와 맞다. 1분 파일은 약 29MB라 저장소에 넣었다.

Backblaze 샘플은 [Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)의 Toshiba 2024 Q3를 줄인 것이다. 전체 표는 [릴리스](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/tag/data-backblaze-toshiba-q3-2024)에 있다. 같은 드라이브가 여러 날에 있으므로 행을 무작위로 나누지 않고 `serial_number`로 나눈다. 개요의 SMART 5·197·198 그림은 중앙값 대신 0보다 큰 드라이브 비율이다. Community Cloud(1GB)에서는 사이드바 최대 행 수를 10만 전후로 둔다. 0이면 43만 행을 모두 읽는다. 날짜는 쪼개지 않고 고장 드라이브를 먼저 남긴다.

## 화면 (데모 영상)

1. **데이터 개요.** 예시 데이터나 CSV를 고르고 행 수, 결측, 중복, 시간 범위, 라벨 후보를 본다. 결측 막대, 타입, 상관, 분포, 고장 구간이 칠해진 센서 곡선을 보여 준다. 긴 곡선은 구간 대표점만 그리며, 지표는 전체 행을 쓴다.
2. **전처리.** 열마다 결측 전략을 정하고 적용한다. 권장 전처리는 수치 보간 또는 중앙값, 범주 최빈값, 값 종류가 적은 범주의 원-핫이다. 스케일은 기본으로 하지 않는다. 거리 모델이 학습 때 다시 표준화한다.
3. **비지도 이상탐지.** 모델을 여러 개 고르고 학습한다. 시간 열이 있으면 앞 70%만 맞추고 뒤 30%로 평가한다. 라벨이 있으면 기본은 정상 행만 학습한다. 임계값은 학습 점수 상위 비율(기본 2%)이고, 슬라이더를 움직여도 다시 학습하지 않는다. 고장 선행시간은 전체 점수에서, 시작 전 48시간 안에 3점 연속으로 넘는 시각으로 계산한다.
4. **지도학습.** 분류와 회귀를 고른다. 시간 열이 있으면 순서를 섞지 않는다. 확률 임계값 슬라이더는 이진 분류에만 있다. SHAP은 트리 모델에서 버튼을 눌렀을 때만 계산한다.
5. **결과 요약.** 이번 세션의 모델 비교, 최고 지표, 센서 방향 문장. 리더보드는 새로고침하면 사라진다.

사이드바에서 데이터셋을 바꿔도 리더보드는 남고, 표에는 데이터 이름이 붙는다.

## 모델

비지도 기본값: 고립 숲, PCA 재구성 오차, KMeans 거리, 롤링 Z-score, 로버스트 Z-score. 추가로 DBSCAN, 가우시안 혼합, LOF, One-Class SVM, Elliptic Envelope, MLP 오토인코더. 점수가 클수록 이상이다. 느린 모델은 행이 많으면 학습 표본만 쓰고 점수는 전체에 매긴다.

분류 기본값: 더미, 로지스틱 회귀, 랜덤 포레스트, HistGradientBoosting. 추가로 KNN, 결정 트리, 엑스트라 트리, 그래디언트 부스팅, AdaBoost, SVM, 나이브 베이즈, MLP, XGBoost, LightGBM. XGBoost와 LightGBM은 설치되어 있을 때만 목록에 나온다.

회귀 기본값: 릿지, 랜덤 포레스트, HistGradientBoosting. 추가로 선형, 라쏘, 결정 트리, 그래디언트 부스팅, KNN, XGBoost, LightGBM.

하이퍼파라미터는 고른 모델만 펼친다. 첫 학습은 기본값으로 충분하다.

## 이 환경에서 잰 기본 학습

평가는 `python scripts/smoke_models.py` 한 번이다. 비지도는 `failure`, 지도학습은 `pre_failure`, 평가 비율 30%, 이상 상위 2%, 선행 조회 48시간, 연속 3점.

MetroPT-3 평가 시작은 2020-06-29 09:55이다. 그래서 점 단위 지표에는 7월 15일 고장이 들어가고, 4월·5월·6월 초 고장은 선행시간에만 나타난다.

| 모델 | F1 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: |
| 고립 숲 | 0.210 | 0.113 | 0.970 |
| PCA 재구성 | 0.109 | 0.039 | 0.733 |
| KMeans 거리 | 0.186 | 0.221 | 0.991 |
| 롤링 Z-score | 0.009 | 0.008 | 0.703 |
| 로버스트 Z-score | 0.035 | 0.029 | 0.920 |

KMeans 선행시간(2%): 공기 누출 1은 19.4시간, 2는 0.23시간, 3은 47.8시간, 4는 조회 시작부터 이미 넘어 ≥47.8시간. 고립 숲은 1번 37.4시간, 2번 0.05시간(약 3분), 3번 47.4시간, 4번도 ≥47.8시간. 1%로 좁히면 KMeans는 2번을 놓치고 3번은 0.15시간만 남는다. 5%로 넓히면 1·3번이 조회창 거의 전체로 늘어나고 4번은 여전히 검열이다.

`pre_failure` 분류는 시간 순 분할에서 더미 F1 0, PR-AUC 0.013, 정확도 0.987이다. 로지스틱 F1 0.028, PR-AUC 0.030, ROC-AUC 0.575. 랜덤 포레스트와 HistGradientBoosting도 F1이 0.02 근처이고 ROC는 0.5 아래다. 앞선 고장의 패턴이 7월 평가 구간으로 잘 이어지지 않았다.

유압 `cooler` 분류(매크로 F1): 더미 0.167, 로지스틱·랜덤 포레스트 0.998, HistGradientBoosting 1.000. AI4I `Machine failure`: 더미 정확도 0.966이지만 F1은 0. HistGradientBoosting F1 0.645, PR-AUC 0.749, ROC-AUC 0.974. 합성 예시는 `anomaly_flag` 랜덤 포레스트 F1 0.989, `predicted_remaining_life` 랜덤 포레스트 R² 0.656.

## 한계

- 점 단위 F1은 공식 고장 구간만 양성으로 본다. 고장 전 점수 상승은 거짓 양성이 된다. 구간을 맞춘 지표는 쓰지 않았고, 선행시간을 따로 보여 준다.
- 선행시간의 해상도는 샘플 간격(1분)이다. 조회창 첫 점부터 넘으면 하한으로 표시한다.
- UCI 고장 표는 두 번째 행 번호가 #1로 중복되고, 5월 29일 고장의 정비 메모가 30Apr로 적혀 있다. 2024년 일부 논문은 2번 끝을 5월 29일 23:59로 적지만, 여기서는 UCI 표의 5월 30일 06:00을 따른다. 4월 18일 23:59는 23:59:59까지 포함한다.
- 학습은 과거 정상만 쓰고 지표는 뒤 30%만 본다. 평가 시작보다 앞선 고장은 점수와 선행시간에는 있으나 F1에는 없다.
- 그룹 Z-score는 전체 구간의 그룹 통계라 탐색용이다.
- DBSCAN 점수는 핵심 점까지의 거리다. MLP 오토인코더는 은닉층 하나의 얕은 병목이다.
- 리더보드는 세션 메모리만 사용한다. 정확도는 불균형에서 오해를 부르고, 이상 점수 단위는 모델마다 다르다.
- shap, xgboost, lightgbm이 없으면 그 기능만 빠진다. PyCaret 같은 자동 학습 묶음은 쓰지 않는다.
- Kaggle 제조 CSV는 로그인이 필요해 넣지 않았다. `generic_iot_sample.csv.gz`는 합성이다.

## 출처

- MetroPT-3. UCI 791. Davari 등. DOI 10.24432/C5VW3R. CC BY 4.0.
- Condition monitoring of hydraulic systems. UCI 447. ZeMA.
- AI4I 2020 Predictive Maintenance. UCI 601.
