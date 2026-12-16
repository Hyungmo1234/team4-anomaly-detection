# SMART 데이터 기반 HDD 이상 탐지 및 고장 예측

현대 AI 인사이트 캠퍼스 4조.

하루 한 번 기록된 SMART 값으로, 그 하드디스크가 **7일 안에 고장 나는지** 맞추는 프로젝트다. 데이터는 [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)의 2024년 3분기 Toshiba 드라이브다.

대시보드: [https://team4-anomaly-detection.streamlit.app/](https://team4-anomaly-detection.streamlit.app/)

## 목표

- 드라이브별 일별 SMART 스냅샷에서 `fail_within_7d`를 분류한다. 고장일 포함 이전 7일이면 1이다.
- 비지도 이상탐지(고립 숲 등)를 같은 라벨로 점수화하고, 랜덤 포레스트·XGBoost 같은 지도학습과 비교한다.
- 양성 비율이 약 0.64%라 정확도 대신 **PR-AUC**와 **재현율**을 본다.
- 같은 드라이브의 다른 날이 학습과 평가에 동시에 들어가지 않게 `serial_number`로 나눈다.

## 데이터

원본은 Backblaze의 `data_Q3_2024.zip`(2024-07-01 ~ 2024-09-30, 92일)이다. `model`이 `TOSHIBA `로 시작하는 행만 남겼다. 하루·드라이브당 한 행이다.

`failure=1`은 **고장난 드라이브의 마지막 날에만** 붙는다. 그 전날은 0이다. 빈 SMART 칸은 그 모델이 그 속성을 보고하지 않는다는 뜻이다. Toshiba에서 전부 비어 있던 SMART 열 128개를 지워 197열을 **69열**로 줄였다. SMART 187·188은 여기에 없다.

전체 Toshiba 표는 8,389,134행, 드라이브 94,149대, 고장 364건이다. Backblaze 블로그의 Toshiba 고장 345건과 다른 이유는 블로그가 부트 드라이브와 분기 말 100대 미만 모델을 빼기 때문이다.

대시보드에 넣은 샘플은 고장 364대의 일별 기록 전부와 정상 드라이브의 5%(시드 42)다. 435,263행, 5,053대. 화면은 메모리 1GB에 맞춰 기본 10만 행만 읽고, 날짜를 쪼개지 않은 채 고장 드라이브를 먼저 남긴다.

파일은 [릴리스 data-backblaze-toshiba-q3-2024](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/tag/data-backblaze-toshiba-q3-2024)에 있다.

| 파일 | 내용 |
| --- | --- |
| [toshiba_q3_2024.parquet](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/download/data-backblaze-toshiba-q3-2024/toshiba_q3_2024.parquet) | 전체 69열 |
| [toshiba_q3_2024.csv.gz](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/download/data-backblaze-toshiba-q3-2024/toshiba_q3_2024.csv.gz) | 같은 표의 CSV |
| [toshiba_q3_2024_dashboard_sample.csv.gz](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/download/data-backblaze-toshiba-q3-2024/toshiba_q3_2024_dashboard_sample.csv.gz) | 대시보드 샘플. 저장소 `data/samples/`에도 있다 |

## 주요 SMART

아래는 69열 안에 있는 속성만 적었다. 대시보드 샘플은 이 가운데 raw 10개(5, 9, 191, 192, 193, 194, 196, 197, 198, 199)를 기본 피처로 쓴다.

| ID | 의미 | 샘플 raw |
| --- | --- | --- |
| 5 | 재할당 섹터 | 있음 |
| 197 | 보류 섹터 | 있음 |
| 198 | 오프라인 보정 불가 | 있음 |
| 9 | 통전 시간 | 있음 |
| 194 | 온도 | 있음 |
| 193 | 로드/언로드 횟수 | 있음 |
| 4 | 기동/정지 횟수 | 전체 표에만 |
| 191 | 충격(G-sense) 오류 | 있음 |
| 192 | 전원 차단 후퇴 | 있음 |
| 196 | 재할당 이벤트 | 있음 |
| 199 | CRC 오류 | 있음 |

전체 69열에는 식별·위치 열(`date`, `serial_number`, `model`, `capacity_bytes`, `failure`, 데이터센터, 클러스터, 볼트, 포드)과 SMART 1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 23, 24, 27, 191–194, 196–199, 220, 222–224, 226, 240–242의 normalized·raw가 있다. 187은 없다.

## 분석 흐름

1. **EDA.** 행 수, 결측, 모델별 고장, 고장일 기준 SMART 5·197·198에서 0보다 큰 드라이브 비율. 중앙값은 대부분 0이라 비율로 본다.
2. **피처.** 기본은 SMART raw다. 분석에서 더하는 파생은 드라이브별 **7일 차분**(오늘 − 7일 전)과 **ever-nonzero**(그날까지 한 번이라도 0을 넘었는지)다. 전처리 화면에서 구간 차분을 붙일 수 있다. `failure`, `failed_drive`, `fail_within_7d`, `serial_number`, `date`는 피처로 쓰지 않는다.
3. **비지도 기준선.** 고립 숲을 정상 위주로 맞추고, 점수를 `fail_within_7d`의 PR-AUC·재현율로 읽는다. PCA, KMeans, 롤링 Z도 같은 화면에서 고른다.
4. **지도학습.** 타깃 `fail_within_7d`. 랜덤 포레스트와 XGBoost(설치되어 있을 때)를 로지스틱, HistGradientBoosting과 같이 학습한다.
5. **비교.** 모델 비교 화면에 세션 리더보드로 모은다. 지표는 PR-AUC와 재현율이다.

분할은 `GroupShuffleSplit`으로 `serial_number` 단위다. 시간 순으로 행만 자르면 같은 드라이브의 앞날이 학습, 뒷날이 평가에 들어가 답이 샌다.

## 평가와 한계

- 양성은 약 0.64%다. 전부 정상이라고 해도 정확도는 99% 근처가 되므로 정확도로 모델을 고르지 않는다.
- Backblaze는 SMART가 나빠진 드라이브를 고장 전에 교체한다. 그렇게 빠진 드라이브는 `failure=1`이 되지 않아, 곧 고장 날 드라이브가 정상으로 남는다. 라벨은 실제 위험보다 적다.
- `failure=1`은 마지막 날뿐이다. 이 열이나 `failed_drive`를 피처로 쓰면 정답이 새어 나간다.
- 빈 값은 측정값 0이 아니다. 학습 편의를 위해 수치 결측을 중앙값으로 채우면, 미보고를 관측된 값처럼 다루게 된다.
- 샘플은 고장 드라이브 전부와 정상 5%라 모집단 비율과 다르다. 화면에서 행을 더 줄여도 드라이브 단위로만 줄인다.
- 리더보드는 브라우저 세션에만 있다.

## 실행

Streamlit Community Cloud는 이 저장소 `main`을 배포한다. 메인 파일은 루트 `app.py`, 의존성은 `requirements.txt`다. Advanced settings의 Python은 **3.12**다. `scikit-learn` 1.10은 3.12 이상에서만 설치되고, `runtime.txt`에도 `python-3.12`가 있다.

로컬:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

처음 화면은 Backblaze 샘플 10만 행이다. 전체를 보려면 사이드바 최대 행 수를 0으로 두고 불러오기를 누른다. shap은 `pip install -r requirements-optional.txt`. 테스트는 `pip install -r requirements-dev.txt` 뒤에 `pytest`.

## 저장소

```text
app.py                 Streamlit 진입점
requirements.txt       Cloud가 설치하는 의존성
runtime.txt            python-3.12
src/                   로딩, 모델, 다섯 페이지
data/samples/          대시보드에 넣은 gzip 샘플
scripts/               샘플 받기, 스모크
tests/
```

사이드바의 다른 항목(MetroPT-3 공기압축기, 유압 시험대, AI4I 2020, 합성 IoT)은 예전에 올려 둔 추가 샘플이다. 지표를 다시 찍으려면 `python scripts/smoke_models.py`.

## 출처

- Backblaze Drive Stats. [하드 드라이브 테스트 데이터](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
- 이 저장소의 Toshiba 2024 Q3 추출. [릴리스](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/tag/data-backblaze-toshiba-q3-2024).
- 추가 샘플: MetroPT-3 UCI 791, 유압 시스템 UCI 447, AI4I 2020 UCI 601. 합성 IoT CSV는 Kaggle 원본이 아니다.
