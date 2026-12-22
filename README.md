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

## 설비 모니터링

디스크가 있는 PC의 에이전트가 SMART를 중앙 PC로 보내고, 대시보드의 **설비 모니터링**이 모아서 보여 줍니다. 수집과 임계값 경보 자체는 Zabbix의 SMART 템플릿이나 Scrutiny 같은 도구에도 있습니다. 여기서 더하는 것은 Backblaze로 학습한 **7일 고장 확률**, **고립 숲 이상 점수**, 그리고 왜 걸렸는지에 대한 짧은 설명입니다. 새 종류라고 말하지 않습니다.

```text
시설 PC (agent, smartctl) --POST /report--> 중앙 PC (collector, :8000, SQLite)
                                                      |
                                                      +--> Streamlit 설비 모니터링
```

화면 맨 위에서 **실제 수집 설비**와 **샘플 설비(Backblaze 재생)** 를 고릅니다. 두 셋은 한 화면에 같이 나오지 않고, 셋 안에서는 설비 하나 또는 전체를 고릅니다. **관제 보기**는 같은 수집 데이터로 벽면 모니터용 타일, 반원 게이지, 심각도 막대, 경보 칸을 보여 줍니다. 기본 새로고침은 30초이고, 상세 표는 설비 모니터링에 그대로 있습니다. 수집 서버에 닿지 않으면 실제 수집 화면은 실행 방법만 보여 주고 샘플 디스크는 넣지 않습니다. 샘플은 샘플 셋으로 들어가 따로 봅니다.

같은 Wi-Fi에 있으면 됩니다. 중앙 PC `192.168.50.162`의 Windows 방화벽에는 TCP 8000이 이미 열려 있습니다. 주소를 바꾸려면 수집 서버의 `--host`/`--port`와 에이전트의 `--url`을 같게 맞춥니다. 대시보드가 Streamlit Cloud에서 돌 때는 집 PC의 수집 서버에 닿지 않습니다.

수집 기록은 SQLite입니다. 기본 파일은 저장소의 `data/fleet.sqlite` 이고, `GET /health`의 `db_path`가 서버가 실제로 쓰는 경로입니다. 바꾸려면 `set FLEET_DB=D:\fleet\fleet.sqlite` 또는 `py -3 collector\server.py --db D:\fleet\fleet.sqlite` 입니다. 샘플 재생이 읽는 파일은 `data/samples/toshiba_q3_2024_dashboard_sample.csv.gz` 입니다. 전체 69열 parquet는 릴리스의 [toshiba_q3_2024.parquet](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/download/data-backblaze-toshiba-q3-2024/toshiba_q3_2024.parquet) 이고, 이 페이지는 그 파일을 읽지 않습니다. 샘플에는 datacenter/cluster/pod가 없어 시리얼을 설비 A–F로 나눕니다.

가상 재생의 HDD 점수는 샘플 드라이브의 70%로 맞춘 작은 랜덤 포레스트(`fail_within_7d`)와, 정상 구간만 맞춘 고립 숲입니다. 나머지 30%는 평가용이라 조기 경보 예시는 그쪽만 씁니다. 확률은 불균형을 맞춘 점수라 0.64%라는 실제 빈도와 같지 않고, 주의/위험 슬라이더로 오경보를 조절합니다. 규칙 기준은 재할당(5)·보류(197)·보정불가(198)·187이 0보다 크거나 온도가 50°C를 넘는 경우입니다. NVMe는 이 HDD 모델 대상이 아니므로 예비 공간, 사용률, 미디어 오류, 온도만 보고 `모델 대상 아님(NVMe)`라고 적습니다.

Windows에서 중앙 PC:

```bat
py -3 -m pip install -r requirements-collector.txt
collector\run_collector.bat
```

직접 실행은 `py -3 collector\server.py --host 0.0.0.0 --port 8000` 입니다. 다른 포트는 `set FLEET_PORT=8000`, 다른 DB 파일은 `set FLEET_DB=D:\fleet\fleet.sqlite` 입니다. 수집 서버를 다시 켜면 기존 `data/fleet.sqlite`에 열이 추가됩니다. 이미 쌓인 행은 그대로 두고, 새 열은 비어 있습니다. 예전 에이전트가 보내던 smartctl JSON도 이 버전 수집 서버가 펌웨어, 용량, NVMe 건강 로그까지 읽어 저장합니다.

대시보드를 이 PC에서 다른 사람이 보게 하려면 `run_dashboard.bat` 입니다. `PYTHONUTF8=1`과 함께 `0.0.0.0:8501`에서 이메일 질문 없이 뜹니다. `requirements.txt`는 주석이 ASCII이고, Python 3.11에서는 scikit-learn 1.7.2, 3.12(Cloud)에서는 1.10.0을 설치합니다.

Windows에서 시설 PC (smartmontools 7.x, 기본 경로 `C:\Program Files\smartmontools\bin\smartctl.exe`):

`agent\install_agent_task.bat` 을 더블클릭합니다. 설비 이름과 수집 주소(기본 `http://192.168.50.162:8000`)를 묻고, `agent\agent_config.json`에 저장한 뒤 작업 스케줄러 `HDD-SMART-Agent`를 등록합니다. 로그온할 때와 로그인된 동안 5분마다 `pythonw`/`pyw`로 창 없이 `--once`를 실행합니다. 현재 사용자 작업이라 관리자 권한은 필요 없습니다. 지울 때는 `agent\uninstall_agent_task.bat` 입니다. 설정 파일은 남습니다.

창을 열어 두고 한 번 보내려면 `agent\run_agent.bat` 입니다. 같은 `agent_config.json`을 읽습니다. 환경변수 `FACILITY`, `FLEET_URL`이나 `--facility`, `--url`이 있으면 그 값이 우선입니다. 서버가 안 되면 `%USERPROFILE%\.hdd-smart-agent\buffer.jsonl`에 쌓였다가 다음에 다시 갑니다. 숨은 실행의 로그는 `%USERPROFILE%\.hdd-smart-agent\agent.log` 입니다. 호스트 정보(OS, 디스크 사용량, 가동 시간)는 에이전트 0.2.0부터 붙습니다. 시설 PC는 에이전트를 다시 받아 `install_agent_task.bat`을 한 번 실행하면 됩니다. 예전 에이전트도 디스크 SMART는 계속 보냅니다.

Linux에서는 `python3 agent/smart_agent.py --once --url http://192.168.50.162:8000 --facility 창고` 이고, smartctl은 PATH에 있으면 됩니다.

데모 순서: 중앙 PC에서 수집 서버를 띄우고, 시설 PC에서 `--facility`를 다르게 넣어 `--once`로 보낸 뒤 대시보드의 실제 수집 설비에서 설비별로 봅니다. 서버가 없을 때는 그 화면에 시작 방법만 나옵니다. 샘플 비교는 샘플 설비로 들어가 날짜와 설비 A–F를 고르며 정상/주의/위험, 순위, 규칙과 ML을 봅니다.

## 실행

Streamlit Community Cloud는 이 저장소 `main`을 배포한다. 메인 파일은 루트 `app.py`(실무 관제 대시보드 `ops_dashboard/app.py`를 실행), 의존성은 `requirements.txt`다. 예전 여러 페이지 연구용 앱은 `streamlit run legacy_app.py`. Advanced settings의 Python은 **3.12**다. Cloud는 `scikit-learn` 1.10을 쓰고, Windows Python 3.11은 같은 파일에서 1.7.2를 받습니다. `runtime.txt`는 `python-3.12`입니다.

로컬:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Render 수집 서버(`https://team4-smart-collector.onrender.com`)는 Cloud 대시보드가 기본 주소로 읽으므로 Streamlit Secrets에 `COLLECTOR_URL`을 넣지 않아도 된다. 끄려면 `COLLECTOR_URL=off` (`ops_dashboard/README.md` 참고).

수집 서버만 따로 쓸 때는 `pip install -r requirements-collector.txt` 입니다. Cloud용 `requirements.txt`에는 넣지 않습니다.

처음 화면은 Backblaze 샘플 10만 행이다. 전체를 보려면 사이드바 최대 행 수를 0으로 두고 불러오기를 누른다. shap은 `pip install -r requirements-optional.txt`. 테스트는 `pip install -r requirements-dev.txt` 뒤에 `pytest`.

## 저장소

```text
app.py                      Streamlit 진입점 (ops_dashboard 실무 관제 대시보드)
legacy_app.py               예전 여러 페이지 연구용 앱
requirements.txt            Cloud가 설치하는 의존성
requirements-collector.txt  수집 서버용 fastapi, uvicorn
runtime.txt                 python-3.12
agent/                      시설 PC용 smartctl 에이전트 (Python 3.10+)
collector/                  중앙 PC 수집 서버 (기본 0.0.0.0:8000)
src/                        로딩, 모델, 설비 모니터링을 포함한 페이지
data/samples/               대시보드에 넣은 gzip 샘플
scripts/                    샘플 받기, 스모크
tests/
```

사이드바의 다른 항목(MetroPT-3 공기압축기, 유압 시험대, AI4I 2020, 합성 IoT)은 예전에 올려 둔 추가 샘플이다. 지표를 다시 찍으려면 `python scripts/smoke_models.py`.

## 출처

- Backblaze Drive Stats. [하드 드라이브 테스트 데이터](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
- 이 저장소의 Toshiba 2024 Q3 추출. [릴리스](https://github.com/Hyungmo1234/team4-anomaly-detection/releases/tag/data-backblaze-toshiba-q3-2024).
- 추가 샘플: MetroPT-3 UCI 791, 유압 시스템 UCI 447, AI4I 2020 UCI 601. 합성 IoT CSV는 Kaggle 원본이 아니다.
