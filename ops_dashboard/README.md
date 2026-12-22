# HDD 이상 탐지 실무 관제 대시보드

운영자가 열자마자 "오늘 어떤 디스크를 먼저 점검·교체해야 하는지" 보는 대시보드입니다. 화면은 2개입니다.

- **OPS-01 관제 화면** (기본): 필터 → KPI → 현황 차트 → 우선 점검 테이블 → 상세
- **OPS-02 전체 디스크 현황**: '모니터링 디스크' 카드 아래 **전체 디스크 보기 ›** 를 누르거나 주소에 `?view=disks`.
  디스크 1대 = 타일 1장(고위험·주의·정상·미수신), 타일을 누르면 아래 상세가 그 디스크로 바뀝니다.
  모니터링 대수가 200대 이하면 모든 디스크를 개별 타일로, 넘으면 경보·미수신만 개별 타일이고 정상은 모델별 묶음입니다.
  미수신 = 최근 7일 안에 데이터가 있었는데 기준일에는 없는 디스크. 제조사·기준일 필터는 두 화면이 같은 값을 씁니다.

Streamlit Community Cloud 배포 진입점은 저장소 루트 `app.py`이며, 이 대시보드를 실행합니다
(예전 여러 페이지 연구용 앱은 루트 `legacy_app.py`). 배포본은 git에 들어 있는 시연용 30대 세트
(`data/scores.parquet`, `data/fleet_counts.parquet`, `data/meta.json`)로 바로 뜹니다. 파일이 없으면 같은 세트를
자동 생성하고, 폴더에 쓸 수 없으면 임시 폴더에 만듭니다.

**SMART 자동 수집 (로컬 PC 전용)**: smartctl과 수집 엔진 의존성(`requirements-collector.txt`)이 있는 PC에서 띄우면,
대시보드가 떠 있는 동안 이 PC 디스크 SMART를 `OPS_AUTOCOLLECT_INTERVAL`초(기본 300)마다 `data/fleet.sqlite`에 쌓고
머리글 아래에 상태 한 줄을 보여 줍니다(`-- --live`로 띄우면 화면에도 반영). 프로세스당 하나, 락 파일로 여러 프로세스 중복 방지.
Streamlit Cloud, smartctl 없음, 쓰기 불가, `OPS_AUTOCOLLECT=0` 이면 조용히 꺼지고 표시도 없습니다 (`dashboard/autocollect.py`).

**원격 수집 서버 (Render) 연결**: Streamlit Community Cloud에서는 환경 변수·Secrets에 `COLLECTOR_URL`이 없어도
코드의 기본 주소 `https://team4-smart-collector.onrender.com`(`dashboard/live.py`의 `DEFAULT_COLLECTOR_URL`)로 연결하므로
Streamlit Secrets 설정은 필요 없습니다. 주소 우선순위는 환경 변수 `COLLECTOR_URL` → Secrets `COLLECTOR_URL` → (Cloud일 때만) 기본 주소입니다.
원격 연결을 끄려면 `COLLECTOR_URL=off`로 둡니다. 로컬 실행은 예전처럼 `COLLECTOR_URL`을 줬을 때만 원격 서버를 읽습니다.
수집 서버가 받는 보고가 아직 없으면 화면은 시연 데이터로 보여 주고, 30초마다 다시 확인합니다.
무료 플랜 수집 서버가 잠들어 있으면 첫 조회가 5초 뒤 실패해 시연 데이터로 뜨고, 서버가 깨어난 뒤(약 50초) 다음 재시도(실패 후 60초)부터
새로고침 없이 실시간 데이터로 바뀝니다.

## 실행

저장소 루트에서:

```
py -3 -m pip install -r ops_dashboard/requirements.txt
py -3 -m streamlit run ops_dashboard/app.py
```

브라우저에서 `http://localhost:8501`이 열립니다. `data/`에 서빙 파일이 없으면 샘플 데이터를 자동으로 만들어서 띄웁니다
(화면 오른쪽 위에 주황색 "샘플 데이터" 배지가 보입니다).

## 시연용 30대 세트

발표 시연은 디스크 30대(HGST 16 · Toshiba 14)로 합니다. 정상 디스크의 일별 데이터까지 들어 있어 OPS-02에서 전부 개별 타일로 보입니다.

```
py -3 ops_dashboard/scripts/make_sample_data.py --demo          샘플 30대 (고위험 2 · 주의 5 · 미수신 2 · 정상 21)
py -3 ops_dashboard/scripts/make_sample_data.py                 전체 규모 샘플(약 16만 대)로 되돌리기
py -3 ops_dashboard/scripts/build_ui_data.py HGST=hgst.parquet Toshiba=toshiba.parquet --demo 30
                                                                실제 예측 결과에서 30대 고르기 (경보 디스크 + 정상 디스크)
```

## 학습 결과가 바뀌었을 때

| 바뀐 것 | 할 일 | 코드 수정 |
|---|---|---|
| 임계값, 선정 모델, 검증 수치 | `config/models.json`의 숫자만 고치고 브라우저 새로고침 | 없음 |
| 예측 점수 (모델 재학습) | `scripts/build_ui_data.py` 다시 실행 | 없음 |
| Western Digital 결과 완료 | `models.json`에서 `"status": "ready"`로 바꾸고 `tier1`, `tier2`, `metrics` 입력 + 예측 파일 변환 | 없음 |

- 티어(고위험/주의)와 연속 경보 일수는 앱이 데이터를 읽을 때 계산합니다. 그래서 임계값만 바꿔도 화면 전체가 바뀝니다.
- `metrics`에서 모르는 값은 `null`로 두면 화면에 "—"로 나옵니다.
- 임계값을 **낮추면** 서빙 파일에 없는 디스크가 새로 걸릴 수 있으니 `build_ui_data.py`를 다시 실행하세요. 올리는 건 그대로 됩니다.

## 실제 예측 결과 연결

팀원 노트북에서 2026 Q3 테스트 기간의 **디스크-일 1행짜리 예측 결과**를 parquet나 csv로 저장해 주세요.

| 컬럼 | 필수 | 설명 |
|---|---|---|
| `date` | O | 날짜 |
| `manufacturer` | △ | `models.json`의 이름과 같게 (`HGST`, `Toshiba`, `Western Digital`). 없으면 변환할 때 지정 |
| `serial_number`, `model` | O | |
| `risk_score` | O | 선정 모델의 최종 점수 (0~1) |
| `smart_5_raw`, `smart_187_raw`, `smart_197_raw`, `smart_198_raw` | O | 상세 차트용 |
| `iforest_score` | 선택 | "IF 이상점수 높음" 원인 표시용 |
| `top_reason` | 선택 | 모델이 뽑은 원인. 있으면 규칙 대신 이걸 표시 |
| `failure` | 선택 | 테스트 정답 (상세 화면에 실제 고장일 표시) |
| `smart_9_raw` | 선택 | 가동 시간 (OPS-02 상세에 표시) |

변환:

```
py -3 ops_dashboard/scripts/build_ui_data.py HGST=경로/hgst_q3.parquet Toshiba=경로/toshiba_q3.parquet
```

컬럼 이름이 다르면 `--rename y_prob=risk_score`처럼 바꿀 수 있습니다. 한 번이라도 1티어 이상이 된 디스크만 남기고,
나머지는 날짜·모델별 대수만 집계해서 수 MB로 줄입니다. 샘플로 되돌리려면 `scripts/make_sample_data.py --force`.

## 실시간 모드 (각 PC 보고 → 보고마다 점수)

```
시연 PC들 (agent/smart_agent.py, 15초마다) ─┐
재생 에이전트 (agent/replay_hdd.py)        ─┼─POST /report→ 수집 서버(collector, :8000) ─ scores 테이블 → 대시보드 --live
```

수집 서버가 보고를 받을 때마다 디스크 종류에 맞는 점수 **하나**를 계산해 `data/fleet.sqlite`에 남깁니다.

| 표 | 내용 |
|---|---|
| `readings` | 보고 1건 = 1행 (15초 기록). 지우지 않습니다. 점수·등급(정상/주의/위험)·온도·SMART 요약·계산에 쓴 레코드 |
| `daily` | 확정된 하루 기록. 날이 바뀌면(다음 날 첫 보고 때, 또는 서버를 다시 켤 때) 그날 마지막 보고가 올라갑니다. 늦게 온 과거 보고가 있으면 그날을 다시 확정합니다 |
| `scores` | 디스크·날짜당 가장 최근 점수 1행 (일 단위 화면용, 보고마다 덮어씀) |

모델 피처(7·30일 변화량 등)는 학습 때처럼 **일 단위**라서, 오늘 점수 = 확정된 과거 일별 기록 + 방금 받은 보고로 계산합니다. 15초마다 점수가 다시 계산되지만, HDD SMART 값은 하루 안에서 거의 변하지 않으므로 모델 점수는 천천히 움직입니다 (SSD 규칙 점수는 온도·오류가 바로 반영).
디스크 상세 화면 아래 "15초 기록"에서 기간(15분·1시간·6시간·24시간·전체)별 점수·온도 추이와 기록 표를 보고 CSV로 받을 수 있습니다. API: `GET /readings/{device_id}?limit=240`.

| 디스크 | 점수 | 화면 묶음 | 임계값 (주의 / 고위험) |
|---|---|---|---|
| HDD, 학습 모델이 있는 제조사 (지금은 HGST) | 학습 모델 확률. 학습 때와 같은 98개 피처(7·30일 변화량 등)를 일별 기록으로 계산 | 제조사 이름 | `scoring/models.json` (HGST 0.2374 / 0.6305) |
| SSD/NVMe, 모델이 없는 제조사 HDD (Toshiba·WD·Seagate) | 규칙 기반 점수 (모델 아님): NVMe 경고 플래그·예비 공간·미디어 오류·수명 사용률·온도, SATA는 SMART 5/187/197/198·자가진단 | `기타` | 0.4 / 0.8 |

제조사별 점수를 평균 내지 않습니다. HDD 모델은 SSD 항목을 입력으로 받지 못하고, 제조사마다 점수 눈금(임계값)이 다릅니다. 디스크 상세의 "점수 종류"에 어느 쪽인지 적힙니다.
팀원 모델 파일이 생기면 `scoring/models.json`에서 그 제조사를 `"status": "ready"`로 바꾸고 `model_path`·`meta_path`(학습 피처 목록이 든 JSON)·`tier1`(주의)·`tier2`(위험)를 채웁니다. 모델 파일이 여러 모델의 목록이면 `"weights": [0.9, 0.1]`처럼 섞는 비율을 줄 수 있습니다 (없으면 평균).

시연 순서 (중앙 PC, 저장소 루트):

```
py -3 -m pip install -r requirements-collector.txt
py -3 collector\server.py --host 0.0.0.0 --port 8000
py -3 -m streamlit run ops_dashboard/app.py -- --live          (10초마다 새로 고침)
py -3 agent\replay_hdd.py run --server http://127.0.0.1:8000 --interval 10
```

- 시연 PC마다: `py -3 agent\smart_agent.py --url http://<중앙 PC IP>:8000 --facility 시연실` (기본 15초마다, `--seconds 30`으로 바꾸기, `--once`로 한 번만).
- 재생 에이전트: Backblaze 2025 Q4 HGST 실제 기록 16대(고장 4대: 모델이 고장 전에 잡은 3대 + 놓친 1대, 정상 12대)를 가상 PC 4대(`REPLAY-01`~`04`)로 보냅니다.
  처음 30일(피처 준비용)은 바로 보내고, 그다음은 `--interval`초마다 하루씩 40일입니다 (10초면 약 7분). 고장 난 디스크는 고장일 뒤 기록이 없어 "미수신"이 됩니다.
  화면에서는 재생 중인 마지막 날이 오늘이 되도록 날짜를 옮겨 보여 주고, 원래 날짜는 "점수 종류"에 "재생 기록일"로 남깁니다.
- 시연용 가상 장비 20대: `py -3 agent\fake_fleet.py --server http://127.0.0.1:8000` (15초마다, 20분 시나리오, 끝나면 마지막 상태 유지).
  HGST 6(학습 모델: 정상 4·주의 1·위험 1, Backblaze 실제 기록을 지난 날짜 이력으로 먼저 보냄) · WD 6(점점 나빠짐 1·주의 1·정상 4) · Seagate 6(점점 나빠짐 1·처음부터 위험 1·정상 4) · Toshiba 2(정상).
  WD·Seagate·Toshiba는 모델 파일이 없어 규칙 기반 점수지만 화면에서는 제조사별로 묶입니다. `--prefill 20`이면 지난 20분치 기록을 먼저 한꺼번에 채웁니다. 화면 머리에 "가상 장비 n대"로 따로 셉니다.
- 재생 세트는 `data/replay/`에 있습니다. 다시 만들려면 `py -3 agent\replay_hdd.py make` (`data/hgst/2025_Q4_HGST.csv.gz` 필요, 약 1분). 선택 결과와 오프라인 점수는 `replay_meta.json`에 남습니다.
- 다시 처음부터 시연하려면 수집 서버를 끄고 DB 파일을 지운 뒤(또는 `--db`로 새 파일) 다시 켭니다.

## 구조

```
ops_dashboard/
├── app.py                  데이터 로드 + 화면 전환 (?view=disks), -- --live 면 수집 서버 DB
├── config/models.json      임계값·모델·검증 수치
├── data/                   scores.parquet, fleet_counts.parquet, meta.json
├── dashboard/
│   ├── view_ops.py         OPS-01 관제 화면
│   ├── view_disks.py       OPS-02 전체 디스크 현황
│   ├── views_common.py     머리글, 두 화면이 같이 쓰는 필터, 화면 전환
│   ├── live.py             실시간 모드: 수집 서버 scores·readings 테이블 → 화면 데이터
│   ├── data.py             로드, 티어·연속 경보·원인·우선순위 계산
│   ├── disks.py            디스크별 상태(미수신 포함), 개별/묶음 타일 배치
│   ├── disk_map.py         디스크 맵 그림 (Plotly)
│   ├── charts.py           Plotly 차트
│   ├── style.py            색·카드
│   └── sample.py           샘플 데이터 생성 (전체 규모 / 시연 30대)
├── scripts/                build_ui_data.py, make_sample_data.py
├── docs/                   화면기획서 생성 스크립트
└── tests/                  판정 로직 테스트 (py -3 -m pytest ops_dashboard/tests)
```
