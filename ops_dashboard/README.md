# HDD 이상 탐지 실무 관제 대시보드

운영자가 열자마자 "오늘 어떤 디스크를 먼저 점검·교체해야 하는지" 보는 단일 페이지 대시보드입니다.
저장소 루트의 `app.py`(여러 페이지 연구용 앱)와는 별개입니다.

## 실행

저장소 루트에서:

```
py -3 -m pip install -r ops_dashboard/requirements.txt
py -3 -m streamlit run ops_dashboard/app.py
```

브라우저에서 `http://localhost:8501`이 열립니다. `data/`에 서빙 파일이 없으면 샘플 데이터를 자동으로 만들어서 띄웁니다
(화면 오른쪽 위에 주황색 "샘플 데이터" 배지가 보입니다).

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

변환:

```
py -3 ops_dashboard/scripts/build_ui_data.py HGST=경로/hgst_q3.parquet Toshiba=경로/toshiba_q3.parquet
```

컬럼 이름이 다르면 `--rename y_prob=risk_score`처럼 바꿀 수 있습니다. 한 번이라도 1티어 이상이 된 디스크만 남기고,
나머지는 날짜·모델별 대수만 집계해서 수 MB로 줄입니다. 샘플로 되돌리려면 `scripts/make_sample_data.py --force`.

## 구조

```
ops_dashboard/
├── app.py                  화면 (필터 → KPI → 차트 → 우선 점검 테이블 → 상세)
├── config/models.json      임계값·모델·검증 수치
├── data/                   scores.parquet, fleet_counts.parquet, meta.json
├── dashboard/
│   ├── data.py             로드, 티어·연속 경보·원인·우선순위 계산
│   ├── charts.py           Plotly 차트
│   ├── style.py            색·카드
│   └── sample.py           샘플 데이터 생성
├── scripts/                build_ui_data.py, make_sample_data.py
├── docs/                   화면기획서 생성 스크립트
└── tests/                  판정 로직 테스트 (py -3 -m pytest ops_dashboard/tests)
```
