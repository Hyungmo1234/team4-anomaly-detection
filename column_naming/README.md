# SMART 컬럼 이름 매핑 (이미지 명칭)

팀 슬랙 요청(2026-12-17 10:13 KST, 전한범): "smartid columns의 이름들도 위 이미지에서의 명칭으로 변경"
기준 이미지: `Backblaze_Q3_2026_SMART_ID_제조사별_비교표시.png` (슬랙 파일 F0CTCNFDKB4, 09:33 KST 게시)

## 파일
- `smart_column_map.csv` / `smart_column_map.json`: 원래 이름 ↔ 새 이름 매핑. 원래 이름(`smart_N_raw`, `smart_N_normalized`)이 그대로 남아 있어 언제든 되돌릴 수 있다.
- `rename_columns.py`: 파일 또는 DataFrame 의 컬럼 이름을 바꾸는 도구.
- `source/`: 기준 이미지와, 판독 대조용으로 쓴 드라이브 참고 파일(36개_ID).

## 이름 규칙
- 이미지에는 제조사별 열이 여러 개 있어, 공통 명칭인 **Backblaze 열**을 기준으로 했다.
- Backblaze 열이 "공식 확인 불가"인 18, 22, 90, 174, 254번은 이미지의 제조사 열에 있는 HDD 명칭으로 대신했다(`name_source` 열에 출처 표시).
- `display_name`: 이미지 문구 그대로. `new_raw` / `new_normalized`: 코드용 이름(공백·`/`·`-` 를 `_` 로 바꾸고 `_raw` / `_normalized` 접미사 유지).
- 이미지에 없는 `smart_201` 과 SMART 가 아닌 컬럼(date, serial_number, model, capacity_bytes, failure, datacenter 등)은 바꾸지 않는다.
- 기존 실험 스크립트(`experiments/undersampling_hgst`)는 원래 이름을 그대로 쓴다. 이 폴더는 이름을 바꾸는 선택 도구일 뿐이다.

## 사용
```
python column_naming/rename_columns.py --to new      -i data/hgst/2025_Q4_HGST.csv.gz -o out/q4_named.csv.gz
python column_naming/rename_columns.py --to original -i out/q4_named.csv.gz          -o out/q4_back.csv.gz
```
```python
from rename_columns import rename_df   # column_naming 폴더를 sys.path 에 추가한 뒤
df_named = rename_df(df, "new")
df_orig  = rename_df(df_named, "original")
```
입력 파일은 덮어쓰지 않는다. 지원 형식: .csv, .csv.gz, .parquet
