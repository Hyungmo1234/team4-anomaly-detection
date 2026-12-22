# SMART IQR 이상탐지

같은 제조사와 제품 모델의 과거 SMART 분포에서 벗어난 항목을 한글로 표시합니다. 현재 상태를 설명하는 독립 모듈입니다. 고장 확률을 예측하거나 경보를 전송하지 않으며 기존 대시보드를 변경하지 않습니다.

## 저장된 기준 사용

저장소 루트에서 pandas와 numpy가 설치된 환경으로 `SMART_IQR_model.ipynb`를 실행하거나 아래 코드를 사용합니다. HGST.json과 Seagate.json은 2026년 2분기 참조 자료로 만든 모델별 통계입니다. 원본 관측 행이나 시리얼은 포함하지 않습니다.

```python
from smart_iqr import SmartIQR

detector = SmartIQR.load("Seagate.json")
status, detail = detector.predict({
    "date": "2026-09-30",
    "serial_number": "DEMO-01",
    "model": "ST8000NM0055",
    "smart_5_raw": 21,
})
print(status["표시"].iloc[0])  # 재할당 섹터 수 이탈
print(detail[["항목", "측정값", "상한", "이탈량"]])  # 21, 20, 1
```

한 제조사의 dict 한 건 또는 DataFrame을 입력합니다. date, model, serial_number와 지원하는 smart_N_raw 중 하나 이상이 필요합니다. 날짜·모델·시리얼 조합은 유일해야 합니다. 지원 ID는 5, 187, 188, 197, 198, 9, 194, 199, 1, 3, 7, 10, 12, 193, 241, 242입니다. 제조사별 원시값의 단위를 확인하세요.

## 기준을 다시 계산할 때

소규모 자료는 `SmartIQR("Other").fit(reference).save("Other.json")`을 사용합니다. 대용량은 아래 명령으로 분기별 CSV를 6만 행씩 읽습니다. --ref와 --test에는 각각 여러 파일을 순서대로 지정할 수 있습니다. --day를 생략하면 판정 자료의 마지막 날짜를 사용합니다. 기준 기간 뒤의 날짜를 지정하세요.

```sh
python SMART_deviation.py --brand HGST --ref 26_2Q_HGST.csv --test 26_3Q_HGST.csv --day 2026-09-30 --out ../iqr-results
python -m unittest test_smart_iqr
```

- 시리얼을 문자열로 읽고 failure가 있으면 첫 고장일과 이후를 참조 자료에서 제외합니다. 장비마다 하루를 무작위로 선택합니다. 난수 시드는 42이며 파일과 행 순서에 따라 표본이 바뀔 수 있습니다.
- 모델·항목별 유효 표본 100대 이상에서 Q1 − 1.5 × IQR 미만 또는 Q3 + 1.5 × IQR 초과만 이탈입니다. 경계값 자체는 범위 내입니다. IQR이 0이면 기준값과의 차이를 원본 단위로 표시합니다.
- 음수, 결측, 숫자로 해석할 수 없는 값은 미수집으로 간주합니다. 미등록 모델이나 표본 부족 등으로 평가할 항목이 없으면 판단 보류입니다. 범위 내는 평가한 항목에만 해당합니다.
- 백분위는 같은 입력 묶음에서 동일 날짜·모델의 측정값이 2개 이상일 때 계산합니다. 사용자가 장비 일부만 넣으면 그 부분 집합에서 계산됩니다.
- 출력 폴더의 iqr.json은 재사용 기준, bounds.csv는 기준표, status.csv는 장비별 요약, detail.csv는 이탈 항목별 상세입니다. 동일 경로 실행 시 덮어씁니다. 실장비 시리얼이 들어가는 출력은 저장소 외부에 두세요.
