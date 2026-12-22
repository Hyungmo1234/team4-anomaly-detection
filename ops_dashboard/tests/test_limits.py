"""컬럼별 임계값 이탈 (scoring/column_limits + dashboard/limits)."""

import json
import sqlite3

import pandas as pd

from dashboard import limits as LM
from scoring import column_limits as CL


def test_hgst_iqr_bounds_count_outside_columns():
    record = {"smart_5_raw": 8, "smart_197_raw": 0, "smart_194_raw": 50, "smart_9_raw": 40000,
              "attributes": [{"id": 12, "raw": 40}]}
    checks = CL.check(record, "HGST")
    by_col = {c.column: c.status for c in checks}
    assert by_col["smart_5_raw"] == CL.OVER          # IQR 상한 0
    assert by_col["smart_194_raw"] == CL.OVER        # 44.5 초과
    assert by_col["smart_12_raw"] == CL.OVER         # attributes에서 찾은 값
    assert by_col["smart_9_raw"] == CL.INSIDE
    assert by_col["smart_241_raw"] == "미수집"         # 값이 없으면 이탈로 세지 않는다
    s = CL.summary(checks)
    assert s["outside_n"] == 3
    assert "재할당 섹터(5)" in s["outside_cols"] and len(json.loads(s["limits_json"])) == 14


def test_other_makers_and_nvme_use_common_rules():
    assert CL.summary(CL.check({"smart_197_raw": 4, "smart_194_raw": 40}, "WD"))["outside_n"] == 1
    assert CL.summary(CL.check({"smart_194_raw": 56}, "Seagate"))["outside_n"] == 1
    nvme = CL.summary(CL.check({"protocol": "nvme", "nvme_media_errors": 2, "nvme_temperature": 40}, "기타"))
    assert nvme["outside_n"] == 1 and nvme["outside_cols"] == "미디어 오류"


def test_add_limits_computes_locally_and_keeps_server_values():
    frame = pd.DataFrame({
        "manufacturer": ["HGST", "WD", "WD"],
        "smart_5_raw": [3, 0, 0], "smart_197_raw": [2, 0, 5], "smart_194_raw": [30, 30, 30],
        "outside_n": [None, None, 7], "outside_cols": [None, None, "서버 값"],
        "limits_json": [None, None, "[]"],
    })
    out = LM.add_limits(frame)
    assert out["outside_n"].tolist() == [2, 0, 7]
    assert out.loc[0, "outside_cols"] == "재할당 섹터(5) · 대기 섹터(197)"
    assert frame["outside_n"].isna().sum() == 2       # 원본은 그대로
    assert LM.label(3) == "SMART 3개 이탈" and LM.label(0) == "범위 내"


def test_detail_table_puts_outside_rows_first():
    row = pd.Series({"manufacturer": "WD", "smart_5_raw": 0, "smart_197_raw": 9, "smart_194_raw": 40})
    table = LM.detail_table(LM.row_checks_json(row))
    assert table.iloc[0]["판정"] == CL.OVER and table.iloc[0]["항목"] == "대기 섹터(197)"
    assert set(table.columns) == {"항목", "현재 값", "하한", "상한", "판정"}


def test_collector_stores_outside_columns(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from collector import live_scores
    conn = sqlite3.connect(tmp_path / "f.sqlite")
    conn.execute("CREATE TABLE scores (device_id TEXT, day TEXT, received_at TEXT, PRIMARY KEY (device_id, day))")
    live_scores.init_scores(conn)   # 예전 DB에 칸 추가
    cols = {r[1] for r in conn.execute("PRAGMA table_info(scores)")}
    assert {"outside_n", "outside_cols", "limits_json"} <= cols


def test_detail_table_shows_zero_for_missing_values():
    row = pd.Series({"manufacturer": "WD", "smart_197_raw": 3})   # 하한 없음, 5번 등은 미수집
    table = LM.detail_table(LM.row_checks_json(row))
    assert not table[["현재 값", "하한", "상한"]].isna().any().any()
    assert (table["하한"] == 0).all()
    assert table.loc[table["항목"] == "재할당 섹터(5)", "현재 값"].item() == 0
