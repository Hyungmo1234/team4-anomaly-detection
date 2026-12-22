"""Streamlit Community Cloud 진입점: 실무 관제 대시보드(ops_dashboard/app.py)를 띄운다.

    streamlit run app.py              파일 모드 (ops_dashboard/data, 없으면 샘플 자동 생성)
    streamlit run app.py -- --live    실시간 모드 (수집 서버 DB data/fleet.sqlite)

ops_dashboard 안의 코드는 `from dashboard import ...`로 서로를 부르므로 ops_dashboard 폴더를 import 경로에 넣는다.
예전 여러 페이지 연구용 앱은 legacy_app.py.
"""

import runpy
import sys
from pathlib import Path

OPS_DIR = Path(__file__).resolve().parent / "ops_dashboard"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

runpy.run_path(str(OPS_DIR / "app.py"), run_name="__main__")
