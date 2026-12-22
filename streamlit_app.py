"""이전 실행 경로. 화면은 app.py(실무 관제 대시보드)와 같다."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().with_name("app.py")), run_name="__main__")
