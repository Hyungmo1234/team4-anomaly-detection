@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set STREAMLIT_SERVER_HEADLESS=true
set STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
py -3 -m streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
if errorlevel 9009 python -m streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
