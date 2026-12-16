@echo off
REM 설비 이름과 수집 주소는 agent_config.json, 없으면 환경변수, 그다음 기본값입니다.
cd /d "%~dp0"
set PYTHONUTF8=1
py -3 "%~dp0smart_agent.py" %*
if errorlevel 9009 python "%~dp0smart_agent.py" %*
