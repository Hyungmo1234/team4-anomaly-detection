@echo off
REM ======================================================================
REM  수집 서버 주소 (Render HTTPS 도메인). 아래 한 줄만 바꾸면 됩니다.
REM  예: set "FLEET_URL=https://team4-smart-collector.onrender.com"
REM  비워 두면 기존처럼 agent_config.json → 환경변수 → 기본값을 씁니다.
REM  끝의 / 는 있어도 됩니다.
if not defined FLEET_URL set "FLEET_URL="
REM ======================================================================
REM 설비 이름과 수집 주소는 --url 인자, 환경변수 FLEET_URL, agent_config.json, 기본값 순서로 정합니다.
cd /d "%~dp0"
set PYTHONUTF8=1
py -3 "%~dp0smart_agent.py" %*
if errorlevel 9009 python "%~dp0smart_agent.py" %*
