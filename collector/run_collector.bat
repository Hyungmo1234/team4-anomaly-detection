@echo off
REM 중앙 PC에서 수집 서버를 띄웁니다. 방화벽에서 TCP 8000이 열려 있어야 합니다.
cd /d "%~dp0\.."
if "%FLEET_HOST%"=="" set "FLEET_HOST=0.0.0.0"
if "%FLEET_PORT%"=="" set "FLEET_PORT=8000"
py -3 collector\server.py --host %FLEET_HOST% --port %FLEET_PORT%
if errorlevel 9009 python collector\server.py --host %FLEET_HOST% --port %FLEET_PORT%
