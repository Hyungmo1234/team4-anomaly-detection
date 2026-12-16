@echo off
REM 중앙 PC에서 수집 서버를 띄웁니다. 방화벽에서 TCP 8000이 열려 있어야 합니다.
REM DB 파일은 FLEET_DB. 비어 있으면 저장소 data\fleet.sqlite 입니다.
cd /d "%~dp0\.."
if "%FLEET_HOST%"=="" set "FLEET_HOST=0.0.0.0"
if "%FLEET_PORT%"=="" set "FLEET_PORT=8000"
if "%FLEET_DB%"=="" set "FLEET_DB=%~dp0..\data\fleet.sqlite"
py -3 collector\server.py --host %FLEET_HOST% --port %FLEET_PORT% --db "%FLEET_DB%"
if errorlevel 9009 python collector\server.py --host %FLEET_HOST% --port %FLEET_PORT% --db "%FLEET_DB%"
