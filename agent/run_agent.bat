@echo off
REM 시설 PC에서 5분마다 SMART를 중앙 PC로 보냅니다.
REM 설비 이름은 FACILITY, 서버는 FLEET_URL 로 바꿀 수 있습니다.
cd /d "%~dp0"
if "%FLEET_URL%"=="" set "FLEET_URL=http://192.168.50.162:8000"
if "%FACILITY%"=="" set "FACILITY=미지정"
py -3 "%~dp0smart_agent.py" --url "%FLEET_URL%" --facility "%FACILITY%" %*
if errorlevel 9009 python "%~dp0smart_agent.py" --url "%FLEET_URL%" --facility "%FACILITY%" %*
