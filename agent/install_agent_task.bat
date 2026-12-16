@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set "PY=py -3"
%PY% -c "import sys" >nul 2>&1
if errorlevel 1 set "PY=python"
set "LINE="
for /f "usebackq delims=" %%L in (`%PY% "%~dp0task_setup.py" defaults`) do set "LINE=%%L"
for /f "tokens=1,* delims=|" %%A in ("%LINE%") do (
  set "DEF_FACILITY=%%A"
  set "DEF_URL=%%B"
)
echo 로그인된 동안 5분마다 창 없이 SMART를 보냅니다. 관리자 권한은 필요 없습니다.
echo 엔터만 누르면 대괄호 안 값을 씁니다.
set /p "FACILITY=설비 이름 [%DEF_FACILITY%]: "
if "%FACILITY%"=="" set "FACILITY=%DEF_FACILITY%"
set /p "FLEET_URL=수집 서버 [%DEF_URL%]: "
if "%FLEET_URL%"=="" set "FLEET_URL=%DEF_URL%"
%PY% "%~dp0task_setup.py" save "%FACILITY%" "%FLEET_URL%"
if errorlevel 1 goto fail
set "XML=%TEMP%\hdd-smart-agent-task.xml"
%PY% "%~dp0task_setup.py" xml "%~dp0run_agent_hidden.vbs" "%XML%"
if errorlevel 1 goto fail
schtasks /Create /TN HDD-SMART-Agent /XML "%XML%" /F
if errorlevel 1 goto fail
schtasks /Run /TN HDD-SMART-Agent
echo.
echo 등록했습니다. 로그온할 때와 그 뒤로 5분마다 숨어서 실행합니다.
echo 설정 파일: %~dp0agent_config.json
echo 로그: %USERPROFILE%\.hdd-smart-agent\agent.log
pause
exit /b 0
:fail
echo 작업 등록에 실패했습니다. 이 사용자로 로그인한 상태에서 다시 실행하세요.
pause
exit /b 1
