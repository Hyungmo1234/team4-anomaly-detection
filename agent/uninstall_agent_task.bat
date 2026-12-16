@echo off
schtasks /Delete /TN HDD-SMART-Agent /F
if errorlevel 1 (
  echo HDD-SMART-Agent 작업을 지우지 못했습니다. 이미 없으면 이 메시지가 나옵니다.
) else (
  echo HDD-SMART-Agent 작업을 지웠습니다. agent_config.json 은 남겨 둡니다.
)
pause
