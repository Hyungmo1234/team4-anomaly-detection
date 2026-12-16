"""작업 스케줄러에 넘길 설정 파일과 작업 XML을 만듭니다."""

from __future__ import annotations

import sys
from pathlib import Path

from smart_agent import DEFAULT_FACILITY, DEFAULT_URL, load_agent_config, save_agent_config

TASK_NAME = "HDD-SMART-Agent"


def task_xml(vbs_path: str) -> str:
    safe = (
        str(vbs_path)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>HDD SMART agent. Runs while the user is logged on.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
    </LogonTrigger>
    <TimeTrigger>
      <Repetition>
        <Interval>PT5M</Interval>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
      <StartBoundary>2024-01-01T00:00:00</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <Enabled>true</Enabled>
    <Hidden>true</Hidden>
    <ExecutionTimeLimit>PT10M</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>wscript.exe</Command>
      <Arguments>//B //Nologo &quot;{safe}&quot;</Arguments>
    </Exec>
  </Actions>
</Task>
"""


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "defaults":
        stored = load_agent_config()
        facility = stored.get("facility") or DEFAULT_FACILITY
        url = stored.get("url") or DEFAULT_URL
        print(f"{facility}|{url}")
        return 0
    if len(argv) >= 4 and argv[1] == "save":
        path = save_agent_config(argv[2], argv[3], Path(argv[4]) if len(argv) > 4 else None)
        print(path)
        return 0
    if len(argv) >= 4 and argv[1] == "xml":
        text = task_xml(argv[2])
        target = Path(argv[3])
        target.write_text(text, encoding="utf-16")
        print(target)
        return 0
    print("usage: task_setup.py defaults | save FACILITY URL [path] | xml VBS OUT", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
