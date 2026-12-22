"""다섯 페이지가 열리고, 기본 데이터는 Backblaze 10만 행인지 확인한다."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest


def report(at: AppTest, name: str) -> bool:
    print(f"== {name}", flush=True)
    if at.exception:
        print("EXC", at.exception, flush=True)
        return False
    titles = [item.value for item in at.title]
    errors = [item.value for item in at.error]
    print(" titles", titles, "errors", errors, flush=True)
    return not errors


def goto(at: AppTest, url: str) -> AppTest:
    for page_hash, info in at._registered_pages.items():
        if info.get("url_pathname") == url or (url == "overview" and info.get("page_name") == "SMART 데이터 개요"):
            at._page_hash = page_hash
            return at.run()
    raise RuntimeError(f"페이지 없음: {url}")


def main() -> None:
    at = AppTest.from_file(str(ROOT / "legacy_app.py"), default_timeout=180).run()
    ok = report(at, "hdd overview")
    titles = [item.value for item in at.title]
    assert titles and titles[0] == "SMART 데이터 개요", titles
    captions = [item.value for item in at.caption]
    assert any("Backblaze HDD" in text and "행" in text for text in captions), captions
    for url in ("preprocess", "anomaly", "supervised", "summary"):
        at = goto(at, url)
        ok = report(at, f"hdd {url}") and ok

    at = goto(at, "overview")
    at.sidebar.selectbox[0].set_value("합성 IoT 예시")
    for button in at.sidebar.button:
        if button.label == "불러오기":
            at = button.click().run()
            break
    ok = report(at, "generic before train") and ok
    at = goto(at, "anomaly")
    clicked = False
    for button in at.button:
        if button.label == "이상탐지 학습":
            at = button.click().run()
            clicked = True
            break
    print(" anomaly clicked", clicked, flush=True)
    ok = report(at, "generic anomaly trained") and ok
    at = goto(at, "supervised")
    for button in at.button:
        if button.label == "지도학습 실행":
            at = button.click().run()
            break
    ok = report(at, "generic supervised trained") and ok
    at = goto(at, "summary")
    ok = report(at, "summary after train") and ok

    for dataset in ("유압 시스템 상태", "AI4I 2020 예지보전", "MetroPT-3 공기압축기", "Backblaze HDD (Toshiba, 2024 Q3)"):
        at = goto(at, "overview")
        if dataset.startswith("Backblaze"):
            at.sidebar.number_input[0].set_value(40000)
        at.sidebar.selectbox[0].set_value(dataset)
        for button in at.sidebar.button:
            if button.label == "불러오기":
                at = button.click().run()
                break
        ok = report(at, f"{dataset} overview") and ok
        at = goto(at, "anomaly")
        ok = report(at, f"{dataset} anomaly") and ok
        at = goto(at, "supervised")
        ok = report(at, f"{dataset} supervised") and ok
    if not ok:
        raise SystemExit(1)
    print("APP_OK", flush=True)


if __name__ == "__main__":
    main()
