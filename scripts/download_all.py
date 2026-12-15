"""샘플을 만든다. import만으로는 받지 않는다."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load(name: str):
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    for name in ("make_generic_sample", "download_ai4i", "download_hydraulic", "download_metropt3", "download_backblaze"):
        print(f"=== {name}", flush=True)
        _load(name).main()


if __name__ == "__main__":
    main()
