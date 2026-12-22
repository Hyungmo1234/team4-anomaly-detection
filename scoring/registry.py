"""제조사별 모델 목록(scoring/models.json)과 디스크 분류(SSD 여부, 제조사)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).with_name("models.json")
MAKER_CSV = ROOT / "experiments" / "undersampling_hgst" / "model_manufacturer.csv"
HEALTH_GROUP = "기타"   # 모델 대상이 아닌 디스크(SSD 등)의 화면 묶음

# 모델명 앞부분으로 제조사를 고른다 (CSV에 없는 모델용). 순서가 중요하다: WDC WUH는 WD.
PREFIXES = (
    ("HGST", "HGST"), ("HUH", "HGST"), ("HUS", "HGST"), ("HMS", "HGST"),
    ("TOSHIBA", "Toshiba"), ("MG0", "Toshiba"), ("MD0", "Toshiba"), ("MQ0", "Toshiba"), ("HDW", "Toshiba"),
    ("WDC", "WD"), ("WD", "WD"), ("WUH", "WD"),
    ("SEAGATE", "Seagate"), ("ST", "Seagate"),
)
CSV_NAMES = {"Western Digital": "WD", "WDC": "WD", "TOSHIBA": "Toshiba"}


@lru_cache(maxsize=1)
def _known_models() -> dict[str, str]:
    if not MAKER_CSV.exists():
        return {}
    with open(MAKER_CSV, encoding="utf-8") as f:
        return {row["model"].strip().upper(): CSV_NAMES.get(row["manufacturer"], row["manufacturer"])
                for row in csv.DictReader(f)}


def maker_of(model: str | None) -> str | None:
    name = (model or "").strip().upper()
    if not name:
        return None
    known = _known_models().get(name)
    if known in ("HGST", "Toshiba", "WD", "Seagate"):
        return known
    for prefix, maker in PREFIXES:
        if name.startswith(prefix):
            return maker
    return None


def is_ssd(record: dict) -> bool:
    if str(record.get("protocol") or "").lower() == "nvme":
        return True
    rotation = record.get("rotation_rate")
    if rotation is not None and not isinstance(rotation, str) and float(rotation) == 0:
        return True
    kind = str(record.get("media_kind") or "").lower()
    return "ssd" in kind or "solid" in kind


@dataclass
class ModelSpec:
    maker: str
    name: str
    features: list[str]
    tier1: float
    tier2: float
    loader: Callable[[], Any]
    weights: list[float] | None = None   # 여러 모델을 섞을 때 비율 (예: [0.9, 0.1]). 없으면 단순 평균
    _model: Any = field(default=None, init=False, repr=False)

    def predict_rows(self, frame: pd.DataFrame) -> list[float]:
        """행마다 확률. 여러 모델(목록)이면 weights 비율로 섞고, 없으면 평균. 로지스틱 회귀 파이프라인은 float64."""
        if self._model is None:
            self._model = self.loader()
        models = self._model if isinstance(self._model, list) else [self._model]
        weights = self.weights or [1.0] * len(models)
        if len(weights) != len(models):
            raise ValueError(f"{self.maker}: 모델 {len(models)}개인데 weights가 {len(weights)}개입니다")
        X = frame[self.features]
        total = None
        for model, w in zip(models, weights):
            dtype = "float64" if type(model).__name__ == "Pipeline" else "float32"
            p = model.predict_proba(X.to_numpy(dtype=dtype))[:, 1] * w
            total = p if total is None else total + p
        return [float(v) for v in total / sum(weights)]

    def predict(self, frame: pd.DataFrame) -> float:
        """마지막 행(오늘)의 확률."""
        return self.predict_rows(frame.iloc[[-1]])[0]


@dataclass
class Registry:
    models: dict[str, ModelSpec]
    pending: dict[str, str]
    health_tier1: float
    health_tier2: float


def _joblib_loader(path: Path) -> Callable[[], Any]:
    def load():
        import joblib

        return joblib.load(path)
    return load


def load_registry(path: Path = CONFIG_PATH) -> Registry:
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    models: dict[str, ModelSpec] = {}
    pending: dict[str, str] = {}
    for maker, cfg in config["makers"].items():
        if cfg.get("status") != "ready":
            pending[maker] = cfg.get("note", "모델 준비 중")
            continue
        model_path, meta_path = ROOT / cfg["model_path"], ROOT / cfg["meta_path"]
        if not model_path.exists() or not meta_path.exists():
            pending[maker] = f"모델 파일 없음 ({cfg['model_path']})"
            continue
        if not 0 <= cfg["tier1"] <= cfg["tier2"] <= 1:
            raise ValueError(f"{maker}: 0 <= tier1 <= tier2 <= 1 이어야 합니다")
        with open(meta_path, encoding="utf-8") as f:
            features = json.load(f)["features"]
        models[maker] = ModelSpec(maker=maker, name=cfg["name"], features=list(features),
                                  tier1=float(cfg["tier1"]), tier2=float(cfg["tier2"]),
                                  loader=_joblib_loader(model_path), weights=cfg.get("weights"))
    health = config["health"]
    return Registry(models=models, pending=pending,
                    health_tier1=float(health["tier1"]), health_tier2=float(health["tier2"]))


