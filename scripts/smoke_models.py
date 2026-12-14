"""기본 모델로 샘플 지표와 MetroPT-3 선행시간을 출력한다."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.catalog import default_params, specs_for
from src.loading import load_dataframe
from src.metrics import lead_times
from src.metro_labels import failure_windows
from src.preprocessing import default_prepare
from src.presets import PRESETS, preset_path, resolve_default_features
from src.supervised import run_supervised
from src.unsupervised import rescore, run_anomaly_models


def _params(family: str) -> dict:
    specs, _missing = specs_for(family)
    return {spec.key: default_params(spec) for spec in specs if spec.default_on}, [spec.key for spec in specs if spec.default_on]


def _print_cls(batch) -> None:
    print(" protocol", batch.protocol)
    for result in batch.results:
        if result.error:
            print(f"  FAIL {result.name}: {result.error}")
            continue
        metrics = result.metrics
        print(
            f"  {result.name} f1={metrics.get('f1')} pr={metrics.get('pr_auc')} "
            f"roc={metrics.get('roc_auc')} acc={metrics.get('accuracy')} "
            f"mae={metrics.get('mae')} rmse={metrics.get('rmse')} r2={metrics.get('r2')} "
            f"sec={result.seconds:.2f} n={result.n_train}"
        )


def _metro() -> None:
    path = preset_path(PRESETS["metropt3"])
    df, note = load_dataframe(path, 0)
    print("METRO", note, "rows", len(df), "min", df["timestamp"].min(), "max", df["timestamp"].max())
    print(" failure", int(df["failure"].sum()), "pre", int(df["pre_failure"].sum()))
    work = default_prepare(df, ["failure", "pre_failure", "timestamp"])
    features = resolve_default_features(PRESETS["metropt3"], work.columns)
    params, keys = _params("anomaly")
    batch = run_anomaly_models(
        work,
        features,
        keys,
        params,
        time_col="timestamp",
        label_col="failure",
        test_size=0.3,
        fit_on_normal=True,
        rate=0.02,
    )
    print(" time_cut", batch.time_cut, batch.protocol, "fit", len(batch.fit_pos), "eval", len(batch.eval_pos))
    clock = work.iloc[batch.row_pos]["timestamp"]
    windows = failure_windows()
    for result in batch.results:
        if result.error:
            print(" FAIL", result.name, result.error)
            continue
        metrics = result.metrics
        print(
            f" ANOMALY {result.name} f1={metrics.get('f1'):.4f} pr={metrics.get('pr_auc'):.4f} "
            f"roc={metrics.get('roc_auc'):.4f} prec={metrics.get('precision'):.4f} rec={metrics.get('recall'):.4f} "
            f"thr={result.threshold:.6g} sec={result.seconds:.2f} nfit={result.n_fit}"
        )
        leads = lead_times(clock, result.scores, result.threshold, windows, 48, 3)
        for row in leads:
            print(
                f"   lead {row['name']} hours={row['lead_hours']} crossed={row['crossed']} "
                f"censored={row['censored']} before={row['mean_before']:.4g} during={row['mean_during']:.4g} {row['note']}"
            )
    best = max((r for r in batch.results if not r.error), key=lambda r: r.metrics.get("pr_auc") or -1)
    for rate in (0.01, 0.05):
        rescore(batch, rate)
        leads = lead_times(clock, best.scores, best.threshold, windows, 48, 3)
        print(f" RESCORE {best.name} rate={rate} f1={best.metrics.get('f1'):.4f} pr={best.metrics.get('pr_auc'):.4f}")
        for row in leads:
            print(f"   {row['name']} hours={row['lead_hours']} crossed={row['crossed']} censored={row['censored']}")

    cls_params, cls_keys = _params("classification")
    supervised = run_supervised(
        work,
        features,
        "pre_failure",
        cls_keys,
        cls_params,
        time_col="timestamp",
        task="classification",
        test_size=0.3,
        class_weight=True,
    )
    print("SUPERVISED pre_failure")
    _print_cls(supervised)


def _quick(preset_id: str, target: str, task: str) -> None:
    preset = PRESETS[preset_id]
    df, _note = load_dataframe(preset_path(preset), 0)
    features = resolve_default_features(preset, [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])])
    features = [c for c in features if c != target and c not in preset.leak_columns]
    params, keys = _params(task)
    print(preset_id, task, target, "rows", len(df), "features", len(features))
    batch = run_supervised(
        df,
        features,
        target,
        keys,
        params,
        time_col=None,
        task=task,
        test_size=0.3,
        class_weight=True,
    )
    _print_cls(batch)


if __name__ == "__main__":
    _metro()
    _quick("hydraulic", "cooler", "classification")
    _quick("ai4i", "Machine failure", "classification")
    _quick("generic", "anomaly_flag", "classification")
    _quick("generic", "predicted_remaining_life", "regression")
