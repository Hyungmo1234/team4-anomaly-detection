import numpy as np
import pandas as pd

from src.catalog import default_params, specs_for
from src.supervised import run_supervised
from src.unsupervised import run_anomaly_models


def _toy(n=240):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="min"),
            "s1": rng.normal(size=n),
            "s2": rng.normal(size=n),
            "y": np.zeros(n, dtype=int),
        }
    )
    frame.loc[30:39, "y"] = 1
    frame.loc[frame.index[-20:], "y"] = 1
    frame.loc[30:39, ["s1", "s2"]] += 8
    frame.loc[frame.index[-20:], ["s1", "s2"]] += 8
    return frame


def _small(params):
    params = dict(params)
    for key in ("n_estimators", "max_iter"):
        if key in params:
            params[key] = min(int(params[key]), 12)
    if "max_samples" in params:
        params["max_samples"] = 32
    if "kernel" in params:
        params["kernel"] = "linear"
    if "hidden" in params:
        params["hidden"] = 8
    if "bottleneck" in params:
        params["bottleneck"] = 2
    if "n_neighbors" in params:
        params["n_neighbors"] = min(int(params["n_neighbors"]), 5)
    return params


def test_all_anomaly_models_and_protocol():
    frame = _toy()
    specs, _missing = specs_for("anomaly")
    params = {spec.key: _small(default_params(spec)) for spec in specs}
    batch = run_anomaly_models(
        frame,
        ["s1", "s2"],
        [spec.key for spec in specs],
        params,
        time_col="timestamp",
        label_col="y",
        test_size=0.3,
        fit_on_normal=True,
        rate=0.02,
    )
    times = frame["timestamp"].to_numpy()
    assert times[batch.fit_pos].max() <= times[batch.eval_pos].min()
    assert (batch.y_bin[batch.fit_pos] == 0).all()
    for result in batch.results:
        assert result.error is None, result.error
        assert result.scores is not None
        assert np.isfinite(result.scores).all()
    robust = next(result for result in batch.results if result.key == "robust_z")
    assert robust.metrics["pr_auc"] > 0.5


def test_classification_beats_dummy_and_ridge_fits():
    frame = _toy()
    specs, _missing = specs_for("classification")
    params = {spec.key: _small(default_params(spec)) for spec in specs}
    batch = run_supervised(
        frame,
        ["s1", "s2"],
        "y",
        [spec.key for spec in specs],
        params,
        time_col="timestamp",
        task="classification",
        test_size=0.3,
        class_weight=True,
    )
    times = pd.to_datetime(frame["timestamp"])
    assert times.iloc[batch.train_pos].max() <= times.iloc[batch.test_pos].min()
    for result in batch.results:
        assert result.error is None, f"{result.name}: {result.error}"
    dummy = next(result for result in batch.results if result.key == "dummy")
    forest = next(result for result in batch.results if result.key == "rf")
    assert forest.metrics["f1"] > dummy.metrics["f1"]

    rng = np.random.default_rng(0)
    reg = pd.DataFrame({"s1": rng.normal(size=180), "s2": rng.normal(size=180)})
    reg["y"] = 3 * reg["s1"] + rng.normal(scale=0.1, size=180)
    reg_specs, _missing = specs_for("regression")
    reg_params = {spec.key: _small(default_params(spec)) for spec in reg_specs}
    fitted = run_supervised(
        reg,
        ["s1", "s2"],
        "y",
        ["ridge"],
        reg_params,
        time_col=None,
        task="regression",
        test_size=0.3,
    )
    ridge = fitted.results[0]
    assert ridge.error is None, ridge.error
    assert ridge.metrics["r2"] > 0.5
