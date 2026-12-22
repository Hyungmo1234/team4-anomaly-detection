"""Portable checkpoint and preprocessing for the WD XGBoost + HistGB ensemble."""

import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.pipeline import Pipeline


class WDFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, feature_names, smart_medians, delta_cols, sector_cols, forest):
        self.feature_names = feature_names
        self.smart_medians = smart_medians
        self.delta_cols = delta_cols
        self.sector_cols = sector_cols
        self.forest = forest

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y=None):
        raise RuntimeError("This checkpoint contains fitted components for inference.")

    def _from_history(self, history):
        columns = list(self.smart_medians)
        values = history[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        medians = np.asarray([self.smart_medians[col] for col in columns], dtype=np.float32)
        values = np.where(np.isnan(values), medians, values)
        dates = pd.to_datetime(history["date"].astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
        serials = history["serial_number"]
        if dates.isna().any() or serials.isna().any() or serials.astype(str).str.strip().eq("").any():
            raise ValueError("Raw SMART rows require a valid date and serial_number.")
        days = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
        ids = serials.astype(str).to_numpy()
        order = np.lexsort((days, ids))
        sorted_days, sorted_ids = days[order], ids[order]
        matrix = np.zeros((len(history), len(self.feature_names)), dtype=np.float32)
        positions = {name: i for i, name in enumerate(self.feature_names)}
        for i, column in enumerate(columns):
            matrix[:, positions[column]] = values[:, i]

        for lag, max_days in ((7, 10), (14, 18)):
            valid = (sorted_ids[lag:] == sorted_ids[:-lag]) & (sorted_days[lag:] - sorted_days[:-lag] <= max_days)
            any_increase = np.zeros(len(history), dtype=bool)
            for column in self.delta_cols:
                sorted_values = matrix[order, positions[column]]
                change = np.zeros(len(history), dtype=np.float32)
                change[lag:] = np.where(valid, sorted_values[lag:] - sorted_values[:-lag], 0.0)
                matrix[order, positions[f"{column}_d{lag}"]] = change
                if column in self.sector_cols:
                    increased = change > 0
                    any_increase |= increased
                    if lag == 7:
                        matrix[order, positions[f"{column}_pos7"]] = increased
            matrix[order, positions[f"any_sector_inc_{lag}d"]] = any_increase
        return matrix

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            if {"date", "serial_number"}.issubset(X.columns):
                features = self._from_history(X)
            else:
                features = X[list(self.feature_names)].to_numpy(dtype=np.float32, copy=True)
        else:
            features = np.array(X, dtype=np.float32, copy=True)
        if features.ndim != 2 or features.shape[1] != len(self.feature_names):
            raise ValueError("Prepared rows must follow the features list in the metadata JSON.")
        for index, name in enumerate(self.feature_names):
            if name in self.smart_medians:
                column = features[:, index]
                column[np.isnan(column)] = self.smart_medians[name]
        score_index = self.feature_names.index("iforest_anomaly_score")
        features[:, score_index] = -self.forest.score_samples(features[:, :score_index])
        return features


class WDProbabilityEnsemble(ClassifierMixin, BaseEstimator):
    classes_ = np.array([0, 1])

    def __init__(self, booster, hist):
        self.booster = booster
        self.hist = hist

    def __sklearn_is_fitted__(self):
        return True

    def fit(self, X, y=None):
        raise RuntimeError("This checkpoint contains fitted components for inference.")

    def predict_proba(self, X):
        xgb_positive = self.booster.predict(xgb.DMatrix(X)).astype(np.float32)
        hist_positive = self.hist.predict_proba(X)[:, 1].astype(np.float32)
        positive = 0.5 * xgb_positive + 0.5 * hist_positive
        return np.column_stack((1.0 - positive, positive))


def save_wd_checkpoint(directory, *, forest, booster, hist, feature_names, smart_medians,
                       delta_cols, sector_cols, q2_thresholds):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / "q3_final_models.joblib"
    meta_path = model_path.with_suffix(".json")
    warning, danger = float(q2_thresholds[0.85]), float(q2_thresholds[0.70])
    if not 0 <= warning <= danger <= 1:
        raise ValueError("Expected ordered Q2 warning and danger thresholds in [0, 1].")
    processor = WDFeatures(list(feature_names), dict(smart_medians), list(delta_cols), list(sector_cols), forest)
    model = Pipeline([("preprocessing", processor), ("ensemble", WDProbabilityEnsemble(booster, hist))])
    metadata = {
        "model": "Ens_A3_Prob2(XGB+HGB)",
        "features": list(feature_names),
        "raw_features": ["date", "serial_number", *smart_medians],
        "train_period": {"start": "2025-04-01", "end": "2026-06-30"},
        "validation_period": {"start": "2026-04-01", "end": "2026-06-30"},
        "test_period": {"start": "2026-07-01", "end": "2026-09-30"},
        "weights": {"xgboost": 0.5, "hist_gradient_boosting": 0.5},
        "thresholds": {"warning": warning, "danger": danger},
        "threshold_validation_target_recall": {"warning": 0.85, "danger": 0.70},
        "positive_class": 1,
        "target": "Observation 1–30 days before the first recorded HDD failure",
        "python_module": "wd_model_artifacts",
        "library_versions": {
            "python": platform.python_version(), "joblib": joblib.__version__,
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__,
        },
    }
    joblib.dump(model, model_path, compress=3)
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return model_path, meta_path


def load_wd_evaluation(model_path):
    """Expose the frozen estimators and warning threshold to the existing Q3 evaluators."""
    model_path = Path(model_path)
    model = joblib.load(model_path)
    if isinstance(model, dict):
        return model  # Older bundles created by the synthetic notebook.
    metadata = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    processor, ensemble = model.named_steps["preprocessing"], model.named_steps["ensemble"]
    if processor.feature_names != metadata["features"]:
        raise ValueError("The model and JSON feature lists do not match.")
    return {"forest": processor.forest, "booster": ensemble.booster, "hist": ensemble.hist,
            "feature_names": processor.feature_names, "threshold": metadata["thresholds"]["warning"]}
