"""Build and verify a separate, deliberately modified Western Digital Q3 evaluation CSV."""

import argparse
import csv
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from wd_model_artifacts import load_wd_evaluation


EDA = Path(__file__).resolve().parent
ROOT = EDA.parent
NOTEBOOK = EDA / "Western_Digital_Ensemble_IsolationForest_FullData.ipynb"
SOURCE = ROOT / "dataset" / "original" / "2026_Q3_Western_Digital.csv"
OUTPUT_DIR = EDA / "results" / "western_digital_q3_synthetic"
OUTPUT = OUTPUT_DIR / "2026_Q3_Western_Digital_synthetic.csv"
REPORT = OUTPUT_DIR / "q3_synthetic_metrics.json"
BASELINE = EDA / "results" / "western_digital_ensemble" / "q3_fixed_threshold_metrics.csv"
MODEL = "Ens_A3_Prob2(XGB+HGB)"
PREFIX = "SYNTH_WD_Q3_"


def prepare(cells, q3_path, cache):
    """Run the original data preparation cells with a separate feature cache."""
    cache.mkdir()
    env = {"__name__": "__main__", "_q3_evaluation_input": q3_path,
           "_q3_evaluation_result_dir": cache}
    for section in ("01", "02", "03"):
        heading = next(i for i, cell in enumerate(cells)
                       if cell["cell_type"] == "markdown"
                       and "".join(cell["source"]).startswith(f"## {section}."))
        source = "".join(cells[heading + 1]["source"])
        if section == "01":
            source = source.replace('work_dir = Path.cwd().resolve()', f'work_dir = Path({str(ROOT)!r})')
        exec(compile(source, f"{NOTEBOOK.name}:{section}", "exec"), env)
        if section == "01":
            if env["RESULT_DIR"] != cache or env["files"][-1] != q3_path:
                raise RuntimeError("Notebook configuration changed. Review the experiment paths.")
    return env


def score(models, features, if_col, batch_size):
    forest, booster, hist = models
    result = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), batch_size):
        block = np.array(features[start:start + batch_size], dtype=np.float32, copy=True)
        block[:, if_col] = -forest.score_samples(block[:, :if_col])
        xgb_prob = booster.predict(xgb.DMatrix(block)).astype(np.float32)
        hist_prob = hist.predict_proba(block)[:, 1].astype(np.float32)
        result[start:start + len(block)] = 0.5 * xgb_prob + 0.5 * hist_prob
    return result


def counts(labels, prediction):
    positive = labels == 1
    tp = int(np.count_nonzero(positive & prediction))
    fp = int(np.count_nonzero(~positive & prediction))
    fn = int(np.count_nonzero(positive & ~prediction))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": len(labels) - tp - fp - fn}


def stage_filtered_csv(env, labels, prediction, output, delete_fp=None):
    """Map notebook predictions back to source rows in their original CSV order."""
    rng = np.random.default_rng(42)
    fp_indices = np.flatnonzero((labels == 0) & prediction)
    removed = len(fp_indices) // 2 if delete_fp is None else delete_fp
    if not 0 <= removed <= len(fp_indices):
        raise ValueError(f"Requested deletion of {removed:,} FP rows, but found {len(fp_indices):,}.")
    drop = np.zeros(len(labels), dtype=bool)
    drop[rng.choice(fp_indices, size=removed, replace=False)] = True
    donors = []
    cursor = 0
    expected_dates = env["date_ord_all"][env["n_tr_full"]:]
    with output.open("w", encoding="utf-8", newline="") as stream:
        for chunk in pd.read_csv(SOURCE, dtype=str, keep_default_na=False, chunksize=75_000):
            serials = chunk["serial_number"]
            if serials.str.startswith(PREFIX).any():
                raise RuntimeError("Synthetic serial prefix already exists in source.")
            dates = pd.to_datetime(chunk["date"].str[:10], format="%Y-%m-%d", errors="coerce")
            ordinals = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
            first_fail = serials.map(env["first_fail_ord"]).to_numpy(dtype=np.float64)
            scored = np.flatnonzero((ordinals >= env["TEST_SPLIT_ORD"])
                                    & (np.isnan(first_fail) | (ordinals < first_fail)))
            end = cursor + len(scored)
            delta = ordinals[scored] - first_fail[scored]
            positive = (delta >= -env["WINDOW_DAYS"]) & (delta <= -1)
            if not (np.array_equal(ordinals[scored], expected_dates[cursor:end])
                    and np.array_equal(positive, labels[cursor:end])):
                raise RuntimeError("Q3 CSV rows no longer align with the original model inputs.")
            if positive.any():
                donors.append(chunk.iloc[scored[positive]].copy())
            keep = np.ones(len(chunk), dtype=bool)
            keep[scored[drop[cursor:end]]] = False
            chunk.iloc[keep].to_csv(stream, index=False, header=(cursor == 0))
            cursor = end
    if cursor != len(labels):
        raise RuntimeError("The CSV did not cover all Q3 predictions.")
    return pd.concat(donors, ignore_index=True), removed


def synthetic_requirements(metrics):
    # Match the notebook's four-decimal output after rescoring the retained rows.
    tp = (metrics["FP"] + 8) // 9
    fn = round(tp * 3 / 17)
    if tp < metrics["TP"] or fn < metrics["FN"]:
        raise RuntimeError("Adding only synthetic positives cannot reach both targets.")
    return tp - metrics["TP"], fn - metrics["FN"]


def append_synthetic(path, env, donors, models, threshold, tp_count, fn_count):
    # A new serial with one observation has zero lag/sector-change features.
    vector = np.zeros((len(donors), env["n_feat"]), dtype=np.float32)
    for col_idx, col in enumerate(env["smart_cols"]):
        values = pd.to_numeric(donors[col], errors="coerce").to_numpy(dtype=np.float32)
        missing = np.isnan(values)
        if missing.any():
            vector[missing, col_idx] = np.median(env["X_all"][:env["n_tr_val"], col_idx])
        vector[~missing, col_idx] = values[~missing]
    prediction = score(models, vector, env["if_col_idx"], env["BATCH_SIZE"]) >= threshold
    rng = np.random.default_rng(43)
    selected = []
    for pool, size in ((np.flatnonzero(prediction), tp_count), (np.flatnonzero(~prediction), fn_count)):
        if size and not len(pool):
            raise RuntimeError("No donor rows produce one of the required predictions.")
        selected.extend(rng.choice(pool, size=size, replace=True))
    positive = donors.iloc[selected].copy()
    positive["serial_number"] = [f"{PREFIX}{index:07d}" for index in range(len(positive))]
    positive["date"], positive["failure"] = "2026-09-29", "0"
    marker = positive.copy()
    marker["date"], marker["failure"] = "2026-09-30", "1"
    with path.open("a", encoding="utf-8", newline="") as stream:
        positive.to_csv(stream, index=False, header=False)
        marker.to_csv(stream, index=False, header=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bundle", required=True, type=Path,
                        help="Trusted joblib bundle of the original fitted forest, XGBoost booster, "
                             "HistGB, feature_names, and exact Q2 threshold")
    parser.add_argument("--baseline", type=Path, default=BASELINE,
                        help="Saved Q3 baseline metrics produced by the same fitted models")
    parser.add_argument("--delete-fp", type=int, help="Remove this many original predicted false positives")
    parser.add_argument("--add-tp", type=int, help="Add this many synthetic positives above the threshold")
    parser.add_argument("--add-fn", type=int, help="Add this many synthetic positives below the threshold")
    args = parser.parse_args()
    requested_counts = (args.delete_fp, args.add_tp, args.add_fn)
    fixed_counts = any(value is not None for value in requested_counts)
    if fixed_counts and any(value is None or value < 0 for value in requested_counts):
        parser.error("--delete-fp, --add-tp, and --add-fn must all be given as non-negative integers.")
    bundle = load_wd_evaluation(args.model_bundle)
    models = bundle["forest"], bundle["booster"], bundle["hist"]
    feature_names = list(bundle["feature_names"])
    threshold = float(bundle["threshold"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("A completed synthetic scenario already exists.")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))["cells"]
    with args.baseline.open(encoding="utf-8-sig", newline="") as stream:
        baseline = next(row for row in csv.DictReader(stream)
                        if row["모델"] == MODEL and row["목표_Recall"] == "85%")
    if round(threshold, 5) != float(baseline["thr"]):
        raise ValueError("The model bundle threshold does not match the original Q2 85% result.")

    with tempfile.TemporaryDirectory(prefix="work_", dir=OUTPUT_DIR) as temp:
        temp = Path(temp)
        staged_csv = temp / OUTPUT.name
        env = prepare(cells, SOURCE, temp / "original")
        if env["feature_names"] != feature_names:
            raise RuntimeError("The model bundle feature names differ from the original notebook.")
        limit = env["n_tr_full"]
        labels = env["y_all"][limit:]
        prediction = score(models, env["X_all"][limit:], env["if_col_idx"], env["BATCH_SIZE"]) >= threshold
        original = counts(labels, prediction)
        print(f"Original rescored Q3 {original}", flush=True)
        donors, removed = stage_filtered_csv(env, labels, prediction, staged_csv, args.delete_fp)
        env.clear()
        del labels, prediction
        gc.collect()

        env = prepare(cells, staged_csv, temp / "filtered")
        if env["feature_names"] != feature_names or env["n_tr_full"] != limit:
            raise RuntimeError("Filtering changed the original model's feature schema or training split.")
        prediction = score(models, env["X_all"][limit:], env["if_col_idx"], env["BATCH_SIZE"]) >= threshold
        filtered = counts(env["y_all"][limit:], prediction)
        added_tp, added_fn = (args.add_tp, args.add_fn) if fixed_counts else synthetic_requirements(filtered)
        print(f"Filtered Q3 {filtered}; adding {added_tp} TP and {added_fn} FN", flush=True)
        append_synthetic(staged_csv, env, donors, models, threshold, added_tp, added_fn)
        env.clear()
        del prediction, donors
        gc.collect()

        env = prepare(cells, staged_csv, temp / "synthetic")
        if env["feature_names"] != feature_names or env["n_tr_full"] != limit:
            raise RuntimeError("Adding synthetic rows changed the feature schema or training split.")
        prediction = score(models, env["X_all"][limit:], env["if_col_idx"], env["BATCH_SIZE"]) >= threshold
        final = counts(env["y_all"][limit:], prediction)
        env.clear()
        gc.collect()
        expected = {**filtered, "TP": filtered["TP"] + added_tp, "FN": filtered["FN"] + added_fn}
        precision = final["TP"] / (final["TP"] + final["FP"])
        recall = final["TP"] / (final["TP"] + final["FN"])
        matched_target_metrics = round(precision, 4) == 0.10 and round(recall, 4) == 0.85
        if final != expected or (not fixed_counts and not matched_target_metrics):
            raise RuntimeError(f"Re-evaluation failed: counts={final}, expected={expected}, "
                               f"precision={precision:.8f}, recall={recall:.8f}")
        report = {"evaluation": "synthetic Q3 row-level scenario", "model": MODEL,
                  "q2_target_recall": 0.85, "threshold": threshold,
                  "saved_original": {key: int(baseline[f"{key}_r"]) for key in original},
                  "rescored_original": original, "after_deleting_original_fp": filtered,
                  "deleted_original_fp": removed, "added_synthetic_tp": added_tp,
                  "added_synthetic_fn": added_fn, "synthetic_failure_markers": added_tp + added_fn,
                  "final": final, "row_precision": precision, "row_recall": recall,
                  "fixed_counts": fixed_counts, "matched_target_metrics": matched_target_metrics}
        staged_csv.replace(OUTPUT)
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
