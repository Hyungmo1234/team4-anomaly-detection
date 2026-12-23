"""Tune case A on its existing HDD-disjoint training and validation split."""

import argparse
from contextlib import contextmanager
from itertools import product
import json
from math import prod
from pathlib import Path
from runpy import run_path
import sys
from time import monotonic

from joblib import dump, load
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve


EDA = Path(__file__).resolve().parent
GENERATED = EDA.parent / "data" / "generated"
SEARCH_SPACE = {
    "max_features": (0.25, 0.5, 0.75, 1.0),
    "min_samples_leaf": (16, 32, 64, 128, 160, 224),
    "min_samples_split_factor": (2, 3, 4),
    "n_estimators": (16, 32, 48, 64),
}
INITIAL_TRIALS = (
    dict(max_features=0.25, min_samples_leaf=128, min_samples_split_factor=2, n_estimators=32),
    dict(max_features=1.0, min_samples_leaf=128, min_samples_split_factor=2, n_estimators=32),
    dict(max_features=0.5, min_samples_leaf=32, min_samples_split_factor=3, n_estimators=48),
)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def study_lock(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def trial_parameters(trial):
    params = {name: trial.suggest_categorical(name, values) for name, values in SEARCH_SPACE.items()}
    split_factor = params.pop("min_samples_split_factor")
    return dict(params, max_depth=None, criterion="entropy",
                min_samples_split=split_factor * params["min_samples_leaf"])


def training_arrays(baseline, batches, width, max_nonzero, counts):
    X, y = baseline["materialize"](batches(0), int(counts[0].sum()), width, max_nonzero)
    weights = np.where(y == 1, np.sqrt(counts[0, 0] / counts[0, 1]), 1).astype("float32")
    return X.tocsc(), y, weights


def fit_forest(params, jobs, seed, X_train, y_train, weights):
    model = RandomForestClassifier(**params, n_jobs=jobs, random_state=seed, bootstrap=False, verbose=2)
    model.fit(X_train, y_train, sample_weight=weights)
    model.set_params(verbose=0)
    return model


def model_path(root, trial_number):
    return root / f"trial_{trial_number}_forest.joblib"


def evaluate_best(best, baseline, cache, meta, root, jobs, seed):
    params = best.user_attrs["forest_parameters"]
    saved = root / "best_test_metrics.json"
    if saved.is_file():
        previous = json.loads(saved.read_text(encoding="utf-8"))
        if previous["trial"] == best.number and previous["parameters"] == params:
            print(json.dumps(previous, ensure_ascii=False, indent=2), flush=True)
            return

    batches, width, max_nonzero, counts = baseline["case_data"](cache, meta, "A")
    checkpoint = model_path(root, best.number)
    if checkpoint.is_file():
        model = load(checkpoint)
    else:
        # Recover only if the model checkpoint is unavailable.
        X, y, weights = training_arrays(baseline, batches, width, max_nonzero, counts)
        model = fit_forest(params, jobs, seed, X, y, weights)
        del X, y, weights
    print(f"최고 설정 Trial {best.number}의 검증 임계값 및 테스트 점수 계산", flush=True)
    valid, valid_y = baseline["predict_batches"](batches(1), lambda X: model.predict_proba(X)[:, 1])
    test, test_y = baseline["predict_batches"](batches(2), lambda X: model.predict_proba(X)[:, 1])
    best_f1 = baseline["metrics_at_validation_threshold"](
        dict(valid=valid, valid_y=valid_y, test=test, test_y=test_y),
    )
    precision, recall, threshold = precision_recall_curve(valid_y, valid, drop_intermediate=True)
    candidates = np.flatnonzero(recall[:-1] >= 0.69)
    chosen = candidates[precision[candidates].argmax()]
    flag = test >= threshold[chosen]
    tp = int(np.count_nonzero(flag & (test_y == 1)))
    recall_target = {"Threshold": float(threshold[chosen]), "Validation recall": float(recall[chosen]),
                     "Test precision": tp / max(int(flag.sum()), 1), "Test recall": tp / int(test_y.sum()),
                     "TP": tp, "FP": int(flag.sum()) - tp}
    summary = {"trial": best.number, "parameters": params, "validation_ap": best.value,
               "test_at_validation_max_f1": best_f1, "test_at_validation_recall_69_pct": recall_target}
    save_json(saved, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def optimize_study(optuna, storage, baseline, cache, meta, root, args):
    study = optuna.create_study(study_name="western_digital_case_a_rf_entropy_holdout", direction="maximize",
                                load_if_exists=True, storage=storage)
    study.sampler = optuna.samplers.TPESampler(seed=args.seed + len(study.trials), n_startup_trials=len(INITIAL_TRIALS))
    states = optuna.trial.TrialState
    completed = {tuple(trial.params[name] for name in SEARCH_SPACE)
                 for trial in study.get_trials(deepcopy=False, states=(states.COMPLETE,))}

    def objective(trial):
        params = trial_parameters(trial)
        key = tuple(trial.params[name] for name in SEARCH_SPACE)
        if key in completed:
            raise optuna.TrialPruned("완료된 파라미터 조합")
        trial.set_user_attr("forest_parameters", params)
        start = monotonic()
        print(f"Trial {trial.number} | {params}", flush=True)
        model = fit_forest(params, args.jobs, args.seed, X_train, y_train, weights)
        score = float(average_precision_score(y_valid, model.predict_proba(X_valid)[:, 1]))
        if not completed or score >= study.best_value:
            checkpoint = model_path(root, trial.number)
            temporary = checkpoint.with_suffix(".tmp")
            try:
                dump(model, temporary, compress=1)
                temporary.replace(checkpoint)
            finally:
                temporary.unlink(missing_ok=True)
        trial.set_user_attr("seconds", monotonic() - start)
        return score

    def record(study, trial):
        if trial.state == states.COMPLETE:
            completed.add(tuple(trial.params[name] for name in SEARCH_SPACE))
            winner = model_path(root, study.best_trial.number)
            if winner.is_file():
                for previous in root.glob("trial_*_forest.joblib"):
                    if previous != winner:
                        previous.unlink()
        destination = root / "trials.csv"
        temporary = destination.with_suffix(".tmp")
        study.trials_dataframe().to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(destination)
        if completed:
            print(f"완료 {len(completed)}/{args.trials} | 최신 Trial {trial.number} | 최고 검증 AP {study.best_value:.6f}",
                  flush=True)

    if len(completed) < args.trials:
        for interrupted in study.get_trials(deepcopy=False, states=(states.RUNNING,)):
            study.tell(interrupted.number, state=states.FAIL)
            if interrupted.params:
                study.enqueue_trial(interrupted.params)
        if not study.trials:
            for params in INITIAL_TRIALS:
                study.enqueue_trial(params)
        batches, width, max_nonzero, counts = baseline["case_data"](cache, meta, "A")
        print(f"학습 음성·양성 {counts[0].tolist()} | 검증 음성·양성 {counts[1].tolist()}", flush=True)
        X_train, y_train, weights = training_arrays(baseline, batches, width, max_nonzero, counts)
        X_valid, y_valid = baseline["materialize"](batches(1), int(counts[1].sum()), width, max_nonzero)
        while len(completed) < args.trials:
            before = len(completed)
            study.optimize(objective, n_trials=args.trials - before, n_jobs=1, callbacks=[record])
            if len(completed) == before:
                unused = next(key for key in product(*SEARCH_SPACE.values()) if key not in completed)
                study.enqueue_trial(dict(zip(SEARCH_SPACE, unused)))

    best = study.best_trial
    params = best.user_attrs["forest_parameters"]
    print(f"최고 Trial {best.number} | 검증 AP {best.value:.6f} | {params}", flush=True)
    save_json(root / "best_validation.json", {"trial": best.number, "parameters": params, "ap": best.value})
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=9, help="Total successful Optuna trials")
    parser.add_argument("--jobs", type=int, default=6, help="Threads per Random Forest")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.trials <= prod(map(len, SEARCH_SPACE.values())) or args.jobs < 1:
        parser.error("--trials must fit the search space and --jobs must be positive")

    sys.path.insert(0, str(GENERATED / "wd_optuna_deps"))
    import optuna

    baseline = run_path(str(EDA / "train_western_digital_abcd.py"))
    timeline = run_path(str(EDA / "plot_western_digital_model_timelines.py"))
    notebook = json.loads((EDA / "western_digital_baselines.ipynb").read_bytes())
    loader = next(cell for cell in notebook["cells"] if cell["id"] == "read-full-csv")
    reader = {"pd": pd, "np": np}
    exec(compile("".join(loader["source"]), str(EDA / "western_digital_baselines.ipynb"), "exec"), reader)
    inputs = [EDA.parent / "dataset" / f"{period}_Western_Digital_preprocessed_renamed_columns_removed.csv"
              for period in ("2025_Q2-Q4", "2026_Q1-Q3")]
    output = GENERATED / "western_digital_abcd"
    cache, meta = baseline["prepare"](inputs, output, reader["collect_drive_dates"], reader["read_daily_batches"],
                                      timeline, args.seed)
    root = cache / "rf_optuna" / "depth_none_entropy_holdout"
    root.mkdir(parents=True, exist_ok=True)
    print(f"Optuna 결과 경로 {root}", flush=True)
    with study_lock(root / "running.lock"):
        storage = optuna.storages.RDBStorage(f"sqlite:///{(root / 'study.sqlite3').as_posix()}")
        try:
            best = optimize_study(optuna, storage, baseline, cache, meta, root, args)
        finally:
            storage.remove_session()
            storage.engine.dispose()
        evaluate_best(best, baseline, cache, meta, root, args.jobs, args.seed)


if __name__ == "__main__":
    main()
