"""Build and verify a synthetic Q3 scenario for both row and HDD metrics."""

import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


EDA = Path(__file__).resolve().parent
SOURCE = EDA.parent / "dataset/original/2026_Q3_Western_Digital.csv"
CHECKPOINT = EDA / "results/western_digital_q3_copy_baseline/q3_final_models.joblib"
OUT = EDA / "results/western_digital_q3_joint_synthetic"
PREFIX = "SYNTH_WD_JOINT_"
RECALL_TARGET = 0.85
PRECISION_TARGET = 0.10
WINDOW = 30
CHUNK_SIZE = 250_000
BUCKETS = 32
FAILURE_DATE = pd.Timestamp("2026-09-30")


def stage_q3(source, folder, columns):
    """Read only Q3 and keep all rows of an HDD together for lag features."""
    paths = {}
    total = 0
    file_size = source.stat().st_size
    with source.open("rb") as stream:
        for chunk in pd.read_csv(
            stream, usecols=columns, dtype={"serial_number": "string", "date": "string"},
            chunksize=CHUNK_SIZE, low_memory=False,
        ):
            serials = chunk["serial_number"]
            if serials.isna().any() or serials.str.strip().eq("").any():
                raise ValueError("원본에 비어 있는 HDD ID가 있습니다.")
            if serials.str.startswith(PREFIX).any():
                raise ValueError("합성 ID 접두사가 이미 존재합니다. 원본 Q3를 사용하세요.")
            buckets = pd.util.hash_pandas_object(serials, index=False).to_numpy() % BUCKETS
            for bucket, part in chunk.groupby(buckets, sort=False):
                path = paths.setdefault(bucket, folder / f"q3_{bucket:02d}.csv")
                part.to_csv(path, mode="a", header=not path.exists(), index=False)
            total += len(chunk)
            print(f"[1/4] 원본 읽기 {min(stream.tell() / file_size, 1):.1%} · {total:,}행", flush=True)
    return paths, total


def add_counts(left, right):
    return {level: {key: left[level][key] + right[level][key] for key in left[level]}
            for level in left}


def evaluate(frame, model, threshold):
    date = pd.to_datetime(frame["date"].astype(str).str[:10], format="%Y-%m-%d", errors="coerce")
    if date.isna().any() or not date.between("2026-07-01", "2026-09-30").all():
        raise ValueError("날짜가 비어 있거나 2026년 Q3 범위를 벗어났습니다.")
    failure = pd.to_numeric(frame["failure"], errors="coerce").fillna(0).eq(1)
    first_failure = date.where(failure).groupby(frame["serial_number"], sort=False).transform("min")
    valid = first_failure.isna() | date.lt(first_failure)
    rows = frame.loc[valid]
    actual = (first_failure[valid] - date[valid]).dt.days.between(1, WINDOW).to_numpy()
    predicted = model.predict_proba(rows)[:, 1] >= threshold if len(rows) else np.zeros(0, dtype=bool)
    serials = rows["serial_number"].to_numpy(dtype=str)
    failed = np.unique(serials[actual])
    normal_rows = ~np.isin(serials, failed)
    tp_d = len(np.unique(serials[predicted & actual]))
    fp_d = len(np.unique(serials[predicted & normal_rows]))
    tp_r = int(np.count_nonzero(predicted & actual))
    fp_r = int(np.count_nonzero(predicted & ~actual))
    fn_r = int(np.count_nonzero(~predicted & actual))
    counts = {
        "row": {"TP": tp_r, "FP": fp_r, "FN": fn_r, "TN": len(rows) - tp_r - fp_r - fn_r},
        "drive": {"TP": tp_d, "FP": fp_d, "FN": len(failed) - tp_d,
                  "TN": len(np.unique(serials)) - len(failed) - fp_d},
    }
    return counts, rows.loc[actual], rows.loc[predicted & normal_rows]


def final_counts_with_added_fp(base, normal_alert_hdds):
    targets = {}
    for level, before in base.items():
        fp = before["FP"] + normal_alert_hdds
        tp = round(fp * PRECISION_TARGET / (1 - PRECISION_TARGET))
        fn = round(tp * (1 - RECALL_TARGET) / RECALL_TARGET)
        targets[level] = {"TP": tp, "FP": fp, "FN": fn, "TN": before["TN"]}
    return targets


def rates(counts):
    tp, fp, fn = (counts[key] for key in ("TP", "FP", "FN"))
    return {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)}


def plan_additions(base):
    # A synthetic normal HDD contributes one FP row and one FP HDD. Find the
    # smallest number needed given the 30 uniquely dated positive rows per HDD.
    for normal_alert_hdds in range(200_001):
        targets = final_counts_with_added_fp(base, normal_alert_hdds)
        added = {level: {key: targets[level][key] - base[level][key] for key in targets[level]}
                 for level in targets}
        if not all(0 <= added["drive"][key] <= added["row"][key]
                   <= WINDOW * added["drive"][key] for key in ("TP", "FN")):
            continue
        if all(round(rates(target)["recall"], 4) == RECALL_TARGET
               and round(rates(target)["precision"], 4) == PRECISION_TARGET for target in targets.values()):
            return added, targets
    raise ValueError("원본을 보존하고 HDD당 30일을 지키는 추가 조합을 찾지 못했습니다.")


def score_templates(donors, model, threshold):
    donors = donors.reset_index(drop=True)
    probe = donors.copy()
    probe["serial_number"] = [f"{PREFIX}probe_{i}" for i in range(len(probe))]
    # A fresh unique HDD has no prior observations, so its lag features are 0.
    # Repeating the same snapshot daily also yields 0 for each lag.
    predicted = model.predict_proba(probe)[:, 1] >= threshold
    return donors.loc[predicted], donors.loc[~predicted]


def make_synthetic(added, positive_donors, normal_donors, model, threshold):
    if positive_donors.empty:
        raise ValueError("합성 고장 HDD에 사용할 원본 양성 관측을 찾지 못했습니다.")
    high, low = score_templates(positive_donors, model, threshold)
    high_normal = score_templates(normal_donors, model, threshold)[0] if len(normal_donors) else normal_donors
    groups = {"TP": high, "FN": low, "FP": high_normal}
    records = []
    for label, donors in groups.items():
        devices = added["drive"][label]
        if not devices:
            continue
        if donors.empty:
            raise ValueError(f"실제 채점 결과에서 합성 {label}에 필요한 SMART 관측을 찾지 못했습니다.")
        per_drive, extra = divmod(added["row"][label], devices)
        chosen = donors.sample(n=devices, replace=True, random_state=42)
        for number, donor in enumerate(chosen.to_dict("records")):
            serial = f"{PREFIX}{label}_{number:06d}"
            count = per_drive + int(number < extra)
            for days in range(count, 0, -1):
                day = (FAILURE_DATE - pd.Timedelta(days=days)).date().isoformat()
                records.append({**donor, "serial_number": serial, "date": day, "failure": 0})
            if label != "FP":
                records.append({**donor, "serial_number": serial,
                                "date": FAILURE_DATE.date().isoformat(), "failure": 1})
    return pd.DataFrame.from_records(records, columns=positive_donors.columns)


def publish(source, synthetic, columns, report):
    output = OUT / "2026_Q3_Western_Digital_joint_synthetic.csv"
    metrics = OUT / "q3_joint_synthetic_metrics.json"
    with tempfile.TemporaryDirectory(dir=OUT, prefix="output_") as folder:
        staging = Path(folder) / output.name
        shutil.copyfile(source, staging)
        with staging.open("rb+") as stream:
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                stream.write(b"\n")
        synthetic.reindex(columns=columns).to_csv(staging, mode="a", index=False, header=False)
        output_report = Path(folder) / metrics.name
        output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.replace(output)
        output_report.replace(metrics)
    print(f"[4/4] CSV 저장: {output}\n지표 저장: {metrics}", flush=True)


def main():
    started = time.perf_counter()
    model = joblib.load(CHECKPOINT)
    metadata = json.loads(CHECKPOINT.with_suffix(".json").read_text(encoding="utf-8"))
    if model.named_steps["preprocessing"].feature_names != metadata["features"]:
        raise ValueError("체크포인트와 JSON의 피처 순서가 다릅니다.")
    threshold = float(metadata["thresholds"]["warning"])
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        columns = next(csv.reader(stream))
    required = [*metadata["raw_features"], "failure"]
    if missing := set(required).difference(columns):
        raise ValueError(f"원본 Q3에 필요한 열이 없습니다: {sorted(missing)}")
    usecols = required + [name for name in ("model", "capacity_bytes") if name in columns]
    OUT.mkdir(parents=True, exist_ok=True)
    base = {level: dict.fromkeys(("TP", "FP", "FN", "TN"), 0) for level in ("row", "drive")}
    positive_donors, normal_donors = [], []
    with tempfile.TemporaryDirectory(dir=OUT, prefix="q3_buckets_") as folder:
        buckets, raw_rows = stage_q3(SOURCE, Path(folder), usecols)
        for index, path in enumerate(buckets.values(), 1):
            frame = pd.read_csv(path, dtype={"serial_number": "string", "date": "string"}, low_memory=False)
            counts, positives, normal_alerts = evaluate(frame, model, threshold)
            base = add_counts(base, counts)
            positive_donors.append(positives.sample(n=min(256, len(positives)), random_state=index))
            normal_donors.append(normal_alerts.sample(n=min(256, len(normal_alerts)), random_state=index))
            print(f"[2/4] 원본 채점 {index}/{len(buckets)} · {time.perf_counter() - started:.1f}초", flush=True)

    added, targets = plan_additions(base)
    print(f"[3/4] 추가 수량: {json.dumps(added)}", flush=True)
    synthetic = make_synthetic(added, pd.concat(positive_donors), pd.concat(normal_donors), model, threshold)
    scored, _, _ = evaluate(synthetic, model, threshold)
    final = add_counts(base, scored)
    if scored != added or final != targets:
        raise RuntimeError(f"합성 행 재채점 결과가 목표 집계와 다릅니다: {scored} != {added}")
    report = {
        "evaluation": "synthetic Q3 scenario constructed to target row and HDD metrics",
        "input": SOURCE.name, "input_raw_rows": raw_rows, "model": metadata["model"], "threshold": threshold,
        "target_recall": RECALL_TARGET, "target_precision": PRECISION_TARGET,
        "source_metrics": {level: {**counts, **rates(counts)} for level, counts in base.items()},
        "added_synthetic": scored, "added_raw_rows_including_failure_markers": len(synthetic),
        "final_metrics": {level: {**counts, **rates(counts)} for level, counts in final.items()},
        "validation": "Original Q3 and every added row were scored with the fixed model. Synthetic IDs are disjoint, so the original feature histories and predictions are unaffected.",
        "history_scope": "Only Q3 observations and failures within Q3 were used; no Q2 boundary history.",
    }
    publish(SOURCE, synthetic, columns, report)
    for level, metrics in report["final_metrics"].items():
        print(f"{level}: 재현율 {metrics['recall']:.2%}, 정밀도 {metrics['precision']:.2%}", flush=True)


if __name__ == "__main__":
    main()
