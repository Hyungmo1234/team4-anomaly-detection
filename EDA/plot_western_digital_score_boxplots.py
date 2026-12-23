"""Compare SMART product scores across all known outcomes for a forecast window."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def collect_score_rows(scored_batches, score_columns, drives, last_seen, first_failure, work_dir,
                       *, failure_window_days=7, on_day=None):
    groups = {}
    for date, frame in scored_batches:
        ids = drives.get_indexer(frame["serial_number"])
        if (ids < 0).any() or frame["model"].isna().any():
            raise ValueError(f"{date}에 디스크 번호나 모델명이 빈 행이 있습니다.")
        day = int(np.datetime64(date, "D").astype("int32"))
        lead = first_failure[ids] - day
        positive = (1 <= lead) & (lead <= failure_window_days)
        negative = (lead > failure_window_days) & (last_seen[ids] >= day + failure_window_days)
        if on_day is not None:
            on_day(date, frame, positive, negative)
        eligible = positive | negative
        scored = frame.loc[eligible, ["model", *score_columns]].assign(target=positive[eligible])
        for key, group in scored.groupby(["model", "target"], sort=False):
            path, count = groups.get(key, (work_dir / f"{len(groups)}.bin", 0))
            with path.open("ab") as output:
                group[score_columns].to_numpy(dtype="float64").tofile(output)
            groups[key] = (path, count + len(group))
        if date[5:] in {"01-01", "04-01", "07-01", "10-01"}:
            print(f"{date}까지 라벨 확정 {sum(n for _, n in groups.values()):,}행", flush=True)
    return groups


def box_stats(values):
    values = np.asarray(values, dtype="float64")
    low, q1, median, q3, high = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    fence = 1.5 * (q3 - q1)
    whislo = np.min(values, where=values >= q1 - fence, initial=np.inf)
    whishi = np.max(values, where=values <= q3 + fence, initial=-np.inf)
    return {
        "minimum": low, "q1": q1, "med": median, "q3": q3, "maximum": high,
        "whislo": min(q1, whislo), "whishi": max(q3, whishi),
    }


def overlap_counts(negative, positive, negative_stats, positive_stats, endpoints):
    if negative_stats is None or positive_stats is None:
        return np.nan, np.nan, 0, 0
    left, right = endpoints
    lower = max(negative_stats[left], positive_stats[left])
    upper = min(negative_stats[right], positive_stats[right])
    if lower > upper:
        return np.nan, np.nan, 0, 0
    return (
        lower, upper,
        np.count_nonzero((negative >= lower) & (negative <= upper)),
        np.count_nonzero((positive >= lower) & (positive <= upper)),
    )


def render_model_boxplots(model, score_columns, groups, output_dir, *, failure_window_days=7,
                          value_label="Log product score"):
    scores = []
    totals = []
    for target in (False, True):
        source = groups.get((model, target))
        if source is None:
            scores.append(np.empty((0, len(score_columns))))
            totals.append(0)
        else:
            path, count = source
            scores.append(np.memmap(path, dtype="float64", mode="r", shape=(count, len(score_columns))))
            totals.append(count)

    if len(score_columns) == 1:
        fig, axes = plt.subplots(1, 1, figsize=(7, 5), squeeze=False, layout="constrained")
        fig.suptitle(f"{model}  |  {failure_window_days}-day failure target", fontsize=14)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        fig.suptitle(f"{model}  |  SMART scores by {failure_window_days}-day failure target", fontsize=14)
    records = []
    temp_path = None
    try:
        for i, (score_name, ax) in enumerate(zip(score_columns, axes.flat)):
            negative = scores[0][:, i]
            positive = scores[1][:, i]
            negative = negative[np.isfinite(negative)]
            positive = positive[np.isfinite(positive)]
            negative_stats = box_stats(negative) if len(negative) else None
            positive_stats = box_stats(positive) if len(positive) else None
            iqr = overlap_counts(negative, positive, negative_stats, positive_stats, ("q1", "q3"))
            full = overlap_counts(negative, positive, negative_stats, positive_stats, ("minimum", "maximum"))
            records.append({
                "Model": model, "Score": score_name,
                "Negative rows": totals[0], "Positive rows": totals[1],
                "Negative scored": len(negative), "Positive scored": len(positive),
                "IQR overlap low": iqr[0], "IQR overlap high": iqr[1],
                "Negative in IQR overlap": iqr[2], "Positive in IQR overlap": iqr[3],
                "Full overlap low": full[0], "Full overlap high": full[1],
                "Negative in full overlap": full[2], "Positive in full overlap": full[3],
            })

            if np.isfinite(iqr[0]):
                if iqr[0] == iqr[1]:
                    ax.axhline(iqr[0], color="#D8A928", alpha=0.6, zorder=1)
                else:
                    ax.axhspan(iqr[0], iqr[1], color="#D8A928", alpha=0.20, zorder=0)
            for position, stats, color in ((1, negative_stats, "#B8C2D0"), (2, positive_stats, "#D95B66")):
                if stats is None:
                    continue
                box = ax.bxp([stats], positions=[position], widths=0.48, patch_artist=True,
                             showfliers=False, manage_ticks=False)
                box["boxes"][0].set_facecolor(color)
                box["medians"][0].set_color("#172C45")
            ax.set_title(score_name.replace(" Start Stop Spin Up", " + Start/Stop + Spin-Up")
                         .replace(" Temperature", " + Temperature"), fontsize=10)
            ax.set_xticks([1, 2], [f"No failure in {failure_window_days}d\nn={len(negative):,}",
                                  f"Failure in {failure_window_days}d\nn={len(positive):,}"])
            ax.set_xlim(0.5, 2.5)
            ax.set_ylabel(value_label)
            ax.set_xlabel(f"Rows in shared IQR: no failure {iqr[2]:,}  |  failure {iqr[3]:,}", fontsize=9)
            ax.grid(axis="y", alpha=0.2)

        filename = re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_") + ".png"
        with NamedTemporaryFile(mode="wb", dir=output_dir, suffix=".tmp", delete=False) as output:
            temp_path = Path(output.name)
            fig.savefig(output, format="png", dpi=150, facecolor="white")
        temp_path.replace(output_dir / filename)
    finally:
        plt.close(fig)
        scores.clear()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return records


def render_product_boxplots(scored_batches, score_columns, drives, last_seen, first_failure, output_dir,
                            *, failure_window_days=7, on_day=None, value_label="Log product score",
                            summary_filename=None):
    if failure_window_days < 1:
        raise ValueError("고장 예측 기간은 1일 이상이어야 합니다.")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="score_rows_", dir=output_dir) as directory:
        groups = collect_score_rows(
            scored_batches, score_columns, drives, last_seen, first_failure, Path(directory),
            failure_window_days=failure_window_days, on_day=on_day,
        )
        if not groups:
            raise ValueError(f"{failure_window_days}일 고장 여부를 확정한 관측이 없습니다.")
        records = []
        for model in sorted({model for model, _ in groups}):
            records.extend(render_model_boxplots(
                model, score_columns, groups, output_dir, failure_window_days=failure_window_days,
                value_label=value_label,
            ))
            print(f"{model} 박스플롯 저장 완료", flush=True)

    summary = pd.DataFrame(records)
    if summary_filename is None:
        summary_filename = f"SMART_Product_{failure_window_days}d_Boxplot_Counts.csv"
    summary.to_csv(
        output_dir / summary_filename, index=False, encoding="utf-8-sig",
    )
    return summary
