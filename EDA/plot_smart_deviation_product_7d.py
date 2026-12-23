"""Plot the SMART Deviation Shifted Product timeline and seven-day outcome boxplots."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


IDENTIFIERS = ("date", "serial_number", "model", "failure")
QUANTILES = [0.25, 0.5, 0.75]
HORIZON_DAYS = 7
CHUNK_SIZE = 250_000
DEVIATION_SCORE = "SMART Deviation Shifted Product"
REFERENCE_FRACTION = 0.8


def read_feature_columns(paths, selected_columns):
    header = pd.read_csv(paths[0], nrows=0).columns.tolist()
    missing = set(IDENTIFIERS) - set(header)
    if missing:
        raise ValueError(f"필수 CSV 열이 없습니다: {', '.join(sorted(missing))}")
    for path in paths[1:]:
        if set(pd.read_csv(path, nrows=0).columns) != set(header):
            raise ValueError(f"CSV 열 구성이 다릅니다: {path}")
    invalid = (set(selected_columns) - set(header)) | (set(selected_columns) & set(IDENTIFIERS))
    if invalid:
        raise ValueError(f"사용할 수 없는 SMART 열: {', '.join(sorted(invalid))}")
    return list(dict.fromkeys(selected_columns))


def collect_drive_dates(paths):
    last_observations, failures = [], []
    for path in paths:
        with pd.read_csv(path, usecols=["date", "serial_number", "failure"], chunksize=CHUNK_SIZE,
                         dtype={"date": str, "serial_number": str, "failure": "int64"}) as reader:
            for chunk in reader:
                if chunk[["date", "serial_number"]].isna().any().any() or not chunk["failure"].isin([0, 1]).all():
                    raise ValueError(f"날짜와 시리얼은 필수이며 failure는 0 또는 1이어야 합니다: {path}")
                last_observations.append(chunk.groupby("serial_number", sort=False)["date"].max())
                failed = chunk.loc[chunk["failure"].eq(1)]
                failures.append(failed.groupby("serial_number", sort=False)["date"].min())

    last_seen = pd.concat(last_observations).groupby(level=0).max()
    first_failure = pd.concat(failures).groupby(level=0).min()
    return (
        pd.to_datetime(last_seen, format="%Y-%m-%d"),
        pd.to_datetime(first_failure, format="%Y-%m-%d"),
    )


def read_complete_dates(paths, feature_columns):
    carry = pd.DataFrame()
    last_date = ""
    for path in paths:
        with pd.read_csv(path, usecols=["date", "serial_number", "model", *feature_columns], chunksize=CHUNK_SIZE,
                         dtype={"date": str, "serial_number": str, "model": str},
                         low_memory=False) as reader:
            for chunk in reader:
                if chunk.empty:
                    continue
                if not chunk["date"].is_monotonic_increasing or chunk["date"].iat[0] < last_date:
                    raise ValueError(f"CSV 행과 파일을 날짜 오름차순으로 정렬하세요: {path}")
                if chunk["model"].isna().any():
                    raise ValueError(f"모델명이 비어 있습니다: {path}")
                last_date = chunk["date"].iat[-1]
                if not carry.empty:
                    chunk = pd.concat([carry, chunk], ignore_index=True)
                complete = chunk["date"].ne(last_date)
                carry = chunk.loc[~complete].copy()
                if complete.any():
                    yield chunk.loc[complete]
        print(f"읽기 완료 {path.name}", flush=True)
    if not carry.empty:
        yield carry


def prepare_observations(rows):
    rows = rows.drop_duplicates(["date", "serial_number"], keep="last").copy()
    rows["date"] = pd.to_datetime(rows["date"], format="%Y-%m-%d")
    return rows


def failure_groups(rows, last_seen, first_failure):
    failure_date = rows["serial_number"].map(first_failure)
    lead = (failure_date - rows["date"]).dt.days
    follow_up = (rows["serial_number"].map(last_seen) - rows["date"]).dt.days
    positive = lead.between(1, HORIZON_DAYS)
    negative = (failure_date.isna() | lead.gt(HORIZON_DAYS)) & follow_up.ge(HORIZON_DAYS)
    return positive, negative


def fit_deviation_reference(paths, feature_columns, last_seen, first_failure):
    rng = np.random.default_rng(42)
    train_count = int(np.ceil(len(last_seen) * REFERENCE_FRACTION))
    train_drives = rng.choice(last_seen.index.to_numpy(), size=train_count, replace=False)
    reference = {}
    model_files = {}

    # Store eligible rows on disk to calculate exact medians without loading the full dataset.
    with TemporaryDirectory(prefix="smart_deviation_reference_") as directory:
        for rows in read_complete_dates(paths, feature_columns):
            rows = prepare_observations(rows)
            _, negative = failure_groups(rows, last_seen, first_failure)
            controls = rows.loc[negative & rows["serial_number"].isin(train_drives)]
            for model, model_rows in controls.groupby("model", sort=False):
                path = model_files.setdefault(model, Path(directory) / f"{len(model_files)}.bin")
                values = model_rows[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
                with path.open("ab") as output:
                    values.tofile(output)

        for model, path in model_files.items():
            values = np.memmap(path, dtype="float64", mode="r").reshape(-1, len(feature_columns))
            center = np.full(len(feature_columns), np.nan)
            scale = np.full(len(feature_columns), np.nan)
            try:
                for i, column in enumerate(feature_columns):
                    observed = values[np.isfinite(values[:, i]), i]
                    if observed.size:
                        std = observed.std()
                        center[i] = np.median(observed, overwrite_input=True)
                        scale[i] = 1.0 if std == 0 and column.endswith("Count") else std
            finally:
                del values
            reference[model] = (center, scale)

    if not any(np.isfinite(center).any() for center, _ in reference.values()):
        raise ValueError("선택한 열에 7일 비고장 기준을 계산할 수 있는 유효한 관측이 없습니다.")
    print(f"기준 계산 완료: 학습 HDD {train_count:,}대 중 기준 행이 있는 모델 {len(reference):,}개", flush=True)
    return reference


def deviation_shifted_product(rows, feature_columns, reference):
    values = rows[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype="float64")
    scores = np.full(len(rows), np.nan)
    for model, positions in rows.groupby("model", sort=False).indices.items():
        if model not in reference:
            continue
        center, scale = reference[model]
        current = values[positions]
        valid = np.isfinite(current) & np.isfinite(center)
        distance = np.abs(current - center)
        scaled = np.divide(distance, scale, out=(valid & (distance > 0)).astype("float64"),
                           where=valid & (scale > 0))
        score = np.log1p(scaled).sum(axis=1)
        score[~valid.any(axis=1)] = np.nan
        scores[positions] = score
    return scores


def collect_plot_data(paths, feature_columns, last_seen, first_failure, reference, scratch_dir):
    summaries, failure_rows = [], []
    models, score_files = set(), {}
    first_date, last_date = None, None
    for rows in read_complete_dates(paths, feature_columns):
        rows = prepare_observations(rows)
        if first_date is None:
            first_date = rows["date"].iat[0]
        last_date = rows["date"].iat[-1]
        models.update(rows["model"].unique())

        rows[DEVIATION_SCORE] = deviation_shifted_product(rows, feature_columns, reference)
        positive, negative = failure_groups(rows, last_seen, first_failure)

        summaries.append(rows.loc[negative].groupby(["model", "date"])[DEVIATION_SCORE].quantile(QUANTILES))
        failure_rows.append(rows.loc[positive, ["model", "date", DEVIATION_SCORE]])
        for target, selected in ((False, negative), (True, positive)):
            cohort = rows.loc[selected, ["model", DEVIATION_SCORE]]
            for model, scores in cohort.groupby("model", sort=False)[DEVIATION_SCORE]:
                path = score_files.setdefault((model, target), scratch_dir / f"{len(score_files)}.bin")
                with path.open("ab") as output:
                    scores.to_numpy(dtype="float64").tofile(output)

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    return pd.concat(summaries), pd.concat(failure_rows), sorted(models), pd.date_range(first_date, last_date), score_files


def file_stems(names):
    stems, used = {}, set()
    for name in names:
        stem = re.sub(r"[^\w]+", "_", name).strip("_")[:100] or "unnamed"
        if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", stem, flags=re.IGNORECASE):
            stem = f"_{stem}"
        candidate, suffix = stem, 2
        while candidate.casefold() in used:
            candidate = f"{stem}_{suffix}"
            suffix += 1
        stems[name] = candidate
        used.add(candidate.casefold())
    return stems


def save_timeline(model, curve, positive, dates, path):
    fig, (ax, count_ax) = plt.subplots(
        2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.12},
    )
    try:
        if curve[0.5].notna().any():
            ax.fill_between(dates, curve[0.25], curve[0.75], color="#2563eb", alpha=0.17,
                            label="No failure within 7 days (IQR)")
            ax.plot(dates, curve[0.5], color="#1d4ed8", linewidth=1.35,
                    label="No failure within 7 days (median)")
        else:
            ax.text(0.5, 0.55, "No confirmed non-failure values", ha="center", va="center", transform=ax.transAxes)

        values = positive.dropna(subset=[DEVIATION_SCORE])
        ax.scatter(values["date"], values[DEVIATION_SCORE], color="#dc2626", s=22, alpha=0.85, zorder=3,
                   label="First failure in 1–7 days")
        counts = positive.groupby("date").size()
        count_ax.bar(counts.index, counts, width=2, color="#dc2626", alpha=0.8)
        if len(dates) > 1:
            count_ax.set_xlim(dates[0], dates[-1])
        count_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
        locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
        count_ax.xaxis.set_major_locator(locator)
        count_ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        ax.set_title(f"{model}  |  {DEVIATION_SCORE}", loc="left", fontsize=13, fontweight="bold")
        ax.set_ylabel("Log shifted product of deviations")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        count_ax.set_ylabel("Positive rows")
        count_ax.set_xlabel("Observation date")
        for axis in (ax, count_ax):
            axis.grid(axis="y", color="#e2e8f0", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
        fig.subplots_adjust(left=0.105, right=0.98, top=0.91, bottom=0.13)
        fig.savefig(path, dpi=120, facecolor="white")
    finally:
        plt.close(fig)


def box_stats(values):
    low, q1, median, q3, high = np.quantile(values, [0, 0.25, 0.5, 0.75, 1])
    fence = 1.5 * (q3 - q1)
    lower_whisker = np.min(values, where=values >= q1 - fence, initial=np.inf)
    upper_whisker = np.max(values, where=values <= q3 + fence, initial=-np.inf)
    return {"minimum": low, "q1": q1, "med": median, "q3": q3, "maximum": high,
            "whislo": min(q1, lower_whisker), "whishi": max(q3, upper_whisker)}


def overlap(negative, positive, negative_stats, positive_stats, endpoints):
    if negative_stats is None or positive_stats is None:
        return np.nan, np.nan, 0, 0
    left, right = endpoints
    low = max(negative_stats[left], positive_stats[left])
    high = min(negative_stats[right], positive_stats[right])
    if low > high:
        return np.nan, np.nan, 0, 0
    return (low, high, np.count_nonzero((negative >= low) & (negative <= high)),
            np.count_nonzero((positive >= low) & (positive <= high)))


def save_boxplot(model, score_files, path):
    totals, scores = [], []
    for target in (False, True):
        source = score_files.get((model, target))
        values = np.fromfile(source, dtype="float64") if source is not None else np.empty(0)
        totals.append(len(values))
        scores.append(values[np.isfinite(values)])

    negative, positive = scores
    negative_stats = box_stats(negative) if negative.size else None
    positive_stats = box_stats(positive) if positive.size else None
    iqr = overlap(negative, positive, negative_stats, positive_stats, ("q1", "q3"))
    full = overlap(negative, positive, negative_stats, positive_stats, ("minimum", "maximum"))

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    try:
        if np.isfinite(iqr[0]):
            if iqr[0] == iqr[1]:
                ax.axhline(iqr[0], color="#D8A928", alpha=0.6, zorder=1)
            else:
                ax.axhspan(iqr[0], iqr[1], color="#D8A928", alpha=0.20, zorder=0)

        for position, stats, color in ((1, negative_stats, "#B8C2D0"), (2, positive_stats, "#D95B66")):
            if stats is not None:
                box = ax.bxp([stats], positions=[position], widths=0.48, patch_artist=True,
                             showfliers=False, manage_ticks=False)
                box["boxes"][0].set_facecolor(color)
                box["medians"][0].set_color("#172C45")
        if not negative.size and not positive.size:
            ax.text(0.5, 0.55, "No valid scores", ha="center", va="center", transform=ax.transAxes)

        ax.set_title(f"{model}  |  {DEVIATION_SCORE}")
        ax.set_xticks([1, 2], [f"No failure in 7d\nn={negative.size:,}", f"Failure in 7d\nn={positive.size:,}"])
        ax.set_xlim(0.5, 2.5)
        ax.set_ylabel("Log shifted product of deviations")
        ax.set_xlabel(f"Rows in shared IQR: no failure {iqr[2]:,}  |  failure {iqr[3]:,}")
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(path, dpi=150, facecolor="white")
    finally:
        plt.close(fig)

    return {
        "Model": model, "Score": DEVIATION_SCORE,
        "Negative rows": totals[0], "Positive rows": totals[1],
        "Negative scored": negative.size, "Positive scored": positive.size,
        "IQR overlap low": iqr[0], "IQR overlap high": iqr[1],
        "Negative in IQR overlap": iqr[2], "Positive in IQR overlap": iqr[3],
        "Full overlap low": full[0], "Full overlap high": full[1],
        "Negative in full overlap": full[2], "Positive in full overlap": full[3],
    }


def main():
    parser = argparse.ArgumentParser(description="SMART 편차 보정곱의 7일 고장 타임라인과 박스플롯을 저장합니다.")
    parser.add_argument("--input", nargs="+", type=Path, required=True, help="날짜순으로 정렬된 CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("smart_deviation_product_7d"))
    parser.add_argument("--deviation-columns", nargs="+", required=True, help="편차 보정곱에 사용할 CSV 열 목록")
    args = parser.parse_args()

    feature_columns = read_feature_columns(args.input, args.deviation_columns)
    last_seen, first_failure = collect_drive_dates(args.input)
    reference = fit_deviation_reference(args.input, feature_columns, last_seen, first_failure)

    timeline_dir = args.output_dir / "timelines"
    boxplot_dir = args.output_dir / "boxplots"
    boxplot_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with TemporaryDirectory(prefix="smart_deviation_scores_", dir=args.output_dir) as directory:
        daily, positive, models, dates, score_files = collect_plot_data(
            args.input, feature_columns, last_seen, first_failure, reference, Path(directory),
        )
        model_stems = file_stems(models)
        for model in models:
            model_dir = timeline_dir / model_stems[model]
            model_dir.mkdir(parents=True, exist_ok=True)
            model_daily = daily.reindex([model], level="model").droplevel("model")
            curve = model_daily.unstack().reindex(index=dates, columns=QUANTILES)
            model_positive = positive.loc[positive["model"].eq(model)]
            save_timeline(model, curve, model_positive, dates, model_dir / "SMART_Deviation_Shifted_Product.png")
            records.append(save_boxplot(model, score_files, boxplot_dir / f"{model_stems[model]}.png"))
            print(f"타임라인과 박스플롯 저장 완료 {model}", flush=True)
    pd.DataFrame(records).to_csv(boxplot_dir / "SMART_Product_7d_Boxplot_Counts.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
