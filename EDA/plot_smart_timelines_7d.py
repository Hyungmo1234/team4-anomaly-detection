"""Plot all numeric SMART observations against the first failure within seven days."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


IDENTIFIERS = ("date", "serial_number", "model", "failure")
METADATA = {
    *IDENTIFIERS, "capacity_bytes", "manufacturer", "datacenter", "cluster_id",
    "vault_id", "pod_id", "pod_slot_num", "is_legacy_format",
}
QUANTILES = [0.25, 0.5, 0.75]
HORIZON_DAYS = 7
CHUNK_SIZE = 250_000


def read_feature_columns(paths):
    header = pd.read_csv(paths[0], nrows=0).columns.tolist()
    missing = set(IDENTIFIERS) - set(header)
    if missing:
        raise ValueError(f"필수 CSV 열이 없습니다: {', '.join(sorted(missing))}")
    for path in paths[1:]:
        if set(pd.read_csv(path, nrows=0).columns) != set(header):
            raise ValueError(f"CSV 열 구성이 다릅니다: {path}")
    features = [
        name for name in header
        if name.lower() not in METADATA and not name.lower().startswith("target_")
    ]
    if not features:
        raise ValueError("그래프를 그릴 변수 열이 없습니다.")
    return features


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


def collect_timelines(paths, feature_columns, last_seen, first_failure):
    summaries, failure_rows = [], []
    models, observed_columns, numeric_columns = set(), set(), set()
    first_date, last_date = None, None
    for rows in read_complete_dates(paths, feature_columns):
        rows = rows.drop_duplicates(["date", "serial_number"], keep="last").copy()
        rows["date"] = pd.to_datetime(rows["date"], format="%Y-%m-%d")
        if first_date is None:
            first_date = rows["date"].iat[0]
        last_date = rows["date"].iat[-1]
        models.update(rows["model"].unique())

        for column in feature_columns:
            if rows[column].notna().any():
                observed_columns.add(column)
            values = pd.to_numeric(rows[column], errors="coerce").astype("float64")
            if values.notna().any():
                numeric_columns.add(column)
            rows[column] = values.where(np.isfinite(values))

        failure_date = rows["serial_number"].map(first_failure)
        lead = (failure_date - rows["date"]).dt.days
        follow_up = (rows["serial_number"].map(last_seen) - rows["date"]).dt.days
        positive = lead.between(1, HORIZON_DAYS)
        negative = (failure_date.isna() | lead.gt(HORIZON_DAYS)) & follow_up.ge(HORIZON_DAYS)

        summaries.append(rows.loc[negative].groupby(["model", "date"])[feature_columns].quantile(QUANTILES))
        failure_rows.append(rows.loc[positive, ["model", "date", *feature_columns]])

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    # Keep empty columns visible. Text-only metadata cannot be placed on a numeric axis.
    plot_columns = [name for name in feature_columns if name in numeric_columns or name not in observed_columns]
    if not plot_columns:
        raise ValueError("그래프를 그릴 숫자형 변수 열이 없습니다.")
    skipped = [name for name in feature_columns if name not in plot_columns]
    if skipped:
        print(f"문자열 열 제외 {', '.join(skipped)}", flush=True)
    return pd.concat(summaries)[plot_columns], pd.concat(failure_rows), sorted(models), pd.date_range(first_date, last_date)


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


def save_plot(model, column, curve, positive, dates, path):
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

        values = positive.dropna(subset=[column])
        ax.scatter(values["date"], values[column], color="#dc2626", s=22, alpha=0.85, zorder=3,
                   label="First failure in 1–7 days")
        counts = positive.groupby("date").size()
        count_ax.bar(counts.index, counts, width=2, color="#dc2626", alpha=0.8)
        if len(dates) > 1:
            count_ax.set_xlim(dates[0], dates[-1])
        count_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))
        locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
        count_ax.xaxis.set_major_locator(locator)
        count_ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        ax.set_title(f"{model}  |  {column}", loc="left", fontsize=13, fontweight="bold")
        ax.set_ylabel("CSV value")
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


def main():
    parser = argparse.ArgumentParser(description="CSV의 SMART 열별 7일 고장 시계열을 저장합니다.")
    parser.add_argument("--input", nargs="+", type=Path, required=True, help="날짜순으로 정렬된 CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("model_smart_timelines_7d_raw"))
    args = parser.parse_args()

    feature_columns = read_feature_columns(args.input)
    last_seen, first_failure = collect_drive_dates(args.input)
    daily, positive, models, dates = collect_timelines(args.input, feature_columns, last_seen, first_failure)
    model_stems = file_stems(models)
    column_stems = file_stems(daily.columns)
    for model in models:
        output = args.output_dir / model_stems[model]
        output.mkdir(parents=True, exist_ok=True)
        model_daily = daily.reindex([model], level="model").droplevel("model")
        model_positive = positive.loc[positive["model"].eq(model)]
        for column in daily:
            curve = model_daily[column].unstack().reindex(index=dates, columns=QUANTILES)
            save_plot(model, column, curve, model_positive, dates, output / f"{column_stems[column]}.png")
        print(f"저장 완료 {output} ({len(daily.columns)}장, 고장 전 관측 {len(model_positive):,}행)", flush=True)


if __name__ == "__main__":
    main()
