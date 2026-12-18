import argparse
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


EDA_DIR = Path(__file__).resolve().parent
DATASET_DIR = EDA_DIR.parent / "dataset"
INPUT_FILES = [
    DATASET_DIR / "2025_Q2-Q4_Western_Digital_preprocessed_renamed_columns_removed.csv",
    DATASET_DIR / "2026_Q1-Q3_Western_Digital_preprocessed_renamed_columns_removed.csv",
]
OUTPUT_DIR = EDA_DIR / "model_smart_timelines"
QUANTILES = [0.25, 0.5, 0.75]


def collect_timelines(paths: list[Path]):
    header = pd.read_csv(paths[0], nrows=0).columns.tolist()
    smart_columns = [column for column in header if column.startswith("HDD ")]
    columns = ["date", "model", "failure", *smart_columns]
    dtypes = {"date": str, "model": str, "failure": "int8", **dict.fromkeys(smart_columns, "float64")}
    daily = []
    failures = []
    total_rows = 0
    first_date = None
    last_date = None
    carry = pd.DataFrame()

    for path in paths:
        if pd.read_csv(path, nrows=0).columns.tolist() != header:
            raise ValueError(f"CSV 열 구성이 다릅니다: {path}")

        # 한 날짜가 청크 두 개에 걸리면 다음 청크와 합친 뒤 사분위수를 계산한다.
        with pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=500_000) as reader:
            for chunk in reader:
                if not chunk["date"].is_monotonic_increasing or (
                    last_date is not None and chunk["date"].iat[0] < last_date
                ):
                    raise ValueError(f"날짜 오름차순으로 정렬된 CSV가 필요합니다: {path}")
                if first_date is None:
                    first_date = chunk["date"].iat[0]
                last_date = chunk["date"].iat[-1]
                total_rows += len(chunk)
                failures.append(chunk.loc[chunk["failure"].eq(1), ["date", "model", *smart_columns]])

                if not carry.empty:
                    chunk = pd.concat([carry, chunk], ignore_index=True)
                complete = chunk["date"].ne(last_date)
                carry = chunk.loc[~complete].copy()
                normal = chunk.loc[complete & chunk["failure"].eq(0)]
                daily.append(normal.groupby(["model", "date"], sort=False)[smart_columns].quantile(QUANTILES))

        print(f"읽기 완료: {path.name} (누적 {total_rows:,}행)", flush=True)

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    normal = carry.loc[carry["failure"].eq(0)]
    daily.append(normal.groupby(["model", "date"], sort=False)[smart_columns].quantile(QUANTILES))
    daily = pd.concat(daily).rename_axis(index=["model", "date", "quantile"])
    return daily, pd.concat(failures), total_rows, pd.date_range(first_date, last_date)


def save_plot(model, column, daily, failed, all_dates, path):
    fig, (ax, count_ax) = plt.subplots(
        2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.12}
    )
    temp_path = None
    try:
        if daily[0.5].notna().any():
            ax.fill_between(daily.index, daily[0.25], daily[0.75], color="#2563eb", alpha=0.17, label="Non-failure IQR")
            ax.plot(daily.index, daily[0.5], color="#1d4ed8", linewidth=1.35, label="Non-failure median")
        else:
            ax.text(0.5, 0.55, "No recorded non-failure values", ha="center", va="center", transform=ax.transAxes)

        valid_failures = failed.dropna(subset=[column])
        ax.scatter(valid_failures["date"], valid_failures[column], color="#dc2626", s=22, alpha=0.85,
                   zorder=3, label="Failure records with SMART value")
        counts = failed.groupby("date").size()
        count_ax.bar(counts.index, counts, width=2, color="#dc2626", alpha=0.8)
        count_ax.set_ylim(0, max(1, counts.max() if not counts.empty else 0) * 1.25)
        count_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))

        ax.set_title(f"{model}  |  {column}", loc="left", fontsize=13, fontweight="bold")
        ax.set_ylabel("SMART raw value")
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        count_ax.set_ylabel("Failures")
        count_ax.set_xlabel("Observation date")
        count_ax.set_xlim(all_dates[0], all_dates[-1])
        locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
        count_ax.xaxis.set_major_locator(locator)
        count_ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        for axis in (ax, count_ax):
            axis.grid(axis="y", color="#e2e8f0", linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)

        fig.subplots_adjust(left=0.105, right=0.98, top=0.91, bottom=0.13)
        with NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".tmp", delete=False) as output:
            temp_path = Path(output.name)
            fig.savefig(output, format="png", dpi=120, facecolor="white")
        temp_path.replace(path)
    finally:
        plt.close(fig)
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Western Digital 모델별 SMART 시계열을 PNG로 저장합니다.")
    parser.add_argument("--input", nargs="+", type=Path, default=INPUT_FILES, help="날짜순으로 정렬된 입력 CSV")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    daily, failures, total_rows, all_dates = collect_timelines(args.input)
    models = sorted(set(daily.index.get_level_values("model")) | set(failures["model"]))
    failures["date"] = pd.to_datetime(failures["date"])
    print(f"{total_rows:,}행, 고장 {len(failures):,}건, 모델 {len(models):,}종", flush=True)

    for model in models:
        model_dir = args.output_dir / re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_")
        model_dir.mkdir(parents=True, exist_ok=True)
        model_daily = daily.reindex([model], level="model").droplevel("model")
        model_failed = failures.loc[failures["model"].eq(model)]
        for column in daily.columns:
            curve = model_daily[column].unstack("quantile").reindex(columns=QUANTILES)
            curve.index = pd.to_datetime(curve.index)
            curve = curve.reindex(all_dates)
            filename = re.sub(r"[^a-zA-Z0-9]+", "_", column).strip("_") + ".png"
            save_plot(model, column, curve, model_failed, all_dates, model_dir / filename)
        print(f"저장 완료: {model_dir} ({len(daily.columns)}장, 고장 {len(model_failed):,}건)", flush=True)


if __name__ == "__main__":
    main()
