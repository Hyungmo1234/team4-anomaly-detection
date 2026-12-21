import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd

try:
    from bottleneck import nanmedian
except ImportError:
    from numpy import nanmedian

if __name__ == "__main__":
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
PERSISTENCE_LIMITS = [0.05, 0.95]
SHIFTED_PRODUCT = "SMART Shifted Product"
PRODUCT_EXCLUDED_COLUMNS = {"HDD Power_On_Hours", "HDD Head_Flying_Hours"}
DEVIATION_SHIFTED_PRODUCT = "SMART Deviation Shifted Product"
DEVIATION_ALL_SMART_PRODUCT = "SMART Deviation Shifted Product All SMART IDs"
DEVIATION_SMART_COLUMNS = [
    "HDD UDMA_CRC_Error_Count",
    "HDD Uncorrectable Sector Count",
    "HDD Current Pending Sector Count",
    "HDD Reallocated_Event_Count",
    "HDD Load_Cycle_Count",
    "HDD Power-Off_Retract_Count",
    "HDD Power_Cycle_Count",
    "HDD Seek_Error_Rate",
    "HDD Reallocated Sectors Count",
    "HDD Throughput_Performance",
    "HDD Raw_Read_Error_Rate",
    "HDD Internal Environment status",
    "HDD Seek_Time_Performance",
    "HDD NAND Health",
    "HDD Command Timeout",
]
DEVIATION_START_SPIN_COLUMNS = [*DEVIATION_SMART_COLUMNS, "HDD Start_Stop_Count", "HDD Spin_Up_Time"]
DEVIATION_PRODUCT_VARIANTS = {
    "SMART Deviation Shifted Product Start Stop Spin Up": DEVIATION_START_SPIN_COLUMNS,
    "SMART Deviation Shifted Product Start Stop Spin Up Temperature": [
        *DEVIATION_START_SPIN_COLUMNS, "HDD Temperature_Celsius",
    ],
}
DEVIATION_CAUTION_MODELS = {"WDC WUH722016CLE6L4", "WDC WUH722626ALE6L4"}


def collect_first_failures(paths: list[Path]):
    first_failures = []
    for path in paths:
        for chunk in pd.read_csv(
            path, usecols=["date", "serial_number", "failure"],
            dtype={"serial_number": str, "failure": "int8"}, chunksize=500_000,
        ):
            failed = chunk.loc[chunk["failure"].eq(1)]
            first_failures.append(failed.groupby("serial_number")["date"].min())
        print(f"고장일 확인 완료 {path.name}", flush=True)
    first = pd.concat(first_failures).groupby(level=0).min()
    return pd.to_datetime(first, format="%Y-%m-%d")


def shifted_product_values(frame, product_columns):
    raw = frame[product_columns].to_numpy(dtype="float64")
    factors = np.where(np.isfinite(raw), np.abs(raw), 0.0)
    return np.log1p(factors).sum(axis=1)


def shifted_product_batches(daily_batches, product_columns):
    for date, frame in daily_batches:
        yield date, frame[["serial_number", "model"]].assign(
            **{SHIFTED_PRODUCT: shifted_product_values(frame, product_columns)}
        )


def fit_deviation_reference(values, count_columns):
    medians, standard_deviations, scales = [], [], []
    for column, is_count in zip(values.T, count_columns):
        observed = column[np.isfinite(column)]
        if len(observed):
            std = float(observed.std())
            medians.append(float(np.median(observed, overwrite_input=True)))
            standard_deviations.append(std)
            scales.append(1.0 if is_count and std == 0 else std)
        else:
            medians.append(None)
            standard_deviations.append(None)
            scales.append(None)
    return {"median": medians, "std": standard_deviations, "scale": scales}


def fit_deviation_models(daily_batches, product_columns, drives, train_drives, last_seen, first_failure, scratch_dir):
    is_train = np.zeros(len(drives), dtype=bool)
    is_train[train_drives] = True
    count_columns = [name.endswith("Count") for name in product_columns]
    model_files, model_counts = {}, {}

    # Keep all confirmed training controls on disk, then read one model and column at a time.
    with TemporaryDirectory(prefix="deviation_reference_", dir=scratch_dir) as directory:
        for date, frame in daily_batches:
            frame = frame.drop_duplicates("serial_number", keep="last")
            ids = drives.get_indexer(frame["serial_number"])
            if (ids < 0).any() or frame["model"].isna().any():
                raise ValueError(f"{date}에 디스크 번호나 모델명이 빈 행이 있습니다.")
            day = int(np.datetime64(date, "D").astype("int32"))
            controls = is_train[ids] & (first_failure[ids] > day + 7) & (last_seen[ids] >= day + 7)
            for model, rows in frame.loc[controls].groupby("model", sort=False):
                model_path = model_files.setdefault(model, Path(directory) / f"{len(model_files)}.bin")
                with model_path.open("ab") as batch_file:
                    rows[product_columns].to_numpy(dtype="float64").tofile(batch_file)
                model_counts[model] = model_counts.get(model, 0) + len(rows)
            if date[5:] in {"01-01", "04-01", "07-01", "10-01"}:
                print(f"{date}까지 기준 학습 행 {sum(model_counts.values()):,}개 수집", flush=True)
        if not model_files:
            raise ValueError("기준을 만들 수 있는 학습 HDD의 비고장 관측이 없습니다.")

        models = {}
        for model, model_path in model_files.items():
            row_count = model_counts[model]
            values = np.memmap(model_path, mode="r", dtype="float64", shape=(row_count, len(product_columns)))
            try:
                models[model] = {"rows": row_count, **fit_deviation_reference(values, count_columns)}
            finally:
                del values
            print(f"{model} 기준 확정 ({row_count:,}행)", flush=True)

    return {"features": list(product_columns), "horizon_days": 7, "training_drives": int(is_train.sum()), "models": models}


def save_deviation_reference(reference, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as output:
            temp_path = Path(output.name)
            json.dump(reference, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def deviation_product_terms(values, center, scale):
    valid = np.isfinite(values) & np.isfinite(center)
    distance = np.abs(values - center)
    # A constant non-count reference supports a change indicator, not a z-score.
    normalized = np.divide(
        distance, scale, out=(valid & (distance > 0)).astype("float64"),
        where=valid & (scale > 0),
    )
    return np.log1p(normalized), valid


def sum_deviation_product(terms, valid):
    score = terms.sum(axis=1)
    score[~valid.any(axis=1)] = np.nan
    return score


def deviation_shifted_product(values, center, scale):
    return sum_deviation_product(*deviation_product_terms(values, center, scale))


def transform_deviation_product(frame, reference):
    current = frame[reference["features"]].to_numpy(dtype="float64")
    scores = np.full(len(frame), np.nan)
    for model, positions in frame.groupby("model", sort=False).indices.items():
        model_reference = reference["models"].get(model)
        if model_reference is not None:
            center = np.asarray(model_reference["median"], dtype="float64")
            scale = np.asarray(model_reference["scale"], dtype="float64")
            scores[positions] = deviation_shifted_product(current[positions], center, scale)
    return scores


def deviation_product_batches(daily_batches, reference):
    for date, frame in daily_batches:
        frame = frame.drop_duplicates("serial_number", keep="last")
        scores = transform_deviation_product(frame, reference)
        yield date, frame[["serial_number", "model"]].assign(**{DEVIATION_SHIFTED_PRODUCT: scores})


def summarize_timeline_chunk(chunk, plot_columns, product_columns, first_failures, failure_window_days):
    if first_failures is None:
        highlighted = chunk["failure"].eq(1)
        background = chunk["failure"].eq(0)
    else:
        chunk = chunk.drop_duplicates(["date", "serial_number"], keep="last")
        days_until_failure = (
            chunk["serial_number"].map(first_failures) - pd.to_datetime(chunk["date"], format="%Y-%m-%d")
        ).dt.days
        highlighted = days_until_failure.between(1, failure_window_days)
        background = (days_until_failure.isna() | days_until_failure.gt(failure_window_days)) & chunk["failure"].eq(0)

    if SHIFTED_PRODUCT in plot_columns:
        chunk = chunk.assign(**{SHIFTED_PRODUCT: shifted_product_values(chunk, product_columns)})

    daily = chunk.loc[background].groupby(["model", "date"], sort=False)[plot_columns].quantile(QUANTILES)
    events = chunk.loc[highlighted, ["date", "model", *plot_columns]]
    return daily, events


def collect_timelines(paths: list[Path], *, failure_window_days=0, shifted_product_only=False,
                      include_shifted_product=True):
    if failure_window_days < 0:
        raise ValueError("고장 예측 기간은 0일 이상이어야 합니다.")
    smart_columns = read_smart_columns(paths)

    plot_columns = [] if shifted_product_only else smart_columns.copy()
    if shifted_product_only or (failure_window_days and include_shifted_product):
        plot_columns.append(SHIFTED_PRODUCT)
    product_columns = [name for name in smart_columns if name not in PRODUCT_EXCLUDED_COLUMNS]
    input_smart_columns = product_columns if shifted_product_only else smart_columns
    columns = ["date", "model", "failure", *input_smart_columns]
    dtypes = {"date": str, "model": str, "failure": "int8", **dict.fromkeys(input_smart_columns, "float64")}
    first_failures = None
    if failure_window_days:
        columns.append("serial_number")
        dtypes["serial_number"] = str
        first_failures = collect_first_failures(paths)

    daily = []
    failures = []
    total_rows = 0
    first_date = None
    last_date = None
    carry = pd.DataFrame()

    for path in paths:
        # 한 날짜가 청크 두 개에 걸리면 다음 청크와 합친 뒤 사분위수를 계산한다.
        with pd.read_csv(path, usecols=columns, dtype=dtypes, chunksize=500_000) as reader:
            for chunk in reader:
                if chunk.empty:
                    continue
                if not chunk["date"].is_monotonic_increasing or (
                    last_date is not None and chunk["date"].iat[0] < last_date
                ):
                    raise ValueError(f"날짜 오름차순으로 정렬된 CSV가 필요합니다: {path}")
                if first_date is None:
                    first_date = chunk["date"].iat[0]
                last_date = chunk["date"].iat[-1]
                total_rows += len(chunk)

                if not carry.empty:
                    chunk = pd.concat([carry, chunk], ignore_index=True)
                complete = chunk["date"].ne(last_date)
                carry = chunk.loc[~complete].copy()
                if complete.any():
                    summary, events = summarize_timeline_chunk(
                        chunk.loc[complete], plot_columns, product_columns, first_failures, failure_window_days,
                    )
                    daily.append(summary)
                    failures.append(events)

        print(f"읽기 완료: {path.name} (누적 {total_rows:,}행)", flush=True)

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    summary, events = summarize_timeline_chunk(
        carry, plot_columns, product_columns, first_failures, failure_window_days,
    )
    daily.append(summary)
    failures.append(events)
    daily = pd.concat(daily).rename_axis(index=["model", "date", "quantile"])
    return daily, pd.concat(failures), total_rows, pd.date_range(first_date, last_date)


def read_smart_columns(paths):
    header = pd.read_csv(paths[0], nrows=0).columns.tolist()
    smart_columns = [column for column in header if column.startswith("HDD ")]
    if not smart_columns:
        raise ValueError("HDD 이름으로 시작하는 SMART 열이 없습니다.")
    for path in paths[1:]:
        if pd.read_csv(path, nrows=0).columns.tolist() != header:
            raise ValueError(f"CSV 열 구성이 다릅니다: {path}")
    return smart_columns


def daily_outside_range(frame, smart_columns, background):
    current = frame[smart_columns].to_numpy(dtype="float64")
    flags = np.full(current.shape, -1, dtype="int8")
    if not background.any():
        return flags
    limits = frame.loc[background].groupby("model", sort=False)[smart_columns].quantile(PERSISTENCE_LIMITS)
    low = limits.xs(PERSISTENCE_LIMITS[0], level=-1).reindex(frame["model"]).to_numpy()
    high = limits.xs(PERSISTENCE_LIMITS[1], level=-1).reindex(frame["model"]).to_numpy()
    valid = np.isfinite(current) & np.isfinite(low) & np.isfinite(high)
    flags[valid] = ((current < low) | (current > high))[valid]
    return flags


def summarize_history_day(date, model_names, values, smart_columns, background, highlighted):
    rows = pd.DataFrame(values, columns=smart_columns)
    rows["model"] = model_names
    rows["date"] = date
    summary = rows.loc[background].groupby(["model", "date"], sort=False)[smart_columns].quantile(QUANTILES)
    return summary, rows.loc[highlighted]


def collect_history_timelines(daily_batches, smart_columns, drives, first_failure):
    width = len(smart_columns)
    raw_history = np.full((8, len(drives), width), np.nan, dtype="float64")
    raw_dates = np.full(8, -1, dtype="int32")
    flag_history = np.full((7, len(drives), width), -1, dtype="int8")
    flag_dates = np.full(7, -1, dtype="int32")
    summaries = {"delta": [], "persistence": []}
    events = {"delta": [], "persistence": []}
    first_date = last_date = None

    for date, frame in daily_batches:
        frame = frame.drop_duplicates("serial_number", keep="last")
        ids = drives.get_indexer(frame["serial_number"])
        if (ids < 0).any() or frame["model"].isna().any():
            raise ValueError(f"{date}에 디스크 번호나 모델명이 빈 행이 있습니다.")
        first_date = date if first_date is None else first_date
        last_date = date
        day = int(np.datetime64(date, "D").astype("int32"))
        lead = first_failure[ids] - day
        highlighted = (1 <= lead) & (lead <= 7)
        background = lead > 7
        current = frame[smart_columns].to_numpy(dtype="float64")

        prior_day = day - 7
        if raw_dates[prior_day % 8] == prior_day:
            delta = current - raw_history[prior_day % 8, ids]
        else:
            delta = np.full_like(current, np.nan)
        raw_slot = day % 8
        raw_history[raw_slot].fill(np.nan)
        raw_history[raw_slot, ids] = current
        raw_dates[raw_slot] = day

        flag_slot = day % 7
        flag_history[flag_slot].fill(-1)
        flag_history[flag_slot, ids] = daily_outside_range(frame, smart_columns, background)
        flag_dates[flag_slot] = day
        week = flag_history[flag_dates >= day - 6][:, ids]
        persistence = (week == 1).sum(axis=0).astype("float32")
        persistence[(week >= 0).sum(axis=0) < 7] = np.nan

        for name, values in (("delta", delta), ("persistence", persistence)):
            summary, highlighted_rows = summarize_history_day(
                date, frame["model"].to_numpy(), values, smart_columns, background, highlighted,
            )
            summaries[name].append(summary)
            events[name].append(highlighted_rows)
        if date[5:] in {"01-01", "04-01", "07-01", "10-01"}:
            print(f"{date}까지 7일 변화량·지속일수 집계", flush=True)

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    timelines = {
        name: (pd.concat(parts).rename_axis(index=["model", "date", "quantile"]), pd.concat(events[name]))
        for name, parts in summaries.items()
    }
    return timelines, pd.date_range(first_date, last_date)


def median_gap_for_day(history, history_dates, day, ids, *, batch_size=8_000):
    width = history.shape[1]
    gap = np.full((len(ids), width), np.nan, dtype="float64")
    recent_days = np.arange(day - 2, day + 1)
    reference_days = np.arange(day - 30, day - 6)
    recent_slots = recent_days % len(history_dates)
    reference_slots = reference_days % len(history_dates)
    recent_slots = recent_slots[history_dates[recent_slots] == recent_days]
    reference_slots = reference_slots[history_dates[reference_slots] == reference_days]
    if len(recent_slots) < 2 or len(reference_slots) < 12:
        return gap

    columns = np.arange(width)
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        batch_ids = ids[start:stop]
        recent = history[np.ix_(batch_ids, columns, recent_slots)]
        reference = history[np.ix_(batch_ids, columns, reference_slots)]
        valid = (np.count_nonzero(~np.isnan(recent), axis=2) >= 2) & (
            np.count_nonzero(~np.isnan(reference), axis=2) >= 12
        )
        if valid.any():
            batch_gap = gap[start:stop]
            batch_gap[valid] = nanmedian(recent[valid], axis=-1) - nanmedian(reference[valid], axis=-1)
    return gap


def collect_gap_series(daily_batches, smart_columns, drives, first_failure, *, include_level=False):
    history = np.full((len(drives), len(smart_columns), 31), np.nan, dtype="float64")
    history_dates = np.full(31, np.iinfo(np.int32).min, dtype="int32")
    series_names = ("median_gap", "level") if include_level else ("median_gap",)
    summaries = {name: [] for name in series_names}
    events = {name: [] for name in series_names}
    first_date = last_date = None

    for date, frame in daily_batches:
        frame = frame.drop_duplicates("serial_number", keep="last")
        ids = drives.get_indexer(frame["serial_number"])
        if (ids < 0).any() or frame["model"].isna().any():
            raise ValueError(f"{date}에 디스크 번호나 모델명이 빈 행이 있습니다.")
        first_date = date if first_date is None else first_date
        last_date = date
        day = int(np.datetime64(date, "D").astype("int32"))
        current = frame[smart_columns].to_numpy(dtype="float64")
        slot = day % len(history_dates)
        history[:, :, slot].fill(np.nan)
        history[ids, :, slot] = np.where(np.isfinite(current), current, np.nan)
        history_dates[slot] = day
        values = median_gap_for_day(history, history_dates, day, ids)

        lead = first_failure[ids] - day
        for name, series in zip(series_names, (values, current)):
            summary, highlighted_rows = summarize_history_day(
                date, frame["model"].to_numpy(), series, smart_columns, lead > 7, (1 <= lead) & (lead <= 7),
            )
            summaries[name].append(summary)
            events[name].append(highlighted_rows)
        if date[5:] in {"01-01", "04-01", "07-01", "10-01"}:
            print(f"{date}까지 중앙값 차이 집계", flush=True)

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    timelines = {
        name: (pd.concat(parts).rename_axis(index=["model", "date", "quantile"]), pd.concat(events[name]))
        for name, parts in summaries.items()
    }
    return timelines, pd.date_range(first_date, last_date)


def collect_median_gap_timelines(daily_batches, smart_columns, drives, first_failure):
    timelines, dates = collect_gap_series(daily_batches, smart_columns, drives, first_failure)
    return (*timelines["median_gap"], dates)


def save_plot(model, column, daily, failed, all_dates, path, *, failure_window_days=0, y_label=None,
              day_count=False, caution=False):
    fig, (ax, count_ax) = plt.subplots(
        2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={"height_ratios": [4, 1], "hspace": 0.12}
    )
    temp_path = None
    background_label = "Other observations" if failure_window_days else "Non-failure"
    event_label = f"Failure in next {failure_window_days} days" if failure_window_days else "Failure records with SMART value"
    try:
        if daily[0.5].notna().any():
            ax.fill_between(daily.index, daily[0.25], daily[0.75], color="#2563eb", alpha=0.17,
                            label=f"{background_label} IQR")
            ax.plot(daily.index, daily[0.5], color="#1d4ed8", linewidth=1.35, label=f"{background_label} median")
        else:
            ax.text(0.5, 0.55, "No recorded background values", ha="center", va="center", transform=ax.transAxes)

        valid_failures = failed.dropna(subset=[column])
        ax.scatter(valid_failures["date"], valid_failures[column], color="#dc2626", s=22, alpha=0.85,
                   zorder=3, label=event_label)
        counts = failed.groupby("date").size()
        count_ax.bar(counts.index, counts, width=2, color="#dc2626", alpha=0.8)
        count_ax.set_ylim(0, max(1, counts.max() if not counts.empty else 0) * 1.25)
        count_ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=3))

        title_suffix = "  [interpret with caution]" if caution else ""
        ax.set_title(f"{model}  |  {column}{title_suffix}", loc="left", fontsize=13, fontweight="bold")
        default_label = "SMART raw value"
        if column == SHIFTED_PRODUCT:
            default_label = "Log shifted product"
        elif column.startswith(DEVIATION_SHIFTED_PRODUCT):
            default_label = "Log shifted product of deviations"
        ax.set_ylabel(y_label or default_label)
        if day_count:
            ax.set_ylim(-0.3, 7.3)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        count_ax.set_ylabel("Positive rows" if failure_window_days else "Failures")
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


def render_timelines(paths, output_dir, *, failure_window_days=0, shifted_product_only=False,
                     include_shifted_product=True):
    daily, failures, total_rows, all_dates = collect_timelines(
        paths, failure_window_days=failure_window_days, shifted_product_only=shifted_product_only,
        include_shifted_product=include_shifted_product,
    )
    print(f"{total_rows:,}행, 강조 관측 {len(failures):,}행", flush=True)
    export_timelines(daily, failures, all_dates, output_dir, failure_window_days=failure_window_days)


def export_timelines(daily, failures, all_dates, output_dir, *, failure_window_days=0, y_label=None,
                     day_count=False, caution_models=()):
    models = sorted(set(daily.index.get_level_values("model")) | set(failures["model"]))
    failures = failures.assign(date=pd.to_datetime(failures["date"]))
    for model in models:
        model_dir = output_dir / re.sub(r"[^a-zA-Z0-9]+", "_", model).strip("_")
        model_dir.mkdir(parents=True, exist_ok=True)
        model_daily = daily.reindex([model], level="model").droplevel("model")
        model_failed = failures.loc[failures["model"].eq(model)]
        for column in daily.columns:
            curve = model_daily[column].unstack("quantile").reindex(columns=QUANTILES)
            curve.index = pd.to_datetime(curve.index)
            curve = curve.reindex(all_dates)
            filename = re.sub(r"[^a-zA-Z0-9]+", "_", column).strip("_") + ".png"
            save_plot(
                model, column, curve, model_failed, all_dates, model_dir / filename,
                failure_window_days=failure_window_days, y_label=y_label, day_count=day_count,
                caution=model in caution_models,
            )
        print(f"저장 완료: {model_dir} ({len(daily.columns)}장, 강조 관측 {len(model_failed):,}행)", flush=True)


def render_history_timelines(daily_batches, smart_columns, drives, first_failure, delta_dir, persistence_dir):
    timelines, dates = collect_history_timelines(daily_batches, smart_columns, drives, first_failure)
    export_timelines(
        *timelines["delta"], dates, delta_dir,
        failure_window_days=7, y_label="Today minus 7 days ago",
    )
    export_timelines(
        *timelines["persistence"], dates, persistence_dir,
        failure_window_days=7, y_label="Days outside model/date P5–P95", day_count=True,
    )


def render_median_gap_timelines(daily_batches, smart_columns, drives, first_failure, output_dir):
    daily, failures, dates = collect_median_gap_timelines(daily_batches, smart_columns, drives, first_failure)
    export_timelines(
        daily, failures, dates, output_dir, failure_window_days=7,
        y_label="Median (last 3 days) minus median (7–30 days ago)",
    )


def render_deviation_product_timelines(
    daily_batches, drives, first_failure, reference, level_dir, median_gap_dir,
):
    product_batches = deviation_product_batches(daily_batches, reference)
    timelines, dates = collect_gap_series(
        product_batches, [DEVIATION_SHIFTED_PRODUCT], drives, first_failure, include_level=True,
    )
    export_timelines(
        *timelines["level"], dates, level_dir, failure_window_days=7,
        y_label="Log shifted product of deviations", caution_models=DEVIATION_CAUTION_MODELS,
    )
    export_timelines(
        *timelines["median_gap"], dates, median_gap_dir, failure_window_days=7,
        y_label="Recent minus earlier median deviation score", caution_models=DEVIATION_CAUTION_MODELS,
    )


def select_deviation_reference(reference, columns):
    positions = [reference["features"].index(column) for column in columns]
    return {
        "features": columns,
        "models": {
            model: {key: [stats[key][i] for i in positions] for key in ("median", "scale")}
            for model, stats in reference["models"].items()
        },
    }


def product_boxplot_batches(daily_batches, reference, *, include_timeline_values=False):
    features = reference["features"]
    variants = reference["variants"]
    column_positions = [[features.index(name) for name in subset] for subset in variants.values()]
    raw_factors = [name for name in features if name not in PRODUCT_EXCLUDED_COLUMNS]

    for date, frame in daily_batches:
        frame = frame.drop_duplicates("serial_number", keep="last")
        current = frame[features].to_numpy(dtype="float64")
        scores = np.full((len(frame), len(variants)), np.nan)
        for model, positions in frame.groupby("model", sort=False).indices.items():
            model_reference = reference["models"].get(model)
            if model_reference is None:
                continue
            center = np.asarray(model_reference["median"], dtype="float64")
            scale = np.asarray(model_reference["scale"], dtype="float64")
            terms, valid = deviation_product_terms(current[positions], center, scale)
            for index, selected in enumerate(column_positions):
                scores[positions, index] = sum_deviation_product(terms[:, selected], valid[:, selected])
        plot_data = dict(zip(variants, scores.T))
        output_columns = ["serial_number", "model"]
        if include_timeline_values:
            output_columns.extend(features)
            plot_data[SHIFTED_PRODUCT] = shifted_product_values(frame, raw_factors)
        yield date, frame[output_columns].assign(**plot_data)


def target_timeline_recorder(plot_columns, output_dir, *, failure_window_days):
    summaries, events, dates = [], [], []

    def record_day(date, frame, positive, negative):
        summary, highlighted = summarize_history_day(
            date, frame["model"].to_numpy(), frame[plot_columns].to_numpy(),
            plot_columns, negative, positive,
        )
        summaries.append(summary)
        events.append(highlighted)
        dates.append(date)

    def save():
        daily = pd.concat(summaries).rename_axis(index=["model", "date", "quantile"])
        export_timelines(
            daily, pd.concat(events), pd.date_range(dates[0], dates[-1]), output_dir,
            failure_window_days=failure_window_days, caution_models=DEVIATION_CAUTION_MODELS,
        )

    return record_day, save


def render_deviation_variant_timelines(daily_batches, drives, first_failure, reference, output_dir):
    variants = reference["variants"]
    columns = list(variants)
    variant_references = [select_deviation_reference(reference, features) for features in variants.values()]
    summaries, events = [], []
    first_date = last_date = None

    for date, frame in daily_batches:
        frame = frame.drop_duplicates("serial_number", keep="last")
        ids = drives.get_indexer(frame["serial_number"])
        if (ids < 0).any() or frame["model"].isna().any():
            raise ValueError(f"{date}에 디스크 번호나 모델명이 빈 행이 있습니다.")
        first_date = date if first_date is None else first_date
        last_date = date
        day = int(np.datetime64(date, "D").astype("int32"))
        lead = first_failure[ids] - day
        scores = np.column_stack([transform_deviation_product(frame, variant) for variant in variant_references])
        summary, highlighted = summarize_history_day(
            date, frame["model"].to_numpy(), scores, columns, lead > 7, (1 <= lead) & (lead <= 7),
        )
        summaries.append(summary)
        events.append(highlighted)
        if date[5:] in {"01-01", "04-01", "07-01", "10-01"}:
            print(f"{date}까지 보정곱 두 버전 집계", flush=True)

    if first_date is None:
        raise ValueError("입력 CSV에 관측 행이 없습니다.")
    daily = pd.concat(summaries).rename_axis(index=["model", "date", "quantile"])
    export_timelines(
        daily, pd.concat(events), pd.date_range(first_date, last_date), output_dir, failure_window_days=7,
        y_label="Log shifted product of deviations", caution_models=DEVIATION_CAUTION_MODELS,
    )


def main():
    parser = argparse.ArgumentParser(description="Western Digital 모델별 SMART 시계열을 PNG로 저장합니다.")
    parser.add_argument("--input", nargs="+", type=Path, default=INPUT_FILES, help="날짜순으로 정렬된 입력 CSV")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--failure-window-days", type=int, default=0, help="고장 전 강조 범위, 기본값 0은 고장 당일")
    plot_mode = parser.add_mutually_exclusive_group()
    plot_mode.add_argument("--shifted-product-only", action="store_true", help="보정곱 그래프만 저장")
    plot_mode.add_argument("--raw-only", action="store_true", help="원본 SMART 열별 그래프만 저장")
    args = parser.parse_args()

    default_output_dir = (
        EDA_DIR / f"model_smart_timelines_{args.failure_window_days}d"
        if args.failure_window_days else OUTPUT_DIR
    )
    if args.raw_only:
        default_output_dir = default_output_dir.with_name(f"{default_output_dir.name}_raw_only")

    render_timelines(
        args.input, args.output_dir or default_output_dir, failure_window_days=args.failure_window_days,
        shifted_product_only=args.shifted_product_only, include_shifted_product=not args.raw_only,
    )


if __name__ == "__main__":
    main()
