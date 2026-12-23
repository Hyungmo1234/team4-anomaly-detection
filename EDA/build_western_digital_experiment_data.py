"""Build past-only features and seven-day labels from both Western Digital CSVs."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "EDA" / "western_digital_experiments"
INPUTS = [
    ROOT / "dataset" / f"{period}_Western_Digital_preprocessed_renamed_columns_removed.csv"
    for period in ("2025_Q2-Q4", "2026_Q1-Q3")
]
SPLIT_ENDS = ["2025-09-30", "2025-12-31", "2026-09-30"]
KEYS = ["date", "serial_number", "model", "failure", "datacenter", "cluster_id", "vault_id"]
PENDING = "HDD Current Pending Sector Count"
REALLOCATED = "HDD Reallocated Sectors Count"
TEMP = "HDD Temperature_Celsius"
HOURS = "HDD Power_On_Hours"
RAW = [PENDING, REALLOCATED, "HDD Uncorrectable Sector Count", "HDD Raw_Read_Error_Rate", HOURS, TEMP]
HISTORY = ["pending_d1", "pending_d7", "reallocated_d1", "reallocated_d7", "pending_positive_days_7d",
           "pending_observed_days_7d", "temperature_above_past_7d_median"]
PEER = ["pending_d7_above_model_peers", "model_peer_count"]
LOCATION = ["pending_d7_above_vault_peers", "vault_peer_count"]
META = ["drive", "day", "split", "label", "lead_days", "model", "center"]


def day_number(value):
    return int(np.datetime64(value, "D").astype("int32"))


def lifetime_index():
    observed, failed, counts = [], [], []
    for path in INPUTS:
        count = 0
        for chunk in pd.read_csv(path, usecols=["serial_number", "date", "failure"], chunksize=600_000):
            observed.append(chunk.groupby("serial_number")["date"].max())
            positives = chunk.loc[chunk["failure"].eq(1)]
            failed.append(positives.groupby("serial_number")["date"].min())
            count += len(chunk)
        counts.append(count)
        print(f"Indexed {count:,} rows: {path.name}", flush=True)
    latest = pd.concat(observed).groupby(level=0).max()
    first_failure = pd.concat(failed).groupby(level=0).min().reindex(latest.index)
    last_day = latest.to_numpy(dtype="datetime64[D]").astype("int32")
    fail_day = first_failure.fillna("2099-12-31").to_numpy(dtype="datetime64[D]").astype("int32")
    return latest.index, last_day, fail_day, counts


def daily_frames(smart):
    carry = pd.DataFrame()
    last = ""
    for path in INPUTS:
        dtypes = {column: "float32" for column in smart}
        with pd.read_csv(path, usecols=KEYS + smart, dtype=dtypes, chunksize=400_000) as reader:
            for chunk in reader:
                if not chunk.date.is_monotonic_increasing or chunk.date.iat[0] < last:
                    raise ValueError(f"Input is not in date order: {path}")
                last = chunk.date.iat[-1]
                if not carry.empty:
                    chunk = pd.concat([carry, chunk], ignore_index=True)
                complete = chunk.date.ne(last)
                for date, day in chunk.loc[complete].groupby("date", sort=False):
                    yield date, day
                carry = chunk.loc[~complete].copy()
    if not carry.empty:
        yield last, carry


def peer_difference(values, keys, minimum):
    """Exact leave-one-out median among peers with usable changes on this date."""
    result = np.full(len(values), np.nan, dtype="float32")
    codes, groups = pd.factorize(keys)
    valid = np.flatnonzero(np.isfinite(values) & (codes >= 0))
    counts = np.bincount(codes[valid], minlength=len(groups))
    peer_count = np.where(codes >= 0, np.r_[counts, 0][codes] - np.isin(np.arange(len(values)), valid), 0)
    order = valid[np.lexsort((values[valid], codes[valid]))]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    if len(order):
        code = codes[order]
        size = counts[code] - 1
        usable = size >= minimum
        order, code, size = order[usable], code[usable], size[usable]
        if len(order):
            rank = np.flatnonzero(usable) - starts[code]
            lo, hi = (size - 1) // 2, size // 2
            ordered_values = values[valid[np.lexsort((values[valid], codes[valid]))]]
            left = ordered_values[starts[code] + lo + (rank <= lo)]
            right = ordered_values[starts[code] + hi + (rank <= hi)]
            result[order] = values[order] - (left + right) / 2
    return result, peer_count.astype("float32")


def history_features(ring, dates, now, ids, current):
    prior = [ring[old % 8, ids] if dates[old % 8] == old else np.full_like(current, np.nan)
             for old in range(now - 7, now)]
    values = np.stack(prior)
    week = np.concatenate([values[1:], current[None, ...]], axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        past_temp = np.nanmedian(values[:, :, 2], axis=0)
    result = np.column_stack([
        current[:, 0] - values[-1, :, 0], current[:, 0] - values[0, :, 0],
        current[:, 1] - values[-1, :, 1], current[:, 1] - values[0, :, 1],
        (week[:, :, 0] > 0).sum(axis=0), np.isfinite(week[:, :, 0]).sum(axis=0),
        current[:, 2] - past_temp,
    ]).astype("float32")
    slot = now % 8
    ring[slot].fill(np.nan)
    ring[slot, ids] = current
    dates[slot] = now
    return result


def register(values, lookup):
    return np.fromiter((lookup.setdefault(value, len(lookup)) for value in values), dtype="int32", count=len(values))


def main(output=OUTPUT, split_dates=SPLIT_ENDS):
    output.mkdir(exist_ok=True)
    header = pd.read_csv(INPUTS[0], nrows=0).columns.tolist()
    if any(pd.read_csv(path, nrows=0).columns.tolist() != header for path in INPUTS):
        raise ValueError("Input headers differ")
    smart = [col for col in header if col.startswith("HDD ")]
    features = smart + HISTORY + PEER + LOCATION
    drives, observed, failures, input_counts = lifetime_index()
    allocation = sum(input_counts)
    matrix = np.lib.format.open_memmap(output / "features.npy", mode="w+", dtype="float32", shape=(allocation, len(features)))
    meta = np.lib.format.open_memmap(output / "rows.npy", mode="w+", dtype="int32", shape=(allocation, len(META)))
    ring = np.full((8, len(drives), 3), np.nan, dtype="float32")
    ring_dates = np.full(8, -1, dtype="int32")
    models, centers = {}, {}
    counts = {key: 0 for key in ("eligible", "after_or_on_failure", "split_boundary", "insufficient_followup", "duplicates")}
    used = 0
    split_ends = np.array([day_number(value) for value in split_dates])

    for date, daily in daily_frames(smart):
        unique = daily.drop_duplicates("serial_number", keep="last")
        counts["duplicates"] += len(daily) - len(unique)
        if unique["serial_number"].isna().any() or unique["model"].isna().any():
            raise ValueError(f"Missing serial or model on {date}")
        now = day_number(date)
        split = int(np.searchsorted(split_ends, now))
        ids = drives.get_indexer(unique["serial_number"])
        if (ids < 0).any():
            raise ValueError(f"Unindexed serial on {date}")
        after_failure = failures[ids] <= now
        boundary = np.full(len(ids), now + 7 > split_ends[split]) & ~after_failure
        positive = (failures[ids] > now) & (failures[ids] <= now + 7)
        censored = ~after_failure & ~boundary & ~positive & (observed[ids] < now + 7)
        eligible = ~(after_failure | boundary | censored)
        for name, mask in (("after_or_on_failure", after_failure), ("split_boundary", boundary),
                           ("insufficient_followup", censored), ("eligible", eligible)):
            counts[name] += int(mask.sum())

        model = register(unique["model"], models)
        center = register(unique["datacenter"].fillna("(missing)"), centers)
        historical = history_features(ring, ring_dates, now, ids, unique[[PENDING, REALLOCATED, TEMP]].to_numpy(dtype="float32"))
        pending_delta = np.where(after_failure, np.nan, historical[:, HISTORY.index("pending_d7")])
        peers = peer_difference(pending_delta, model, minimum=20)
        vault_key = unique.groupby(["datacenter", "cluster_id", "vault_id"], dropna=True).ngroup().to_numpy()
        vault_peers = peer_difference(pending_delta, vault_key, minimum=20)
        end = used + int(eligible.sum())
        matrix[used:end] = np.column_stack([unique[smart].to_numpy(dtype="float32"), historical, *peers, *vault_peers])[eligible]
        lead = np.where(positive, failures[ids] - now, 0)
        meta[used:end] = np.column_stack([ids, np.full(len(ids), now), np.full(len(ids), split), positive, lead, model, center])[eligible]
        used = end
        if date.endswith("-01"):
            print(f"Prepared through {date}: {used:,} eligible rows", flush=True)

    matrix.flush()
    meta.flush()
    assert sum(counts.values()) == allocation
    info = {"features": features, "metadata": META, "used_rows": used, "inputs": input_counts,
            "split_ends": split_dates, "models": models, "centers": centers, "exclusions": counts}
    (output / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {used:,} eligible rows: {counts}", flush=True)


if __name__ == "__main__":
    main()
