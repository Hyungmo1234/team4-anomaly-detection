"""Align additional causal SMART history and location features to the existing experiment rows."""

import json

import numpy as np
import pandas as pd

from build_western_digital_experiment_data import INPUTS, OUTPUT, PENDING, REALLOCATED


OUT = OUTPUT.parent / "western_digital_followup"
ENSEMBLE = OUTPUT.parent / "western_digital_ensemble"
LOCATION_KEYS = ["datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num"]
LOCATION_LEVELS = ["cluster", "vault", "pod", "slot"]
PERSISTENCE = [f"{prefix}_{name}" for prefix in ("pending", "reallocated") for name in
               ("d14", "d30", "positive_fraction30", "observed30", "increase_days30", "days_since_increase30", "acceleration")]
CONTEXT = ["capacity_bytes", "is_legacy_format"]


def daily_frames():
    carry = pd.DataFrame()
    cols = ["date", "serial_number", PENDING, REALLOCATED, *CONTEXT, *LOCATION_KEYS]
    for fp in INPUTS:
        with pd.read_csv(fp, usecols=cols, chunksize=400_000, dtype={key: "string" for key in LOCATION_KEYS}) as reader:
            for chunk in reader:
                if not chunk.date.is_monotonic_increasing or (not carry.empty and chunk.date.iat[0] < carry.date.iat[-1]):
                    raise ValueError(f"Unsorted dates: {fp}")
                if not carry.empty:
                    chunk = pd.concat([carry, chunk], ignore_index=True)
                last = chunk.date.iat[-1]
                complete = chunk.date.ne(last)
                yield from chunk.loc[complete].groupby("date", sort=False)
                carry = chunk.loc[~complete].copy()
    if not carry.empty:
        yield carry.date.iat[0], carry


def summarize_history(history, current):
    """Rows of history are exact calendar offsets D-30 through D-1."""
    combined = np.concatenate([history, current[None]], axis=0)
    changes = np.diff(combined, axis=0)
    observed = np.isfinite(combined[1:]).sum(axis=0)
    positive_fraction = np.divide((combined[1:] > 0).sum(axis=0), observed,
                                  out=np.full(current.shape, np.nan, dtype="float32"), where=observed > 0)
    increases = changes > 0
    last = np.where(increases, np.arange(29, -1, -1)[:, None, None], 30).min(axis=0).astype("float32")
    last[last == 30] = np.nan
    recent, previous = changes[-7:], changes[-28:-7]
    n1, n2 = np.isfinite(recent).sum(axis=0), np.isfinite(previous).sum(axis=0)
    m1 = np.divide(np.nansum(recent, axis=0), n1, out=np.full(current.shape, np.nan, dtype="float32"), where=n1 >= 3)
    m2 = np.divide(np.nansum(previous, axis=0), n2, out=np.full(current.shape, np.nan, dtype="float32"), where=n2 >= 7)
    features = [current - history[-14], current - history[0], positive_fraction, observed,
                increases.sum(axis=0), last, m1 - m2]
    return np.column_stack([value[:, i] for i in range(2) for value in features]).astype("float32")


def main():
    OUT.mkdir(exist_ok=True)
    meta = json.loads((OUTPUT / "dataset_info.json").read_text(encoding="utf-8"))
    rows = np.load(OUTPUT / "rows.npy", mmap_mode="r")[:meta["used_rows"]]
    registry = pd.read_csv(ENSEMBLE / "drive_registry.csv", dtype={"serial_number": str}).sort_values("drive_key")
    assert np.array_equal(registry.drive_key.to_numpy(), np.arange(len(registry)))
    keys = pd.Index(registry.serial_number)
    timeline = np.full((31, len(keys), 2), np.nan, dtype="float32")
    slots = np.full(31, -1, dtype="int32")
    eligible_dates = np.array(rows[:, 1], copy=True)
    output = np.lib.format.open_memmap(OUT / "history_context.npy", mode="w+", dtype="float32",
                                       shape=(len(rows), len(PERSISTENCE + CONTEXT)))
    topology = np.lib.format.open_memmap(OUT / "topology.npy", mode="w+", dtype="int32",
                                         shape=(len(rows), len(LOCATION_LEVELS)))
    codebooks = [dict() for _ in LOCATION_LEVELS]
    processed = 0
    for date, day in daily_frames():
        now = int(np.datetime64(date, "D").astype("int32"))
        day = day.drop_duplicates("serial_number", keep="last").set_index("serial_number")
        ids = keys.get_indexer(day.index)
        if (ids < 0).any():
            raise ValueError(f"Unindexed drive on {date}")
        start, end = eligible_dates.searchsorted([now, now + 1])
        if start < end:
            wanted = rows[start:end, 0]
            selected = day.loc[keys[wanted]]
            history = np.stack([timeline[d % 31, wanted] if slots[d % 31] == d else
                                np.full((len(wanted), 2), np.nan, dtype="float32") for d in range(now - 30, now)])
            current = selected[[PENDING, REALLOCATED]].to_numpy(dtype="float32")
            output[start:end] = np.column_stack([summarize_history(history, current), selected[CONTEXT].to_numpy(dtype="float32")])
            encoded = []
            for depth, lookup in enumerate(codebooks, start=2):
                prefix = selected[LOCATION_KEYS[:depth]]
                valid = prefix.notna().all(axis=1).to_numpy()
                codes = np.full(len(selected), -1, dtype="int32")
                codes[valid] = [lookup.setdefault(value, len(lookup)) for value in prefix.loc[valid].itertuples(index=False, name=None)]
                encoded.append(codes)
            topology[start:end] = np.column_stack(encoded)
            processed += end - start
        slot = now % 31
        timeline[slot].fill(np.nan)
        timeline[slot, ids] = day[[PENDING, REALLOCATED]].to_numpy(dtype="float32")
        slots[slot] = now
        if date.endswith("-01"):
            print(f"{date}: {processed:,} rows aligned", flush=True)
    assert processed == len(rows)
    output.flush()
    topology.flush()
    (OUT / "feature_manifest.json").write_text(json.dumps({"rows": int(processed), "columns": PERSISTENCE + CONTEXT,
          "location_levels": LOCATION_LEVELS, "location_cardinalities": [len(book) for book in codebooks]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
