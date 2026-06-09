from __future__ import annotations

import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from dataset_configs import DATASET_CONFIGS, get_sample_length


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "datasets_unprocessed"
OUT_ROOT = PROJECT_ROOT / "datasets"

METRO_FAILURE_WINDOWS = {
    "Leak_1": ("2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    "Leak_2": ("2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    "Leak_3": ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    "Leak_4": ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
}


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def compute_split_index(total_count: int, query_ratio: float) -> int:
    if total_count <= 1:
        return total_count

    query_count = max(1, int(round(total_count * query_ratio)))
    query_count = min(query_count, total_count - 1)
    return total_count - query_count


def parse_nasa_start_time(value: str) -> pd.Timestamp:
    numbers = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", str(value), flags=re.IGNORECASE)
    if len(numbers) < 6:
        return pd.NaT

    year = int(float(numbers[0]))
    month = int(float(numbers[1]))
    day = int(float(numbers[2]))
    hour = int(float(numbers[3]))
    minute = int(float(numbers[4]))
    seconds_float = float(numbers[5])
    second = int(seconds_float)
    microsecond = int(round((seconds_float - second) * 1_000_000))

    try:
        return pd.Timestamp(
            year=year,
            month=month,
            day=day,
            hour=hour,
            minute=minute,
            second=second,
            microsecond=microsecond,
        )
    except ValueError:
        return pd.NaT


def append_sample(split_frames: dict[str, list[pd.DataFrame]], split: str, sample_id: str, df_sample: pd.DataFrame) -> None:
    df_out = df_sample.copy()
    df_out.insert(0, "sample_id", sample_id)
    split_frames[split].append(df_out)


def write_split_csv(split_frames: dict[str, list[pd.DataFrame]], split: str, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    file_name = "kb.csv" if split == "KB" else "query.csv"
    file_path = target_dir / file_name

    frames = split_frames.get(split, [])
    if not frames:
        pd.DataFrame(columns=["sample_id", "time"]).to_csv(file_path, index=False)
        return 0

    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_csv(file_path, index=False)
    return int(df_all["sample_id"].nunique())


def build_nasa_dataset() -> None:
    dataset_cfg = DATASET_CONFIGS["Battery"]
    dataset_name = "NASA_battery"
    seq_length = get_sample_length(dataset_cfg)
    query_ratio = float(dataset_cfg["query_ratio"])
    raw_dir = RAW_ROOT / "NASA_battery_aging" / "cleaned_dataset"
    out_dir = OUT_ROOT / dataset_name
    kb_dir = out_dir / "KB"
    query_dir = out_dir / "Query"

    print(f"\nBuilding {dataset_name}...")
    reset_dir(out_dir)
    kb_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = raw_dir / "metadata.csv"
    data_dir = raw_dir / "data"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing NASA metadata: {metadata_path}")

    df_meta = pd.read_csv(metadata_path)
    df_meta["Capacity"] = pd.to_numeric(df_meta["Capacity"], errors="coerce")
    df_meta = df_meta[(df_meta["type"] == "discharge") & df_meta["Capacity"].notnull()].copy()
    df_meta["sample_start"] = df_meta["start_time"].apply(parse_nasa_start_time)
    df_meta = df_meta[df_meta["sample_start"].notnull()].copy()

    split_map: dict[int, str] = {}
    for battery_id, df_battery in df_meta.groupby("battery_id"):
        df_sorted = df_battery.sort_values("sample_start").reset_index(drop=True)
        split_idx = compute_split_index(len(df_sorted), query_ratio=query_ratio)
        for order_idx, row in df_sorted.iterrows():
            split_map[int(row["uid"])] = "KB" if order_idx < split_idx else "Query"

    split_frames: dict[str, list[pd.DataFrame]] = {"KB": [], "Query": []}
    valid_rows = df_meta.sort_values(["battery_id", "sample_start", "uid"]).reset_index(drop=True)

    for row in tqdm(valid_rows.itertuples(index=False), total=len(valid_rows), desc="NASA"):
        csv_path = data_dir / row.filename
        if not csv_path.exists():
            continue

        try:
            df_cycle = pd.read_csv(csv_path)
        except Exception:
            continue

        cols = ["Time", "Voltage_measured", "Temperature_measured", "Current_measured"]
        if not all(col in df_cycle.columns for col in cols):
            continue

        df_cycle = df_cycle[cols].dropna().copy()
        if len(df_cycle) < 2:
            continue

        df_cycle = df_cycle.sort_values("Time").drop_duplicates(subset="Time")
        if len(df_cycle) < 2:
            continue

        x_raw = df_cycle["Time"].to_numpy(dtype=float)
        x_new = np.linspace(float(x_raw.min()), float(x_raw.max()), seq_length)
        sample_start = pd.Timestamp(row.sample_start)
        time_col = sample_start + pd.to_timedelta(x_new, unit="s")

        df_out = pd.DataFrame(
            {
                "time": time_col,
                "Voltage_measured": np.interp(x_new, x_raw, df_cycle["Voltage_measured"].to_numpy(dtype=float)),
                "Temperature_measured": np.interp(
                    x_new, x_raw, df_cycle["Temperature_measured"].to_numpy(dtype=float)
                ),
                "Current_measured": np.interp(
                    x_new, x_raw, df_cycle["Current_measured"].to_numpy(dtype=float)
                ),
            }
        )

        split = split_map.get(int(row.uid), "KB")
        sample_id = f"battery_{row.battery_id}_uid_{int(row.uid):05d}"
        append_sample(split_frames, split, sample_id, df_out)

    kb_count = write_split_csv(split_frames, "KB", kb_dir)
    query_count = write_split_csv(split_frames, "Query", query_dir)
    print(f"Saved {dataset_name}: KB={kb_count}, Query={query_count}")


def build_uci_dataset() -> None:
    dataset_cfg = DATASET_CONFIGS["UCI"]
    dataset_name = "Hydraulic_system"
    seq_length = get_sample_length(dataset_cfg)
    query_ratio = float(dataset_cfg["query_ratio"])
    raw_dir = RAW_ROOT / "UCI_hydralic_system"
    out_dir = OUT_ROOT / dataset_name
    kb_dir = out_dir / "KB"
    query_dir = out_dir / "Query"

    print(f"\nBuilding {dataset_name}...")
    reset_dir(out_dir)
    kb_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    profile = np.loadtxt(raw_dir / "profile.txt")
    valve_states = profile[:, 1]
    stable_flags = profile[:, 4]
    valid_indices = np.where(stable_flags == 0)[0]
    split_idx = compute_split_index(len(valid_indices), query_ratio=query_ratio)

    ts1 = np.loadtxt(raw_dir / "TS1.txt")
    vs1 = np.loadtxt(raw_dir / "VS1.txt")
    se = np.loadtxt(raw_dir / "SE.txt")
    ps1_raw = np.loadtxt(raw_dir / "PS1.txt")
    if ps1_raw.shape[1] % seq_length != 0:
        raise ValueError(
            f"UCI PS1 length {ps1_raw.shape[1]} cannot be evenly downsampled to sample_length={seq_length}."
        )
    ps1 = ps1_raw.reshape(len(profile), seq_length, -1).mean(axis=2)

    base_time = pd.Timestamp("2024-01-01 00:00:00")
    split_frames: dict[str, list[pd.DataFrame]] = {"KB": [], "Query": []}

    for order_idx, cycle_idx in enumerate(tqdm(valid_indices, desc="UCI")):
        split = "KB" if order_idx < split_idx else "Query"
        sample_start = base_time + pd.to_timedelta(order_idx * seq_length, unit="s")
        time_col = pd.date_range(start=sample_start, periods=seq_length, freq="s")

        df_out = pd.DataFrame(
            {
                "time": time_col,
                "TS1": ts1[cycle_idx],
                "VS1": vs1[cycle_idx],
                "SE": se[cycle_idx],
                "PS1": ps1[cycle_idx],
            }
        )

        sample_id = f"cycle_{int(cycle_idx):05d}"
        append_sample(split_frames, split, sample_id, df_out)

    kb_count = write_split_csv(split_frames, "KB", kb_dir)
    query_count = write_split_csv(split_frames, "Query", query_dir)
    print(f"Saved {dataset_name}: KB={kb_count}, Query={query_count}")


def flush_metro_segments(
    df_stream: pd.DataFrame,
    split: str,
    tag: str,
    split_frames: dict[str, list[pd.DataFrame]],
    counters: dict[tuple[str, str], int],
    seq_length: int,
) -> None:
    if df_stream.empty:
        return

    df_stream = df_stream.sort_values("timestamp").reset_index(drop=True)
    usable_len = (len(df_stream) // seq_length) * seq_length
    if usable_len == 0:
        return

    for start_idx in range(0, usable_len, seq_length):
        segment = df_stream.iloc[start_idx : start_idx + seq_length].copy()
        if segment["Motor_current"].max() <= 5.0:
            continue

        counters[(split, tag)] += 1
        counter = counters[(split, tag)]
        sample_id = f"{tag.lower()}_{counter:06d}"
        df_out = segment.rename(columns={"timestamp": "time"})
        df_out = df_out[["time", "TP2", "Motor_current", "Oil_temperature"]].rename(
            columns={"Motor_current": "Motor_Current", "Oil_temperature": "Oil_Temperature"}
        )
        append_sample(split_frames, split, sample_id, df_out)


def build_metro_dataset() -> None:
    dataset_cfg = DATASET_CONFIGS["Metro"]
    dataset_name = "metropt3"
    seq_length = get_sample_length(dataset_cfg)
    raw_dir = RAW_ROOT / "metropt3"
    out_dir = OUT_ROOT / dataset_name
    kb_dir = out_dir / "KB"
    query_dir = out_dir / "Query"

    print(f"\nBuilding {dataset_name}...")
    reset_dir(out_dir)
    kb_dir.mkdir(parents=True, exist_ok=True)
    query_dir.mkdir(parents=True, exist_ok=True)

    data_path = raw_dir / "MetroPT3(AirCompressor).csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing MetroPT3 source file: {data_path}")

    failure_windows = {
        key: (pd.Timestamp(start), pd.Timestamp(end))
        for key, (start, end) in METRO_FAILURE_WINDOWS.items()
    }

    query_healthy_start = pd.Timestamp("2020-04-01 00:00:00")
    query_healthy_end = pd.Timestamp("2020-04-15 00:00:00")
    kb_end = pd.Timestamp("2020-04-01 00:00:00")

    buffers = {
        "KB": pd.DataFrame(columns=["timestamp", "TP2", "Motor_current", "Oil_temperature"]),
        "Healthy": pd.DataFrame(columns=["timestamp", "TP2", "Motor_current", "Oil_temperature"]),
        **{name: pd.DataFrame(columns=["timestamp", "TP2", "Motor_current", "Oil_temperature"]) for name in failure_windows},
    }
    counters: dict[tuple[str, str], int] = defaultdict(int)
    split_frames: dict[str, list[pd.DataFrame]] = {"KB": [], "Query": []}

    reader = pd.read_csv(
        data_path,
        usecols=["timestamp", "TP2", "Motor_current", "Oil_temperature"],
        chunksize=1_000_000,
    )

    for chunk in tqdm(reader, desc="Metro"):
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp"]).sort_values("timestamp")

        stream_specs = [
            ("KB", "KB", chunk["timestamp"] < kb_end),
            (
                "Healthy",
                "Query",
                (chunk["timestamp"] >= query_healthy_start) & (chunk["timestamp"] < query_healthy_end),
            ),
        ]
        stream_specs.extend(
            (tag, "Query", (chunk["timestamp"] >= start) & (chunk["timestamp"] <= end))
            for tag, (start, end) in failure_windows.items()
        )

        for tag, split, mask in stream_specs:
            subset = chunk.loc[mask, ["timestamp", "TP2", "Motor_current", "Oil_temperature"]].copy()
            if subset.empty:
                continue

            if buffers[tag].empty:
                combined = subset.reset_index(drop=True)
            else:
                combined = pd.concat([buffers[tag], subset], ignore_index=True)
            combined = combined.sort_values("timestamp").reset_index(drop=True)
            usable_len = (len(combined) // seq_length) * seq_length
            to_flush = combined.iloc[:usable_len].copy()
            buffers[tag] = combined.iloc[usable_len:].copy()
            flush_metro_segments(to_flush, split, tag, split_frames, counters, seq_length)

    for tag, buffer_df in buffers.items():
        split = "KB" if tag == "KB" else "Query"
        flush_metro_segments(buffer_df, split, tag, split_frames, counters, seq_length)

    kb_count = write_split_csv(split_frames, "KB", kb_dir)
    query_count = write_split_csv(split_frames, "Query", query_dir)
    print(f"Saved {dataset_name}: KB={kb_count}, Query={query_count}")


def main() -> None:
    if not RAW_ROOT.exists():
        raise FileNotFoundError(
            "datasets_unprocessed was not found. Move the original raw data there before running this script."
        )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_metro_dataset()
    build_uci_dataset()
    build_nasa_dataset()
    print("\nAll datasets were rebuilt successfully.")


if __name__ == "__main__":
    main()
