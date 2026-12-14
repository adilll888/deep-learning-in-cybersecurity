"""
Data loading, cleaning and leakage auditing for CIC-IDS2017.

All functions here are deterministic: the same raw CSVs always give the same
cleaned table, so the whole pipeline is reproducible.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

# Columns that identify a host, a connection or a moment in time.
# A model that sees them can memorise "this IP / this minute was an attack"
# instead of learning traffic behaviour, so they are dropped before modelling.
IDENTIFIER_COLUMNS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
]

# Exact duplicate of "Fwd Header Length" produced by a CICFlowMeter bug.
DUPLICATE_NAME_COLUMNS = ["Fwd Header Length.1"]

# Mapping from the capture file name to the weekday it was recorded on.
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def _clean_label(label: str) -> str:
    """Normalise attack names (the raw files contain a broken dash character)."""
    label = str(label).strip()
    label = re.sub(r"Web Attack\s*\W+\s*", "Web Attack - ", label)
    return label


def _day_from_filename(path: str) -> str:
    """Return the weekday encoded in a CIC-IDS2017 file name."""
    name = os.path.basename(path)
    for day in DAY_ORDER:
        if name.lower().startswith(day.lower()):
            return day
    raise ValueError(f"Cannot infer capture day from file name: {name}")


def load_raw(raw_dir: str) -> pd.DataFrame:
    """
    Read every CIC-IDS2017 CSV under `raw_dir` into one DataFrame.

    Adds two bookkeeping columns that are NOT model features:
      * `capture_file` - which CSV the row came from
      * `day`          - weekday of the capture
    """
    paths = sorted(glob.glob(os.path.join(raw_dir, "**", "*.csv"), recursive=True))
    if not paths:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    text_cols = {"Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"}
    frames = []
    for path in paths:
        # latin-1 is needed because the Thursday web-attack file is not UTF-8.
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()  # raw headers have leading spaces
        df = df.dropna(how="all")  # some files contain fully empty rows

        # Memory: numeric columns -> float32 (half of float64), so the full
        # dataset fits in 8 GB of RAM.
        for col in df.columns:
            if col not in text_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

        df["day"] = _day_from_filename(path)
        df["time"] = parse_timestamps(df)          # real datetime of the flow
        df = df.drop(columns=["Timestamp"])         # raw string no longer needed
        df["capture_file"] = os.path.basename(path)
        for col in ["Flow ID", "Source IP", "Destination IP", "capture_file", "day"]:
            df[col] = df[col].astype("category")
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    for col in ["Flow ID", "Source IP", "Destination IP", "capture_file", "day"]:
        data[col] = data[col].astype(str).astype("category")
    data["Label"] = data["Label"].astype(str).map(_clean_label)
    return data


def parse_timestamps(data: pd.DataFrame) -> pd.Series:
    """
    Parse the `Timestamp` column into real datetimes.

    The raw files mix formats ("dd/mm/yyyy HH:MM" and "dd/mm/yyyy HH:MM:SS") and
    afternoon captures are written in 12-hour time without AM/PM (e.g. 1:30 means
    13:30). Office hours in the capture were 08:00-18:00, so any hour below 8 is
    shifted by +12 hours.
    """
    ts = pd.to_datetime(data["Timestamp"].astype(str).str.strip(), dayfirst=True,
                        errors="coerce", format="mixed")
    afternoon = ts.dt.hour < 8
    ts = ts.where(~afternoon, ts + pd.Timedelta(hours=12))
    return ts


def feature_columns(data: pd.DataFrame) -> list[str]:
    """All numeric flow features, i.e. everything except ids, label and bookkeeping."""
    excluded = set(IDENTIFIER_COLUMNS + DUPLICATE_NAME_COLUMNS +
                   ["Label", "capture_file", "day", "time", "window_id", "split", "y"])
    return [c for c in data.columns if c not in excluded]


def quality_report(data: pd.DataFrame, features: list[str]) -> dict:
    """
    Count data-quality problems on the given feature columns:
    NaN, +Inf, -Inf, constant columns, near-constant columns and duplicate rows.
    """
    X = data[features]
    values = X.to_numpy(dtype=np.float32)

    nunique = X.nunique(dropna=True)
    # "near-constant": the most frequent value covers more than 99.9 % of rows
    top_share = X.apply(lambda col: col.value_counts(normalize=True, dropna=False).iloc[0])

    return {
        "n_rows": len(data),
        "n_features": len(features),
        "nan_cells": int(np.isnan(values).sum()),
        "pos_inf_cells": int(np.isposinf(values).sum()),
        "neg_inf_cells": int(np.isneginf(values).sum()),
        "nan_by_col": X.isna().sum()[lambda s: s > 0].to_dict(),
        "inf_by_col": pd.Series(np.isinf(values).sum(axis=0), index=features)[lambda s: s > 0].to_dict(),
        "constant_cols": nunique[nunique <= 1].index.tolist(),
        "near_constant_cols": top_share[(top_share > 0.999) & (nunique > 1)].index.tolist(),
        "duplicate_rows_features_label": int(data.duplicated(subset=features + ["Label"]).sum()),
    }


def to_binary_target(labels: pd.Series) -> np.ndarray:
    """BENIGN -> 0, any attack -> 1."""
    return (labels != "BENIGN").astype(np.int8).to_numpy()
