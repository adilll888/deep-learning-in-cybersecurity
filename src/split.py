"""
Leakage-free, group-aware splitting.

Idea: flows are never shuffled individually. Each capture day is cut into
contiguous time windows (default 5 minutes). A window is the "session/group key":
every flow of a window goes to exactly one split, so no burst of traffic is
shared between Train, Validation and Test.

Windows are assigned to splits per (day, dominant-label) stratum with a fixed
seed so that every attack campaign that lasts several windows appears in all
three splits, while still keeping each window intact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_windows(times: pd.Series, days: pd.Series, minutes: int = 5) -> pd.Series:
    """Return a group key like 'Tuesday_09:20' for every flow."""
    window_start = times.dt.floor(f"{minutes}min")
    return days.astype(str) + "_" + window_start.dt.strftime("%H:%M")


def assign_windows(data: pd.DataFrame, group_col: str = "window_id",
                   fractions=(0.70, 0.15, 0.15), seed: int = 42) -> pd.Series:
    """
    Assign whole windows to 'train' / 'val' / 'test' so that the number of ROWS
    in each split is close to `fractions`.

    Stratification: a window's stratum is (day, most frequent attack label in
    it, or BENIGN). Inside each stratum windows are shuffled with `seed`.

      * Attack strata are processed first, each balanced on its own, so every
        attack campaign that spans >= 3 windows reaches all three splits.
      * Benign-only strata are processed afterwards and fill the GLOBAL row
        deficit, which pulls the overall split sizes back to ~70/15/15.
    """
    rng = np.random.default_rng(seed)
    names = np.array(["train", "val", "test"])
    targets = np.asarray(fractions, dtype=float)

    def main_label(labels: pd.Series) -> str:
        # The most frequent ATTACK label in the window, or BENIGN if there is none.
        # This keeps small attacks (e.g. slowloris) from hiding in benign strata.
        attacks = labels[labels != "BENIGN"]
        return attacks.value_counts().index[0] if len(attacks) else "BENIGN"

    win = (data.groupby(group_col)
               .agg(n=("Label", "size"),
                    day=("day", "first"),
                    major=("Label", main_label))
               .reset_index())
    win["stratum"] = win["day"].astype(str) + "|" + win["major"].astype(str)

    assignment = {}
    global_filled = np.zeros(3)
    global_total = win["n"].sum()
    is_benign = win["major"] == "BENIGN"

    # 1) attack strata: balance each stratum on its own
    for _, grp in win[~is_benign].groupby("stratum", sort=True):
        filled = np.zeros(3)
        total = grp["n"].sum()
        for idx in rng.permutation(len(grp)):
            row = grp.iloc[idx]
            # Split furthest below its target RELATIVE to the target size: with
            # few windows the 1st goes to train, the 2nd to val, the 3rd to test.
            relative_deficit = (targets * total - filled) / (targets * total)
            k = int(np.argmax(relative_deficit))
            assignment[row[group_col]] = names[k]
            filled[k] += row["n"]
            global_filled[k] += row["n"]

    # 2) benign windows (all days pooled and shuffled, so every day reaches
    #    every split): fill whatever is still missing globally
    benign = win[is_benign]
    for idx in rng.permutation(len(benign)):
        row = benign.iloc[idx]
        k = int(np.argmax(targets * global_total - global_filled))
        assignment[row[group_col]] = names[k]
        global_filled[k] += row["n"]

    return data[group_col].map(assignment)


def overlap_report(data: pd.DataFrame, split_col: str, key_cols: list[str]) -> pd.DataFrame:
    """
    For each key column, count how many distinct key values appear in more
    than one split. For the group key this must be 0 (proof of no overlap).
    """
    rows = []
    for key in key_cols:
        per_split = {s: set(data.loc[data[split_col] == s, key].dropna().unique())
                     for s in ["train", "val", "test"]}
        rows.append({
            "key": key,
            "train∩val": len(per_split["train"] & per_split["val"]),
            "train∩test": len(per_split["train"] & per_split["test"]),
            "val∩test": len(per_split["val"] & per_split["test"]),
        })
    return pd.DataFrame(rows)


def class_shift_table(data: pd.DataFrame, split_col: str) -> pd.DataFrame:
    """Rows per class and split, plus each class's share inside each split."""
    counts = pd.crosstab(data["Label"], data[split_col])[["train", "val", "test"]]
    shares = counts / counts.sum(axis=0) * 100
    out = counts.copy()
    for s in ["train", "val", "test"]:
        out[f"{s} %"] = shares[s].round(3)
    return out.sort_values("train", ascending=False)
