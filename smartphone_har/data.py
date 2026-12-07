"""Load the official UCI HAR split and audit its input data."""

import hashlib

import numpy as np
import pandas as pd

from .artifacts import save_json, save_table
from .constants import LABELS


def load_data(data_dir, out):
    frames, audit = {}, {}
    for split in ("train", "test"):
        path = data_dir / f"{split}.csv"
        frame = pd.read_csv(path)
        x = frame.drop(columns=["subject", "Activity"])
        values = x.to_numpy(dtype=float)
        subjects = sorted(int(subject) for subject in frame["subject"].unique())
        if set(frame["Activity"]) != set(LABELS) or len(x.columns) != 561:
            raise ValueError(f"Unexpected UCI HAR schema in {path}")
        audit[split] = {
            "windows": len(frame), "features": len(x.columns), "subjects": subjects,
            "missing_cells": int(frame.isna().sum().sum()),
            "infinite_feature_cells": int(np.isinf(values).sum()),
            "exact_duplicate_rows": int(frame.duplicated().sum()),
            "constant_feature_columns": int(x.nunique().eq(1).sum()),
            "min_feature_value": float(np.nanmin(values)),
            "max_feature_value": float(np.nanmax(values)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if audit[split]["missing_cells"] or audit[split]["infinite_feature_cells"]:
            raise ValueError(f"Non-finite input in {path}; inspect the original data before training")
        frames[split] = frame
    if list(frames["train"].columns) != list(frames["test"].columns):
        raise ValueError("Train and test column layouts differ")
    if set(audit["train"]["subjects"]) & set(audit["test"]["subjects"]):
        raise ValueError("The original split must be subject-disjoint")
    counts = pd.DataFrame({
        split: frame["Activity"].value_counts().reindex(LABELS)
        for split, frame in frames.items()
    })
    counts["total"] = counts.sum(axis=1)
    counts.index.name = "activity"
    save_json(out / "data_audit.json", audit)
    save_table(counts, out / "activity_counts.csv", index=True)
    data = tuple(
        (frame.drop(columns=["subject", "Activity"]), frame["Activity"], frame["subject"])
        for frame in frames.values()
    )
    return data
