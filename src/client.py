"""Client-side validation and preprocessing for the predictive maintenance prototype.

The checks run on the technician's side, before any data is sent to AWS.
"""
import math

import numpy as np
import pandas as pd

NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TYPE_VALUES = ["L", "M", "H"]


def validate(rec):
    """Raise ValueError if a record is missing a field or has a bad value."""
    for k in ["Type"] + NUM_COLS:
        if k not in rec:
            raise ValueError(f"missing field: {k}")
    if rec["Type"] not in TYPE_VALUES:
        raise ValueError("unsupported Type")
    for k in NUM_COLS:
        try:
            v = float(rec[k])
        except (TypeError, ValueError):
            raise ValueError(f"non-numeric: {k}")
        if not math.isfinite(v):
            raise ValueError(f"non-finite: {k}")


def preprocess(records, encoder):
    """Validate records, then build the model input: Type_L, Type_M, Type_H, then the 5 numeric fields."""
    for r in records:
        validate(r)
    df_in = pd.DataFrame(records)
    return np.hstack([encoder.transform(df_in[["Type"]]),
                      df_in[NUM_COLS].astype(float).to_numpy()])


def to_class(score, threshold):
    """Turn a raw model score into class 1 (failure) or 0 (no failure)."""
    return int(score >= threshold)