import json
import sys
from pathlib import Path

import pytest
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from client import TYPE_VALUES, preprocess, to_class, validate  # noqa: E402

GOOD = {
    "Type": "M",
    "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8,
    "Tool wear [min]": 0,
}


def changed(**changes):
    rec = dict(GOOD)
    rec.update(changes)
    return rec


def without(field):
    rec = dict(GOOD)
    rec.pop(field)
    return rec


def test_valid_record_is_accepted():
    validate(GOOD)


@pytest.mark.parametrize("rec", [
    without("Torque [Nm]"),
    changed(Type="X"),
    changed(**{"Torque [Nm]": "abc"}),
    changed(**{"Torque [Nm]": float("inf")}),
])
def test_invalid_records_are_rejected(rec):
    with pytest.raises(ValueError):
        validate(rec)


def test_preprocess_feature_order():
    enc = OneHotEncoder(categories=[TYPE_VALUES], sparse_output=False)
    enc.fit([["L"], ["M"], ["H"]])
    row = preprocess([GOOD], enc)[0]
    assert len(row) == 8
    assert list(row[:3]) == [0, 1, 0]          # Type M -> Type_L, Type_M, Type_H
    assert row[3] == 298.1 and row[7] == 0      # first and last numeric fields


def test_preprocess_rejects_bad_record_before_encoding():
    enc = OneHotEncoder(categories=[TYPE_VALUES], sparse_output=False)
    enc.fit([["L"], ["M"], ["H"]])
    with pytest.raises(ValueError):
        preprocess([GOOD, changed(Type="X")], enc)


def test_threshold_rule():
    assert to_class(0.4137, 0.3) == 1   # a failure that 0.5 would have missed
    assert to_class(0.0004, 0.3) == 0


def test_saved_schema_uses_chosen_threshold():
    schema = json.load(open(ROOT / "model" / "schema.json"))
    assert schema["threshold"] == 0.3
    assert schema["model_version"] == "v1"