# Data dictionary

Source: UCI AI4I 2020 Predictive Maintenance Dataset (DOI 10.24432/C5HS5C, CC BY 4.0). The dataset is synthetic, with 10,000 records.

## Inputs used by the model

| Field | Meaning | Unit / values |
|---|---|---|
| Type | Product quality variant | L, M or H |
| Air temperature [K] | Temperature of the surrounding air | Kelvin |
| Process temperature [K] | Temperature of the machining process | Kelvin |
| Rotational speed [rpm] | Speed of the tool | revolutions per minute |
| Torque [Nm] | Turning force on the tool | newton-metres |
| Tool wear [min] | Time the tool has been in use | minutes |

## Target

`Machine failure`: 1 = failure, 0 = no failure for that record.

## Columns not used as inputs

| Column | Reason |
|---|---|
| UDI, Product ID | Identifiers, not readings |
| TWF, HDF, PWF, OSF, RNF | Failure-mode labels that describe the outcome, so using them would leak the target |

## Model input order

After preprocessing: Type_L, Type_M, Type_H (one-hot, encoder fitted on training data only), then the five numeric fields in the order above.

## Output

- `score`: raw model output between 0 and 1 (not a calibrated probability)
- `predicted_class`: 1 if score >= 0.3, otherwise 0 (threshold in `model/schema.json`)
- `model_version`: v1