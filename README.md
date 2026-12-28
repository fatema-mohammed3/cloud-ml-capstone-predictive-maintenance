# Cloud ML Capstone: Predictive Maintenance

Prototype that predicts **machine failure** (class 1) from six workshop readings, trained and deployed on AWS SageMaker. The notebook in `notebooks/` shows the full workflow; this page explains how the project is organised and what it found.

## Repository layout

| Folder / file | Contents |
|---|---|
| `data/ai4i2020.csv` | Original dataset (10,000 records) |
| `notebooks/capstone.ipynb` | Full workflow with outputs cleared (no account identifiers) |
| `model/` | Trained model (`model.tar.gz`), fitted encoder (`encoder.joblib`), `schema.json` with feature order, units and threshold |
| `results/` | Test-set scores and predictions, client test input and scores |
| `src/client.py` | Client-side input validation and preprocessing |
| `tests/test_client.py` | Tests for the client logic |
| `examples/example_inputs.json` | Two real dataset rows (UDI 51 = failure, UDI 1 = no failure) |
| `docs/data_dictionary.md` | Field meanings, units and excluded columns |
| `requirements.txt` | Package versions used |

## Dataset

UCI AI4I 2020 Predictive Maintenance Dataset, DOI 10.24432/C5HS5C, licensed CC BY 4.0.
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

- File: `data/ai4i2020.csv` (10,000 records, 14 columns)
- SHA-256: DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E
- No missing values and no duplicate rows. Failures are rare: 339 of 10,000 (3.39%).

## Task

A technician enters six readings: `Type` (L, M or H), air temperature [K], process temperature [K], rotational speed [rpm], torque [Nm] and tool wear [min]. The tool returns class 1 (failure) or 0 (no failure) for those readings. It does not predict when a failure will happen. A missed failure is usually more costly than a false alarm, so recall for the failure class matters.

## Environment

- AWS Academy sandbox, region us-east-1, SageMaker notebook instance `MyNotebook`
- Kernel `conda_pytorch`, Python 3.10.20
- pandas 2.3.3, scikit-learn 1.7.2, xgboost 1.7.6, sagemaker 2.257.9, matplotlib 3.10.9
- Training and batch inference on `ml.m5.large`
- `boto3` comes with the SageMaker environment (version not recorded)

## How the workflow runs

1. Check the dataset checksum and inspect the data (shape, types, missing values, duplicates, class balance, two plots).
2. Stratified 70/15/15 split with seed 42: train 7,000 / validation 1,500 / test 1,500 (failures 237 / 51 / 51).
3. One-hot encode `Type`, with the encoder fitted on the training data only. The feature order and units are saved in `model/schema.json`.
4. Majority-class baseline (always "no failure").
5. Train XGBoost (`binary:logistic`, 100 rounds, `max_depth=3`, `eta=0.2`) with a SageMaker training job.
6. Controlled change: only the decision threshold changed (0.5 to 0.3), chosen on the validation set. The test set was not used for this choice.
7. Deploy with SageMaker **Batch Transform** and evaluate the deployed output on the test set.
8. Client validates inputs, sends valid records to the cloud, and shows the class, raw score and model version.
9. Consistency check (saved model locally vs cloud), then recreate the deployment from the saved model artifact without retraining.

To rerun, you need an AWS SageMaker notebook with an execution role and an S3 bucket. Do not commit AWS keys, tokens or account IDs.

## Results

| Item | Result |
|---|---|
| Baseline (validation) | accuracy 0.97, failure recall 0.00 |
| Training job | `ml.m5.large`, 136 s (billable 136 s) |
| Threshold 0.5 (validation) | precision 0.821, recall 0.627, F1 0.711 |
| Threshold 0.3 (validation) | precision 0.809, recall 0.745, F1 0.776 (chosen) |
| Deployed test result at 0.3 | confusion matrix [[1440, 9], [14, 37]]; failure precision 0.80, recall 0.73, F1 0.76; accuracy 0.98 |
| Batch job (1,500 records) | 112.6 s processing, 276.7 s total including startup |
| Client tests | 4 of 4 invalid inputs rejected; 6 of 6 selected valid test rows (3 failures, 3 normal) matched the expected class |
| Consistency | local and cloud scores matched (within 0.001) for all 6 records |
| Model file | `model.tar.gz`, 20.4 KB |

The baseline looks accurate but finds no failures. The trained model finds about 73% of failures on the test set, with 9 false alarms in 1,449 normal records. Lowering the threshold caught a real failure that scored 0.4137, which a 0.5 threshold would have missed.

## Using the client

`src/client.py` checks each record **before** anything is sent to AWS: missing fields, unsupported `Type`, non-numeric values and non-finite values. Valid records are encoded with the saved encoder in the same feature order as training. The call that sends records to SageMaker (`predict_cloud`) is in the notebook, section 9.

```python
import sys, json, joblib
sys.path.insert(0, "src")
from client import preprocess

encoder = joblib.load("model/encoder.joblib")
records = json.load(open("examples/example_inputs.json"))
X = preprocess(records, encoder)   # validated and ready for the model
```

`score` is the raw model output between 0 and 1, not a calibrated probability. A score of 0.3 or higher gives class 1 (threshold stored in `model/schema.json`).

## Tests

`tests/test_client.py` covers the validation rules, the feature order, and the threshold rule. To run it you need Python 3.10 (the version used in the lab) and the packages in `requirements.txt`:

```
pip install -r requirements.txt pytest
python -m pytest
```

## Responsible operation and cleanup

- No real-time endpoint was created, so there was nothing to delete and no idle endpoint cost. All inference used Batch Transform jobs, which stop on their own when they finish.
- The sandbox role denied some list operations (for example `ListEndpoints`), so job and endpoint status was checked in the SageMaker console.
- Sandbox resources can be reset when the lab ends. The trained model, encoder, schema and prediction files were downloaded and saved in this repository.

## Limitations

- The validation and test sets contain only 51 failures each, so the metrics are uncertain and the chosen threshold may not be best on new data.
- The dataset is synthetic. Real workshop machines may behave differently.
- The model predicts a failure state for the readings given, not a future failure date.
- Only one controlled change (the threshold) was tried; hyperparameters were not tuned.

## Prediction examples

Six valid test rows were scored by a SageMaker Batch Transform job (threshold 0.3, model version v1):

| Row | Expected | Predicted | Score |
|---|---|---|---|
| 1391 | 1 | 1 | 0.9813 |
| 3829 | 1 | 1 | 0.4137 |
| 926 | 1 | 1 | 0.8814 |
| 1529 | 0 | 0 | 0.0004 |
| 8572 | 0 | 0 | 0.0006 |
| 4330 | 0 | 0 | 0.0014 |

Four invalid inputs are rejected by the client before anything is sent to AWS:

| Case | Result |
|---|---|
| Missing field (Torque) | rejected: missing field: Torque [Nm] |
| Type X | rejected: unsupported Type |
| Torque abc | rejected: non-numeric: Torque [Nm] |
| Torque infinity | rejected: non-finite: Torque [Nm] |

## Settings to configure

The notebook takes the S3 bucket from `session.default_bucket()` and the role from `get_execution_role()`. The S3 prefix is the `prefix` variable (default `capstone-ai4i`). Do not hard-code account IDs, keys or tokens.

## Submission

Moodle submission: GitHub tag `v1.0`. The published files contain no keys, tokens or account IDs. The raw notebook and the screenshots are only in the private Moodle ZIP.

## Acknowledgements

The workflow follows the Module 3 labs (training, deployment and evaluation on SageMaker), adapted to this dataset. No AWS Academy solution notebooks are published. The dataset is credited above. Generative AI (Claude, Anthropic) helped plan the workflow and draft code and documentation. I ran the code in the lab and checked the results against my own outputs.

## Licence and credits

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0, UCI Machine Learning Repository. AWS Academy lab notebooks are not included in this repository.