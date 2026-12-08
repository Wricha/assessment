# Freight Rate Assessment Solution

End-to-end modeling pipeline for predicting freight rates across 12,000 validation shipments and generating December chart inputs.

## Setup & Usage

From this directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Train the model and generate predictions:

```bash
python train.py --data-dir /path/to/assessment --output-dir /path/to/assessment
```

Run scoring on the generated outputs:

```bash
python /path/to/assessment/score.py \
  --predictions /path/to/assessment/validation_predictions.csv \
  --december-predictions /path/to/assessment/december_chart_inputs.csv
```

> **Note:** Replace `/path/to/assessment` with `.` if your data files and `score.py` are in the repository root.

### Generated Outputs
Running `train.py` writes the following files to `--output-dir`:
- `validation_predictions.csv` — Predictions for the 12,000 validation rows.
- `december_chart_inputs.csv` — Forecast/chart inputs for December.

---

## Modeling Approach

- **Feature Engineering:** Leakage-safe, time-aware feature set.
- **Missing & Anomalous Values:** Median imputation for missing numeric values, paired with explicit indicator flags for missing or invalid weights.
- **Categorical Encoding:** One-hot encoding for route and equipment features.
- **Estimator:** Ridge regression.
- **Final Training:** After validation, the pipeline is refit on all labeled rows before generating the 12,000 validation predictions and December chart outputs.

---

## Validation Strategy

`train.py` evaluates performance using two holdout schemes:

1. **Chronological Holdout (Primary):** Trained on January–September and evaluated on October. This serves as the primary performance estimate because the unlabeled evaluation data spans November–December, requiring out-of-time generalization.
2. **Random Holdout (Secondary):** A seeded 20% random split for baseline comparison.
