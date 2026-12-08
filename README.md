# Freight rate assessment solution

## Run

From this directory, install the dependencies and run:

```bash
python -m pip install -r requirements.txt
python train.py --data-dir /path/to/assessment --output-dir /path/to/assessment
python /path/to/assessment/score.py \
  --predictions /path/to/assessment/validation_predictions.csv \
  --december-predictions /path/to/assessment/december_chart_inputs.csv
```

The model uses a leakage-safe time-aware feature set, median imputation for missing numeric values, explicit missing/invalid-weight indicators, one-hot encoded categorical route/equipment features, and ridge regression. The final model is refit on all labeled rows before producing the 12,000 validation predictions.

## Validation

The script reports both a chronological October holdout (training on January-September) and a seeded random 20% holdout. The chronological split is the primary estimate because the unlabeled data starts in November and includes December.
