from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_COLUMNS = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "market_index", "quote_signal", "weight",
]


def haversine_miles(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Calculate straight-line distance in miles from latitude/longitude."""
    lat1, lat2 = np.radians(lat1), np.radians(lat2)
    dlat = lat2 - lat1
    dlon = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a))


def coordinate_lookup(*frames: pd.DataFrame) -> pd.DataFrame:
    records = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            records.append(frame[[side, f"{side}_lat", f"{side}_lon"]].rename(columns={
                side: "city", f"{side}_lat": "lat", f"{side}_lon": "lon",
            }))
    return pd.concat(records, ignore_index=True).drop_duplicates("city").set_index("city")


def feature_frame(frame: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    """Create model features and preserve data-quality indicators."""
    x = frame.drop(columns=["posted_rate", "load_id"], errors="ignore").copy()
    for column in BASE_COLUMNS:
        if column not in x:
            x[column] = np.nan

    # December chart inputs omit coordinates; recover them from city names.
    for side in ("pickup", "delivery"):
        x[f"{side}_lat"] = x[f"{side}_lat"].fillna(x[side].map(cities["lat"]))
        x[f"{side}_lon"] = x[f"{side}_lon"].fillna(x[side].map(cities["lon"]))

    date = pd.to_datetime(x.pop("date"))
    x["year"] = date.dt.year
    x["month"] = date.dt.month
    x["day"] = date.dt.day
    x["dayofweek"] = date.dt.dayofweek
    x["dayofyear"] = date.dt.dayofyear
    x["trend_days"] = (date - pd.Timestamp("2025-01-01")).dt.days
    x["sin_dayofyear"] = np.sin(2 * np.pi * x["dayofyear"] / 365.25)
    x["cos_dayofyear"] = np.cos(2 * np.pi * x["dayofyear"] / 365.25)

    x["weight_missing"] = x["weight"].isna().astype(int)
    x["weight_negative"] = (x["weight"] < 0).astype(int)
    x["weight_invalid"] = ((x["weight"] <= 0) | (x["weight"] > 50_000)).astype(int)
    x["weight_abs"] = x["weight"].abs()
    x["weight"] = x["weight"].mask(x["weight_invalid"].astype(bool))
    x["market_index_missing"] = x["market_index"].isna().astype(int)
    x["quote_signal_missing"] = x["quote_signal"].isna().astype(int)
    x["route"] = x["pickup"].astype(str) + "__" + x["delivery"].astype(str)
    return x


def make_model(sample: pd.DataFrame) -> Pipeline:
    categorical = sample.select_dtypes(include=["object"]).columns.tolist()
    numeric = [column for column in sample.columns if column not in categorical]
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocess", preprocessor),
        ("regressor", Ridge(alpha=300.0)),
    ])


def score_split(x: pd.DataFrame, y: pd.Series, train_mask: pd.Series, valid_mask: pd.Series) -> dict[str, float]:
    model = make_model(x)
    model.fit(x.loc[train_mask], y.loc[train_mask])
    prediction = model.predict(x.loc[valid_mask])
    actual = y.loc[valid_mask]
    return {
        "rows_train": int(train_mask.sum()),
        "rows_valid": int(valid_mask.sum()),
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(mean_squared_error(actual, prediction) ** 0.5),
        "r2": float(r2_score(actual, prediction)),
        "mean_error": float(np.mean(prediction - actual)),
    }


def evaluate(train: pd.DataFrame, cities: pd.DataFrame) -> dict[str, dict[str, float]]:
    x = feature_frame(train, cities)
    y = train["posted_rate"]
    results = {
        "time_holdout_october": score_split(
            x, y, train["date"] < "2025-10-01",
            (train["date"] >= "2025-10-01") & (train["date"] < "2025-11-01"),
        ),
    }
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(len(train))
    cut = int(len(train) * 0.8)
    random_train = np.zeros(len(train), dtype=bool)
    random_valid = np.zeros(len(train), dtype=bool)
    random_train[shuffled[:cut]] = True
    random_valid[shuffled[cut:]] = True
    results["random_holdout_20_percent"] = score_split(x, y, random_train, random_valid)
    return results


def locate(data_dir: Path, filename: str) -> Path:
    direct = data_dir / filename
    if direct.exists():
        return direct
    return data_dir / filename.replace("_", "-")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the freight-rate model and create assessment outputs.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(locate(args.data_dir, "train_test.csv"), parse_dates=["date"])
    validation = pd.read_csv(locate(args.data_dir, "validation.csv"), parse_dates=["date"])
    december = pd.read_csv(locate(args.data_dir, "december_chart_inputs.csv"), parse_dates=["date"])
    template = pd.read_csv(locate(args.data_dir, "validation_predictions_template.csv"))
    cities = coordinate_lookup(train, validation)

    metrics = evaluate(train, cities)
    x_train = feature_frame(train, cities)
    model = make_model(x_train)
    model.fit(x_train, train["posted_rate"])

    validation_prediction = np.maximum(model.predict(feature_frame(validation, cities)), 0.01)
    prediction_frame = pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": validation_prediction})
    template[["load_id"]].merge(prediction_frame, on="load_id", how="left").to_csv(
        args.output_dir / "validation_predictions.csv", index=False
    )

    december = december.copy()
    december["predicted_rate"] = np.maximum(model.predict(feature_frame(december, cities)), 0.01)
    december.to_csv(args.output_dir / "december_chart_inputs.csv", index=False)
    december.to_csv(args.output_dir / "december-chart-inputs.csv", index=False)

    (args.output_dir / "validation_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    print(f"Wrote {len(validation):,} validation predictions to {args.output_dir / 'validation_predictions.csv'}")
    print(f"Wrote {len(december)} December predictions to {args.output_dir / 'december_chart_inputs.csv'}")


if __name__ == "__main__":
    main()
