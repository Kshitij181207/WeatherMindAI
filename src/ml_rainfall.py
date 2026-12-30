"""Scikit-learn rainfall amount regression pipeline (pure Python, no UI code).

Predicts next-day daily precipitation amount (mm) strictly as a regression task.
Clearly distinct from binary rain/no-rain classification.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    RAINFALL_METADATA_PATH,
    RAINFALL_MODEL_PATH,
    RAINFALL_TEST_PREDS_PATH,
)
from src.preprocessing import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_rainfall_features,
)


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R² after clipping negative rainfall predictions."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), a_min=0.0, a_max=None)
    return {
        "mae": round(float(mean_absolute_error(y_t, y_p)), 3),
        "rmse": round(float(root_mean_squared_error(y_t, y_p)), 3),
        "r2": round(float(r2_score(y_t, y_p)), 3),
    }


def _build_preprocessor(scale_numeric: bool, dense_output: bool) -> ColumnTransformer:
    """Create a Scikit-learn preprocessing transformer fit strictly on train data."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=not dense_output,
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(NUMERIC_FEATURES)),
            ("cat", cat_encoder, list(CATEGORICAL_FEATURES)),
        ]
    )


def build_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Define Scikit-learn regression models to compare against baselines."""
    return {
        "Ridge Regression": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(scale_numeric=True, dense_output=True)),
                ("regressor", Ridge(alpha=10.0)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(scale_numeric=False, dense_output=True)),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=14,
                        min_samples_leaf=5,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting Regressor": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(scale_numeric=False, dense_output=True)),
                (
                    "regressor",
                    HistGradientBoostingRegressor(
                        max_iter=200,
                        max_depth=6,
                        learning_rate=0.05,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _predict_climatology_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> np.ndarray:
    """Predict each city's training-set monthly mean daily precipitation."""
    global_mean = float(train_df[TARGET_COLUMN].mean())
    city_month_means = (
        train_df.groupby(["city_name", "month_num"])[TARGET_COLUMN]
        .mean()
        .to_dict()
    )
    return np.array(
        [
            city_month_means.get((row["city_name"], int(row["month_num"])), global_mean)
            for _, row in test_df.iterrows()
        ],
        dtype=float,
    )


def train_and_evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    audit_report: dict[str, Any],
    random_state: int = 42,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """Train baselines and ML models, evaluate on chronological test set, return best."""
    X_train = train_df[list(ALL_FEATURE_COLUMNS)]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    X_test = test_df[list(ALL_FEATURE_COLUMNS)]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    model_results: list[dict[str, Any]] = []
    predictions_map: dict[str, np.ndarray] = {}

    # Baseline 1: Naive persistence (tomorrow == yesterday).
    persistence_preds = np.clip(test_df["precip_lag1"].to_numpy(dtype=float), 0.0, None)
    predictions_map["Baseline: Persistence (Lag-1)"] = persistence_preds
    model_results.append(
        {
            "model": "Baseline: Persistence (Lag-1)",
            "kind": "baseline",
            **compute_regression_metrics(y_test, persistence_preds),
        }
    )

    # Baseline 2: City-month climatology mean (fit strictly on train_df).
    clim_preds = np.clip(_predict_climatology_baseline(train_df, test_df), 0.0, None)
    predictions_map["Baseline: City-Month Mean"] = clim_preds
    model_results.append(
        {
            "model": "Baseline: City-Month Mean",
            "kind": "baseline",
            **compute_regression_metrics(y_test, clim_preds),
        }
    )

    fitted_models: dict[str, Pipeline] = {}
    for name, pipeline in build_candidate_models(random_state=random_state).items():
        pipeline.fit(X_train, y_train)
        preds = np.clip(pipeline.predict(X_test), 0.0, None)
        fitted_models[name] = pipeline
        predictions_map[name] = preds
        model_results.append(
            {
                "model": name,
                "kind": "ml_model",
                **compute_regression_metrics(y_test, preds),
            }
        )

    # Select best ML model by lowest held-out RMSE.
    ml_only = [r for r in model_results if r["kind"] == "ml_model"]
    best_result = min(ml_only, key=lambda r: r["rmse"])
    best_model_name = best_result["model"]
    best_pipeline = fitted_models[best_model_name]
    best_preds = predictions_map[best_model_name]

    # Per-city metrics on the held-out test year (exposes regional differences).
    per_city_metrics: dict[str, dict[str, Any]] = {}
    test_eval_df = test_df[["date", "city_name", "display_label", TARGET_COLUMN]].copy()
    test_eval_df["predicted_precip_mm"] = best_preds
    test_eval_df["baseline_persistence_mm"] = persistence_preds
    test_eval_df["baseline_climatology_mm"] = clim_preds

    for city_name, grp in test_eval_df.groupby("city_name", sort=True):
        m = compute_regression_metrics(grp[TARGET_COLUMN], grp["predicted_precip_mm"])
        base_m = compute_regression_metrics(
            grp[TARGET_COLUMN], grp["baseline_persistence_mm"]
        )
        per_city_metrics[str(city_name)] = {
            "test_rows": int(len(grp)),
            "actual_mean_mm": round(float(grp[TARGET_COLUMN].mean()), 2),
            "actual_max_mm": round(float(grp[TARGET_COLUMN].max()), 1),
            "model_mae": m["mae"],
            "model_rmse": m["rmse"],
            "model_r2": m["r2"],
            "persistence_rmse": base_m["rmse"],
            "beats_persistence": bool(m["rmse"] < base_m["rmse"]),
        }

    # Permutation importance on held-out test set for transparent interpretation.
    perm = permutation_importance(
        best_pipeline,
        X_test,
        y_test,
        n_repeats=5,
        random_state=random_state,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    importance_list = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(imp), 4),
                "importance_std": round(float(std), 4),
            }
            for col, imp, std in zip(
                ALL_FEATURE_COLUMNS, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    metadata: dict[str, Any] = {
        "task_type": "next_day_precipitation_regression",
        "task_note": (
            "Predicts daily precipitation amount (mm), which includes melted snow "
            "in cold cities. This is a regression model, not a binary rain/no-rain classifier."
        ),
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_source": "OPEN_METEO_ARCHIVE",
        "synthetic_data_used": False,
        "selected_model": best_model_name,
        "selection_metric": "Lowest held-out test RMSE (mm/day)",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_date_range": {
            "start": train_df["date"].min().strftime("%Y-%m-%d"),
            "end": train_df["date"].max().strftime("%Y-%m-%d"),
        },
        "test_date_range": {
            "start": test_df["date"].min().strftime("%Y-%m-%d"),
            "end": test_df["date"].max().strftime("%Y-%m-%d"),
        },
        "trained_cities": sorted(train_df["city_name"].unique().tolist()),
        "feature_columns": list(ALL_FEATURE_COLUMNS),
        "model_comparison": model_results,
        "per_city_test_metrics": per_city_metrics,
        "feature_importances": importance_list,
        "data_quality_audit": audit_report,
        "limitations": [
            "Trained strictly on 8 representative cities; do not assume accuracy for arbitrary unseen climates.",
            "Daily totals hide short, intense sub-daily cloudbursts and flash-flood peaks.",
            "Extreme convective and monsoon rainfall outliers are harder to predict than dry days, which depresses R².",
            "Open-Meteo precipitation_sum includes melted snow in cold climates (e.g., New York).",
            "Regression predicts expected rainfall amount (mm/day), not calibrated binary rain/no-rain probability.",
        ],
    }

    return best_pipeline, metadata, test_eval_df


def save_training_artifacts(
    model: Pipeline,
    metadata: dict[str, Any],
    test_predictions: pd.DataFrame,
    model_path: Path = RAINFALL_MODEL_PATH,
    metadata_path: Path = RAINFALL_METADATA_PATH,
    preds_path: Path = RAINFALL_TEST_PREDS_PATH,
) -> None:
    """Persist trained model, JSON evaluation metadata, and held-out predictions."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    test_predictions.to_csv(preds_path, index=False)


def load_rainfall_artifacts(
    model_path: Path = RAINFALL_MODEL_PATH,
    metadata_path: Path = RAINFALL_METADATA_PATH,
    preds_path: Path = RAINFALL_TEST_PREDS_PATH,
) -> tuple[Pipeline, dict[str, Any], pd.DataFrame]:
    """Load saved rainfall model, evaluation metadata, and held-out predictions."""
    if not (model_path.exists() and metadata_path.exists() and preds_path.exists()):
        raise FileNotFoundError(
            "Saved rainfall model artifacts not found. Run "
            "`python scripts/train_rainfall_model.py` first."
        )
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    preds_df = pd.read_csv(preds_path, parse_dates=["date"])
    return model, metadata, preds_df


def predict_next_day_rainfall(
    model: Pipeline,
    recent_history_df: pd.DataFrame,
    location: dict[str, Any],
    city_name_for_model: str,
) -> dict[str, Any]:
    """Generate a single experimental next-day precipitation estimate (mm).

    Uses strictly the most recent completed real Open-Meteo archive days as input.
    """
    raw = recent_history_df.copy()
    raw["city_name"] = city_name_for_model
    raw["display_label"] = location["display_label"]
    raw["latitude"] = float(location["latitude"])
    raw["longitude"] = float(location["longitude"])
    raw["elevation_m"] = float(
        location["elevation_m"] if location.get("elevation_m") is not None else 0.0
    )

    # Append one placeholder row representing the target day ("tomorrow" after last archive day).
    last_date = pd.to_datetime(raw["date"]).max()
    target_date = last_date + pd.Timedelta(days=1)
    placeholder = raw.iloc[[-1]].copy()
    placeholder["date"] = target_date
    placeholder["precipitation_sum_mm"] = 0.0  # Dummy value solely to keep row after dropna; never used as a feature.
    combined = pd.concat([raw, placeholder], ignore_index=True)

    features = build_rainfall_features(combined)
    target_row = features[features["date"] == target_date]
    if target_row.empty:
        raise ValueError(
            "Not enough recent historical observations to build lag features."
        )

    pred_mm = float(np.clip(model.predict(target_row[list(ALL_FEATURE_COLUMNS)])[0], 0.0, None))
    last_actual_mm = float(target_row["precip_lag1"].iloc[0])

    return {
        "target_date": target_date.strftime("%Y-%m-%d"),
        "based_on_last_date": last_date.strftime("%Y-%m-%d"),
        "predicted_precip_mm": round(pred_mm, 2),
        "last_day_actual_mm": round(last_actual_mm, 2),
        "humidity_lag1_pct": round(float(target_row["humidity_lag1"].iloc[0]), 0),
        "pressure_msl_lag1_hpa": round(float(target_row["pressure_msl_lag1"].iloc[0]), 1),
        "pressure_diff_1d_hpa": round(float(target_row["pressure_msl_diff_1d"].iloc[0]), 1),
    }
