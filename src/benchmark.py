"""Model comparison and final evaluation for the exam score benchmark."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "study_hours",
    "attendance_rate",
    "previous_score",
    "assignment_score",
    "participation_score",
    "missed_classes",
]
TARGET = "exam_score"
TRAIN_YEARS = (2022, 2023)
VALIDATION_YEAR = 2024
TEST_YEAR = 2025


def candidate_models():
    """Return transparent baseline and regression candidates."""
    return {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
    }


def score_predictions(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
    }


def chronological_split(data):
    """Split by cohort year so no later cohort enters an earlier fit."""
    train = data[data["cohort_year"].isin(TRAIN_YEARS)].copy()
    validation = data[data["cohort_year"] == VALIDATION_YEAR].copy()
    test = data[data["cohort_year"] == TEST_YEAR].copy()
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Dataset must include cohorts 2022, 2023, 2024, and 2025.")
    if max(train["cohort_year"]) >= min(validation["cohort_year"]):
        raise ValueError("Training data must be earlier than validation data.")
    if max(validation["cohort_year"]) >= min(test["cohort_year"]):
        raise ValueError("Validation data must be earlier than test data.")
    return train, validation, test


def run_benchmark(data):
    """Compare candidates on validation, then refit the winner and test once."""
    train, validation, test = chronological_split(data)
    comparisons = []
    fitted_validation_models = {}
    for name, estimator in candidate_models().items():
        fitted = clone(estimator).fit(train[FEATURES], train[TARGET])
        prediction = fitted.predict(validation[FEATURES])
        comparisons.append({"Model": name, **score_predictions(validation[TARGET], prediction)})
        fitted_validation_models[name] = fitted

    comparison = pd.DataFrame(comparisons).sort_values(
        ["MAE", "RMSE"], ascending=True, ignore_index=True
    )
    selected_name = comparison.loc[0, "Model"]
    selected_validation_model = fitted_validation_models[selected_name]
    validation_prediction = selected_validation_model.predict(validation[FEATURES])
    validation_errors = np.abs(validation[TARGET].to_numpy() - validation_prediction)
    # A descriptive 90th-percentile validation error radius; not a guaranteed interval.
    interval_radius = float(np.quantile(validation_errors, 0.90, method="higher"))

    final_train = pd.concat([train, validation], ignore_index=True)
    final_model = clone(candidate_models()[selected_name]).fit(
        final_train[FEATURES], final_train[TARGET]
    )
    test_prediction = final_model.predict(test[FEATURES])
    metrics = pd.DataFrame([{
        "model": selected_name,
        "test_cohort": TEST_YEAR,
        **score_predictions(test[TARGET], test_prediction),
        "validation_error_radius_90": interval_radius,
    }])

    predictions = test[["student_id", "cohort_year", TARGET]].copy()
    predictions = predictions.rename(columns={TARGET: "actual_score"})
    predictions["predicted_score"] = test_prediction
    predictions["error"] = predictions["actual_score"] - predictions["predicted_score"]
    predictions["absolute_error"] = predictions["error"].abs()
    predictions["lower_90"] = np.clip(test_prediction - interval_radius, 0, 100)
    predictions["upper_90"] = np.clip(test_prediction + interval_radius, 0, 100)
    predictions["covered"] = predictions["actual_score"].between(
        predictions["lower_90"], predictions["upper_90"]
    )

    bundle = {
        "model": final_model,
        "model_name": selected_name,
        "feature_columns": FEATURES,
        "target_column": TARGET,
        "interval_radius": interval_radius,
        "validation_metrics": comparison,
        "test_metrics": metrics,
        "training_cohorts": list(TRAIN_YEARS) + [VALIDATION_YEAR],
        "test_cohort": TEST_YEAR,
    }
    return {
        "train": train,
        "validation": validation,
        "test": test,
        "comparison": comparison,
        "selected_name": selected_name,
        "validation_prediction": validation_prediction,
        "interval_radius": interval_radius,
        "model": final_model,
        "metrics": metrics,
        "predictions": predictions,
        "bundle": bundle,
    }


def save_artifacts(data, results, project_root=None):
    """Save model, score tables, and final-test diagnostic figures."""
    import matplotlib.pyplot as plt

    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    reports_dir = root / "reports"
    figures_dir = reports_dir / "figures"
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(results["bundle"], models_dir / "final_model_bundle.joblib")
    results["comparison"].to_csv(reports_dir / "validation_model_comparison.csv", index=False)
    results["predictions"].to_csv(reports_dir / "2025_prediction_results.csv", index=False)
    results["metrics"].to_csv(reports_dir / "final_test_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for year, cohort in data.groupby("cohort_year"):
        ax.hist(cohort["exam_score"], bins=20, density=True, histtype="step", linewidth=1.8,
                label=str(year))
    ax.set(title="Synthetic examination score distributions", xlabel="Exam score", ylabel="Density")
    ax.legend(title="Cohort")
    fig.tight_layout()
    fig.savefig(figures_dir / "score_distributions.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    corr = data[FEATURES + [TARGET]].corr()
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(column, row, f"{corr.iloc[row, column]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_title("Feature and examination score correlations")
    fig.tight_layout()
    fig.savefig(figures_dir / "correlation_heatmap.png", dpi=200)
    plt.close(fig)

    pred = results["predictions"]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(pred["actual_score"], pred["predicted_score"], alpha=0.6)
    ax.plot([0, 100], [0, 100], "--", color="gray")
    ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Actual score", ylabel="Predicted score",
           title="Actual vs predicted scores - 2025 test cohort")
    fig.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pred["error"], bins=25, edgecolor="black")
    ax.axvline(0, linestyle="--", color="gray")
    ax.set(xlabel="Error (actual - predicted)", ylabel="Students", title="Test prediction errors")
    fig.tight_layout()
    fig.savefig(figures_dir / "residual_distribution.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred["predicted_score"], pred["error"], alpha=0.6)
    ax.axhline(0, linestyle="--", color="gray")
    ax.set(xlabel="Predicted score", ylabel="Error (actual - predicted)",
           title="Residuals vs predicted scores - 2025 test cohort")
    fig.tight_layout()
    fig.savefig(figures_dir / "residuals_vs_predicted.png", dpi=200)
    plt.close(fig)
    return models_dir / "final_model_bundle.joblib"
