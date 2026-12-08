"""Interactive score forecasting demo backed by the evaluated model bundle."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "models" / "final_model_bundle.joblib"
COMPARISON_PATH = ROOT / "reports" / "validation_model_comparison.csv"
METRICS_PATH = ROOT / "reports" / "final_test_metrics.csv"
DATA_PATH = ROOT / "data" / "raw" / "synthetic_exam_data.csv"

st.set_page_config(page_title="Exam Score Forecast Benchmark", page_icon="📘", layout="wide")
st.title("Exam Score Forecast Benchmark")
st.caption("Synthetic cohort data | Baseline and model comparison | Held-out 2025 evaluation")

if not BUNDLE_PATH.exists():
    st.warning("Run the benchmark before opening the forecast demo.")
    st.code("python run_benchmark.py", language="bash")
    st.stop()

bundle = joblib.load(BUNDLE_PATH)
model = bundle["model"]
features = bundle["feature_columns"]
model_name = bundle["model_name"]
radius = bundle["interval_radius"]
comparison = pd.read_csv(COMPARISON_PATH) if COMPARISON_PATH.exists() else bundle["validation_metrics"]
test_metrics = pd.read_csv(METRICS_PATH) if METRICS_PATH.exists() else bundle["test_metrics"]

overview, forecast_tab, data_tab = st.tabs(["Benchmark overview", "Try a forecast", "Synthetic data"])

with overview:
    m = test_metrics.iloc[0]
    metric_cols = st.columns(4)
    metric_cols[0].metric("Selected model", model_name)
    metric_cols[1].metric("2025 test MAE", f"{m['MAE']:.2f}")
    metric_cols[2].metric("2025 test RMSE", f"{m['RMSE']:.2f}")
    metric_cols[3].metric("2025 test R²", f"{m['R2']:.3f}")
    st.subheader("Validation cohort model comparison")
    st.dataframe(comparison.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R2": "{:.3f}"}),
                 hide_index=True)
    st.caption("The 2024 validation cohort selects the model. The 2025 cohort is kept for final evaluation.")
    if (ROOT / "reports" / "figures" / "actual_vs_predicted.png").exists():
        st.subheader("Final test diagnostics")
        c1, c2 = st.columns(2)
        c1.image(str(ROOT / "reports" / "figures" / "actual_vs_predicted.png"),
                 caption="Actual vs predicted scores, 2025 test cohort")
        c2.image(str(ROOT / "reports" / "figures" / "residual_distribution.png"),
                 caption="Prediction error distribution, 2025 test cohort")
    st.info("The score range is a descriptive band based on the selected model's 2024 validation errors. It is not a guaranteed confidence interval.")

with forecast_tab:
    st.write("Enter pre-exam information to get an experimental score estimate.")
    with st.form("forecast_form"):
        left, right = st.columns(2)
        values = {
            "study_hours": left.number_input("Study hours", min_value=0.0, max_value=12.0, value=4.5, step=0.5),
            "attendance_rate": right.number_input("Attendance rate (%)", min_value=40.0, max_value=100.0, value=82.0, step=1.0),
            "previous_score": left.number_input("Previous exam score", min_value=0.0, max_value=100.0, value=65.0, step=1.0),
            "assignment_score": right.number_input("Assignment score", min_value=0.0, max_value=100.0, value=65.0, step=1.0),
            "participation_score": left.number_input("Participation score", min_value=0.0, max_value=100.0, value=65.0, step=1.0),
            "missed_classes": right.number_input("Missed classes", min_value=0, max_value=30, value=7, step=1),
        }
        submitted = st.form_submit_button("Forecast exam score", type="primary")
    if submitted:
        row = pd.DataFrame([[values[column] for column in features]], columns=features)
        prediction = float(model.predict(row)[0])
        clipped = min(100.0, max(0.0, prediction))
        lower = min(100.0, max(0.0, prediction - radius))
        upper = min(100.0, max(0.0, prediction + radius))
        st.success(f"Estimated exam score: {clipped:.1f} / 100")
        st.metric("Validation-based reference range", f"{lower:.1f} to {upper:.1f}")
        st.caption(f"Range radius: ±{radius:.1f} points, based on 2024 validation residuals. This is a descriptive historical error range, not an individual guarantee.")
        st.warning("This prototype uses synthetic data. Do not use its forecasts to make decisions about real students.")

with data_tab:
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        st.write(f"{len(data):,} synthetic records across cohorts {data['cohort_year'].min()}–{data['cohort_year'].max()}.")
        st.dataframe(data.head(20), hide_index=True)
        st.download_button("Download synthetic dataset", data=data.to_csv(index=False),
                           file_name="synthetic_exam_data.csv", mime="text/csv")
    pred_path = ROOT / "reports" / "2025_prediction_results.csv"
    if pred_path.exists():
        predictions = pd.read_csv(pred_path)
        st.download_button("Download 2025 test predictions", data=predictions.to_csv(index=False),
                           file_name="2025_prediction_results.csv", mime="text/csv")
        st.download_button("Download final test metrics", data=test_metrics.to_csv(index=False),
                           file_name="final_test_metrics.csv", mime="text/csv")
