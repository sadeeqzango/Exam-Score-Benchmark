# Exam Score Forecast Benchmark

## Project overview

This project demonstrates a leakage-aware exam score forecasting workflow using synthetic student cohorts. It explores the data, compares a mean baseline with Ridge Regression and Gradient Boosting, selects a model using validation data, and evaluates the selected model on a later test cohort.

The project includes an annotated Jupyter notebook and a Streamlit app for exploring the evaluated model. All records are synthetic and are not derived from real student data.

## Repository contents

- `data/raw/synthetic_exam_data.csv` - 2,000 synthetic records across the 2022-2025 cohorts.
- `src/data_gen.py` - deterministic cohort data generator.
- `src/benchmark.py` - chronological split, candidate models, evaluation, and artifact generation.
- `exam_score_forecast_benchmark.ipynb` - guided exploratory analysis and benchmark.
- `run_benchmark.py` - command-line workflow that trains, evaluates, and saves project outputs.
- `app.py` - Streamlit forecast and results demo.

## Setup

Run these commands from the repository root. Create an environment:

```bash
python -m venv .venv
```

Install dependencies in Windows PowerShell:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Generate data and benchmark models

The checked-in dataset is generated with a fixed seed. To recreate it and build the model bundle, reports, and diagnostic figures, run:

Windows PowerShell:

```powershell
.venv\Scripts\python.exe generate_data.py
.venv\Scripts\python.exe run_benchmark.py
```

macOS or Linux:

```bash
python generate_data.py
python run_benchmark.py
```

The benchmark compares a training-mean `DummyRegressor`, Ridge Regression with training-only standardization, and Gradient Boosting. Candidates are scored on the 2024 validation cohort. The best validation MAE is selected, with RMSE as a tie-breaker. That model is refitted on the 2022-2024 cohorts and evaluated once on the held-out 2025 cohort.

The run saves:

- `models/final_model_bundle.joblib` - fitted model, feature schema, selection metrics, and validation error radius.
- `reports/validation_model_comparison.csv` - validation metrics for all candidates.
- `reports/final_test_metrics.csv` - final 2025 test metrics.
- `reports/2025_prediction_results.csv` - actual scores, predictions, errors, and range coverage.
- `reports/figures/` - score distribution, correlations, actual-versus-predicted, and residual plots.

## Results on the synthetic cohorts

The fixed-seed run selected Ridge Regression on the 2024 validation cohort:

| Model | 2024 validation MAE | RMSE | R2 |
|---|---:|---:|---:|
| Ridge Regression | 4.8388 | 6.1073 | 0.6405 |
| Gradient Boosting | 5.1944 | 6.6482 | 0.5741 |
| Mean baseline | 8.3394 | 10.2708 | -0.0166 |

After refitting on 2022-2024, Ridge Regression scored **MAE 4.9647**, **RMSE 6.2658**, and **R2 0.6063** on the held-out 2025 cohort. The validation-derived reference range covered 89.0% of 2025 records. These results are from generated data and should be interpreted within the limitations below.

## Run the notebook

Start JupyterLab from the repository root. In Windows PowerShell:

```powershell
.venv\Scripts\python.exe -m jupyter lab
```

On macOS or Linux, after activating the environment:

```bash
jupyter lab
```

Open `exam_score_forecast_benchmark.ipynb` and run its cells from top to bottom. The notebook covers data checks, exploratory analysis, the cohort split, model comparison, final test diagnostics, artifact saving, and an example forecast.

## Run the Streamlit app

Generate the model bundle with the benchmark command above before starting the app.

Windows PowerShell:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

macOS or Linux:

```bash
streamlit run app.py
```

The app shows validation model comparisons and final test metrics. Its forecast tab accepts the six pre-exam features and displays a score estimate with a validation-based reference range. The data tab provides CSV downloads.

## Method and limitations

The target is `exam_score`. Predictors are study hours, attendance rate, previous score, assignment score, participation score, and missed classes. Student ID and cohort year are excluded from the predictors; cohort year is used only to preserve time order.

MAE and RMSE are measured in score points, with lower values indicating smaller errors. R-squared (R2) can be negative; higher is better relative to a constant test-set mean.

The app's reference range is based on 2024 validation residuals. Since the validation cohort is also used for model selection, the range is descriptive and approximate, not a calibrated guarantee for an individual. Its observed coverage on 2025 is reported as an additional check.

The dataset is synthetic, the final test consists of one cohort, and the model's associations are not causal effects. These results do not establish performance on real learners. Do not use this prototype to make decisions about real students.
