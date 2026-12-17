# ML-Based Insider Threat Detection System

An academic prototype for exploring behavioral indicators of possible insider
threats in activity data. The project includes a Python analysis pipeline and a
Streamlit dashboard for comparing models, reviewing risk scores, and exploring
feature importance.

> **Project status:** Graduation/portfolio project, not a production security
> monitoring system. Outputs are experimental and require independent
> validation before any operational use.

## Business problem

Organizations need ways to review large volumes of user or system activity and
identify behavior that may warrant further investigation. This project
demonstrates one data-analysis approach: transform labeled activity records
into features, train classification and anomaly-detection models, and present
ranked behavioral risk scores for analyst review.

The scores are indicators produced by the configured models; they are not
proof of malicious intent and should not be used by themselves to make
employment or disciplinary decisions.

## Objectives

- Prepare activity data for a repeatable, local analysis workflow.
- Compare selected supervised classifiers and an anomaly-detection model.
- Summarize model metrics and feature importance.
- Combine model scores into a weighted behavioral risk score.
- Provide an interactive dashboard for reviewing the generated results.

## Technologies

- Python
- pandas and NumPy
- scikit-learn
- Streamlit
- Matplotlib and Plotly

The interface is implemented in Streamlit; there is no separate JavaScript
frontend or frontend package manifest.

## Features

- Run the analysis from a command line or the Streamlit interface.
- Select one or more registered models.
- Upload a CSV through the dashboard or select a CSV from the local `data/`
  folder.
- Review accuracy, precision, recall, and F1-score results.
- View dynamic model weights, risk categories, and feature importance where
  supported by a selected model.
- Download the currently filtered risk table from the dashboard.

## Architecture

```text
app.py                 Streamlit dashboard
main.py                Command-line entry point
src/
  data_cleaning.py     CSV loading, cleaning, and basic missing-value handling
  preprocessing.py     Column detection, temporal features, and target creation
  models.py            Model registry and prediction/score helpers
  training.py          Train/test split, model training, and evaluation
  scoring.py           Model weights and combined risk scores
  pipeline.py          Orchestrates the analysis and writes CSV outputs
  utils.py             Shared column, path, and risk-category helpers
data/                  Local input datasets (not tracked by Git)
outputs/               Generated CSV reports (not tracked by Git)
```

`src/model_training.py` and `src/risk_scoring.py` also exist in the repository;
the current command-line and dashboard entry points use the pipeline described
above.

## Machine-learning methodology

The current pipeline performs the following steps:

1. Load a CSV and standardize column names, remove duplicate rows, impute
   missing numeric/categorical values, convert recognized date/time columns,
   and remove negative values from numeric columns.
2. Detect a label-like column (`behavior_type`, `label`, `anomaly`, or `class`)
   and construct a binary target. Values such as `normal`, `benign`, `legit`,
   `legitimate`, `regular`, and `none` map to the normal class; other values
   map to the positive class.
3. Extract hour, day, month, weekday, weekend, and off-hours features when a
   timestamp column is detected. Exclude recognized labels, identifiers, and
   selected aggregate/provenance fields from model features.
4. Split the rows by recognized user group when available; otherwise use a
   stratified 80/20 train/test split. Fit numeric imputation/scaling and
   categorical imputation/one-hot encoding in the training workflow.
5. Train the selected models:
   - Logistic Regression
   - Random Forest
   - Support Vector Machine
   - Decision Tree
   - K-Nearest Neighbors
   - Isolation Forest
6. Report accuracy, precision, recall, and F1-score, as well as classification
   reports and confusion matrices. The workflow also computes up to three
   stratified cross-validation folds on the training partition when class
   counts permit.
7. Normalize model scores, weight them in proportion to each model's F1-score,
   and assign Low, Medium, or High risk categories using the thresholds in
   `src/utils.py`.

Results depend on the input data and model selection. No performance result is
claimed here; run the project on appropriately authorized data and validate
the results independently.

## Dataset and redistribution

The default command-line input path is
`data/remaining_behavior_ext.csv`. The supplied workspace contains a local
file at that path, but its original source, citation, and redistribution
license are **not documented in the project files**. The dataset is ignored by
Git along with all other local data. Do not publish or redistribute it until
you have confirmed the authoritative source and its license/permission.

To run the project after cloning:

1. Obtain the dataset from its authoritative source and confirm that your use
   and redistribution (if applicable) comply with its terms.
2. Create the `data/` directory in the project root.
3. Place the authorized CSV at `data/remaining_behavior_ext.csv`, or use a
   different path with the CLI `--dataset` option. In the dashboard, upload a
   CSV or select one from `data/`.
4. For a compatible input, provide a label-like column recognized by the
   pipeline. The supplied dataset includes columns such as `behavior`,
   `behavior_type`, `ip_type`, and activity measurements.

No example data file is included because the source and license have not been
verified. The full dataset has not been deleted or modified; it remains local
and is excluded from Git tracking by `.gitignore`.

## Installation

Use Python 3.10 or newer. From the project root:

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment variables

The current application does not read credentials or require environment
variables, so no `.env` file is needed. `.env.example` records this explicitly;
`.env` files are excluded from Git. If environment-based configuration is
introduced later, document each required variable in `.env.example` and load
it in the relevant code without committing actual values.

## Running the project

### Streamlit dashboard

```bash
python -m streamlit run app.py
```

Use **Dataset and Model Selection** to upload a CSV or select one from `data/`,
choose models, and run the analysis. The dashboard reads generated CSV files
from `outputs/`; if they are absent, run an analysis to create them.

### Command line

With the default dataset in place:

```bash
python main.py
```

To select a dataset and models explicitly:

```bash
python main.py --dataset data/remaining_behavior_ext.csv --models logistic_regression random_forest isolation_forest
```

The pipeline writes result CSVs under `outputs/`. Those files are generated
locally and are excluded from Git; the application recreates them when an
analysis is run.

## Limitations and further validation

- The dataset's provenance and license must be established before sharing it;
  that information is not present in the supplied project.
- Cleaning and feature construction happen before the model train/test split.
  Potential data leakage from this ordering has not been evaluated or changed
  as part of this repository-preparation work.
- Results are dataset- and split-dependent. Independent validation,
  representative data, and domain review are needed before interpreting the
  scores beyond this demonstration.
- The label mapping treats every non-normal label as the positive class; the
  suitability of that assumption for a particular dataset needs validation.
- The code expects labeled input even when Isolation Forest is selected.
- Trained models are not persisted; the pipeline writes CSV summaries and
  intermediate data, evaluation summaries, weights, feature importance, and
  risk results, but no serialized model files.
- No automated test suite is present in the supplied project.

## Repository publication checklist

- Confirm and add the authoritative dataset citation and license before
  distributing the dataset or any derived example data.
- Review all project and output files locally before publishing.
- Keep `.env`, local datasets, uploaded CSVs, virtual environments, caches,
  model artifacts, and generated outputs out of Git.
- Do not describe model performance as validated without an appropriate
  independent evaluation.
