from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from src.models import get_model_registry

from src.pipeline import run_pipeline
from src.utils import ensure_output_dir, find_col, list_csv_files


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR = DATA_DIR / "uploaded"

MODEL_RESULTS_FILE = OUTPUTS_DIR / "selected_model_comparison_results.csv"
WEIGHTS_FILE = OUTPUTS_DIR / "selected_model_weights.csv"
RISK_FILE = OUTPUTS_DIR / "selected_behavioral_risk_results.csv"
FEATURE_FILE = OUTPUTS_DIR / "feature_importance.csv"

RISK_CATEGORIES = ["Low", "Medium", "High"]


def apply_global_style() -> None:
	st.markdown(
		"""
		<style>
			.main .block-container {
				padding-top: 1.25rem;
				padding-bottom: 1.5rem;
			}
			h1, h2, h3 {
				letter-spacing: 0.2px;
			}
			.stAlert {
				border-radius: 0.6rem;
			}
		</style>
		""",
		unsafe_allow_html=True,
	)


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> pd.DataFrame | None:
	if not path.exists():
		return None
	try:
		return pd.read_csv(path)
	except Exception:
		return None


def required_file_warning(path: Path) -> None:
	st.warning(f"Missing required output file: {path.name}")
	st.info("Run analysis from the Dataset and Model Selection page.")


def build_search_mask(df: pd.DataFrame, query: str) -> pd.Series:
	if not query.strip():
		return pd.Series([True] * len(df), index=df.index)
	query_lower = query.strip().lower()
	return (
		df.astype(str)
		.apply(lambda col: col.str.lower().str.contains(query_lower, na=False))
		.any(axis=1)
	)


def save_uploaded_dataset(uploaded_file) -> Path:
	ensure_output_dir(UPLOADS_DIR)
	target = UPLOADS_DIR / uploaded_file.name
	target.write_bytes(uploaded_file.getbuffer())
	return target


def get_current_results() -> dict[str, pd.DataFrame | None]:
	metrics_df = st.session_state.get("metrics_df")
	weights_df = st.session_state.get("weights_df")
	risk_df = st.session_state.get("risk_df")
	feature_df = st.session_state.get("feature_df")

	return {
		"metrics": metrics_df if metrics_df is not None else load_csv(MODEL_RESULTS_FILE),
		"weights": weights_df if weights_df is not None else load_csv(WEIGHTS_FILE),
		"risk": risk_df if risk_df is not None else load_csv(RISK_FILE),
		"feature": feature_df if feature_df is not None else load_csv(FEATURE_FILE),
	}


def page_dataset_and_selection() -> None:
	st.subheader("Dataset and Model Selection")
	st.write("Upload a CSV or select an existing file, choose models, and run dynamic analysis.")

	registry = get_model_registry()
	model_keys = list(registry.keys())
	model_labels = {k: registry[k].display_name for k in model_keys}

	source_mode = st.radio("Dataset source", options=["Upload CSV", "Existing CSV"], horizontal=True)

	dataset_path: Path | None = None
	if source_mode == "Upload CSV":
		uploaded = st.file_uploader("Upload dataset CSV", type=["csv"])
		if uploaded is not None:
			dataset_path = save_uploaded_dataset(uploaded)
			st.info(f"Using uploaded dataset: {dataset_path.name}")
	else:
		available_files = list_csv_files(DATA_DIR)
		selected_file = st.selectbox(
			"Select dataset from data folder",
			options=[""] + [str(p) for p in available_files],
			index=0,
		)
		custom_path = st.text_input("Or enter a custom dataset path", value="")

		if custom_path.strip():
			path_candidate = Path(custom_path.strip())
			dataset_path = path_candidate
		elif selected_file:
			dataset_path = Path(selected_file)

	selected_models = st.multiselect(
		"Choose one or more models",
		options=model_keys,
		default=["logistic_regression", "random_forest", "isolation_forest"],
		format_func=lambda key: model_labels[key],
	)

	c1, c2 = st.columns(2)
	c1.write(f"Selected dataset: {dataset_path.name if dataset_path else 'None'}")
	c2.write("Selected models: " + (", ".join(model_labels[m] for m in selected_models) if selected_models else "None"))

	run_clicked = st.button("Run Analysis", type="primary")
	if run_clicked:
		if dataset_path is None:
			st.warning("Please upload or select a dataset CSV.")
			return
		if not dataset_path.exists():
			st.warning(f"Dataset path does not exist: {dataset_path}")
			return
		if not selected_models:
			st.warning("Please select at least one model.")
			return

		with st.spinner("Running full dynamic analysis pipeline..."):
			try:
				result = run_pipeline(dataset_path=dataset_path, selected_model_keys=selected_models, output_dir=OUTPUTS_DIR)
			except ValueError as exc:
				st.error(str(exc))
				st.info("Check your dataset fields, especially label-like columns (behavior_type/label/anomaly/class).")
				return
			except Exception as exc:
				st.error(f"Analysis failed: {exc}")
				return

		st.session_state["dataset_path"] = str(dataset_path)
		st.session_state["selected_models"] = selected_models
		st.session_state["metrics_df"] = result["results_summary"]
		st.session_state["weights_df"] = result["weights"]
		st.session_state["risk_df"] = result["risk_results"]
		st.session_state["feature_df"] = result["feature_importance"]
		st.success("Analysis complete. Results saved in outputs/ and available across all dashboard pages.")


def page_model_performance(results: dict[str, pd.DataFrame | None]) -> None:
	st.subheader("Model Performance")
	df = results["metrics"]
	if df is None or df.empty:
		required_file_warning(MODEL_RESULTS_FILE)
		return

	model_col = find_col(df, ["Model", "model_name"])
	if model_col is None:
		st.error("Model name column was not found in model results.")
		return

	metric_cols = [
		find_col(df, ["Accuracy"]),
		find_col(df, ["Precision"]),
		find_col(df, ["Recall"]),
		find_col(df, ["F1_Score", "F1 Score", "f1"]),
	]
	metric_cols = [c for c in metric_cols if c is not None]

	# Warn if any two models have identical metric rows.
	if model_col is not None and metric_cols:
		pairs_with_identical_metrics: list[str] = []
		for i in range(len(df)):
			for j in range(i + 1, len(df)):
				left = df.iloc[i]
				right = df.iloc[j]
				is_same = all(float(left[c]) == float(right[c]) for c in metric_cols)
				if is_same:
					pairs_with_identical_metrics.append(f"{left[model_col]} and {right[model_col]}")
		# Identical metric rows detection retained for debugging, but UI warning suppressed.

	st.dataframe(df[[model_col] + metric_cols], use_container_width=True, hide_index=True)

	# Get specific metric columns for the custom B&W chart
	accuracy_col = find_col(df, ["Accuracy"])
	precision_col = find_col(df, ["Precision"])
	recall_col = find_col(df, ["Recall"])
	f1_col = find_col(df, ["F1_Score", "F1 Score", "f1"])
	
	if all([accuracy_col, precision_col, recall_col, f1_col]):
		# Prepare data
		models = df[model_col].astype(str).values
		x_pos = range(len(models))
		
		accuracy = df[accuracy_col].astype(float).values
		precision = df[precision_col].astype(float).values
		recall = df[recall_col].astype(float).values
		f1_scores = df[f1_col].astype(float).values
		
		# Create matplotlib figure optimized for B&W printing
		fig, ax = plt.subplots(figsize=(13, 6.5), dpi=100)
		
		bar_width = 0.18
		
		# Stagger bar positions for 4 metrics
		accuracy_pos = [x - 1.5 * bar_width for x in x_pos]
		precision_pos = [x - 0.5 * bar_width for x in x_pos]
		recall_pos = [x + 0.5 * bar_width for x in x_pos]
		f1_pos = [x + 1.5 * bar_width for x in x_pos]
		
		# Plot bars with distinct styles: 
		# - Accuracy: solid dark gray bars
		ax.bar(accuracy_pos, accuracy, bar_width, label="Accuracy (solid)", 
			   color="#333333", edgecolor="black", linewidth=1.3, alpha=0.9)
		
		# - Precision: hollow bars (no fill, only edgecolor with thick border)
		ax.bar(precision_pos, precision, bar_width, label="Precision (hollow)", 
			   facecolor="none", edgecolor="black", linewidth=2.2)
		
		# - Recall: light gray bars with '//' hatch pattern
		ax.bar(recall_pos, recall, bar_width, label="Recall (hatched //)", 
			   color="#b3b3b3", hatch="//", edgecolor="black", linewidth=1.3, alpha=0.8)
		
		# - F1-Score: medium gray bars with '..' hatch pattern
		ax.bar(f1_pos, f1_scores, bar_width, label="F1-Score (hatched ..)", 
			   color="#808080", hatch="..", edgecolor="black", linewidth=1.3, alpha=0.8)
		
		# Formatting
		ax.set_xlabel("Model", fontsize=12, fontweight="bold")
		ax.set_ylabel("Score", fontsize=12, fontweight="bold")
		ax.set_title("Model Performance Comparison (Grayscale & B&W Print Ready)", 
					 fontsize=13, fontweight="bold", pad=15)
		ax.set_ylim(0, 1.05)
		
		# Set x-axis labels
		ax.set_xticks(x_pos)
		ax.set_xticklabels(models, rotation=45, ha="right", fontsize=10)
		
		# Add grid for readability
		ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.8)
		ax.set_axisbelow(True)
		
		# Legend with clear distinction between solid, hollow, and hatched bars
		ax.legend(loc="best", framealpha=0.95, fontsize=10, 
				 title="Metrics", title_fontsize=10, edgecolor="black")
		
		# Spine styling for clarity
		ax.spines["top"].set_visible(False)
		ax.spines["right"].set_visible(False)
		
		plt.tight_layout()
		st.pyplot(fig, use_container_width=True)
	else:
		# Fallback to plotly if not all metrics are available
		long_df = df[[model_col] + metric_cols].melt(
			id_vars=[model_col],
			value_vars=metric_cols,
			var_name="Metric",
			value_name="Score",
		)
		fig = px.bar(long_df, x=model_col, y="Score", color="Metric", barmode="group", title="Model Performance Comparison")
		fig.update_layout(yaxis=dict(range=[0, 1.05]))
		st.plotly_chart(fig, use_container_width=True)

	f1_col = find_col(df, ["F1_Score", "F1 Score", "f1"])
	if f1_col is not None:
		best_idx = df[f1_col].astype(float).idxmax()
		st.success(f"Best-performing model (F1-score): {df.loc[best_idx, model_col]} ({float(df.loc[best_idx, f1_col]):.4f})")


def page_dynamic_weights(results: dict[str, pd.DataFrame | None]) -> None:
	st.subheader("Dynamic Model Weights")
	df = results["weights"]
	if df is None or df.empty:
		required_file_warning(WEIGHTS_FILE)
		return

	st.dataframe(df, use_container_width=True, hide_index=True)
	st.info("Weights are based on selected-model F1-scores and normalized so that total weight equals 1.")

	model_col = find_col(df, ["Model"])
	weight_col = find_col(df, ["Weight"])
	if model_col is not None and weight_col is not None:
		fig = px.bar(df, x=model_col, y=weight_col, title="Assigned Dynamic Weights")
		st.plotly_chart(fig, use_container_width=True)


def page_risk_monitoring(results: dict[str, pd.DataFrame | None]) -> None:
	st.subheader("Risk Monitoring")
	df = results["risk"]
	if df is None or df.empty:
		required_file_warning(RISK_FILE)
		return

	risk_col = find_col(df, ["risk_category", "risk_level"])
	score_col = find_col(df, ["behavioral_risk_score", "risk_score", "score"])
	user_col = find_col(df, ["user_id", "user", "num_users", "employee_id"])
	role_col = find_col(df, ["role", "job_role", "position"])
	time_col = find_col(df, ["timestamp", "time", "date", "datetime", "event_time"])

	filter_col, search_col = st.columns([1, 2])
	selected_risk = filter_col.selectbox("Risk Category", options=["All"] + RISK_CATEGORIES, index=0)
	query = search_col.text_input("Search across all columns")

	filtered = df.copy()
	if risk_col is not None and selected_risk != "All":
		filtered = filtered[filtered[risk_col].astype(str).str.title() == selected_risk]

	filtered = filtered[build_search_mask(filtered, query)]

	if score_col is not None:
		filtered[score_col] = pd.to_numeric(filtered[score_col], errors="coerce")
		filtered = filtered.sort_values(by=score_col, ascending=False)

	prediction_cols = [c for c in filtered.columns if c.endswith("_prediction")]
	score_cols = [c for c in filtered.columns if c.endswith("_score")]
	# Put the logistic score first when it exists so the table shows the model-specific score explicitly.
	preferred_score_order = [
		"logistic_regression_score",
		"logistic_score",
		"random_forest_score",
		"isolation_forest_score",
		"behavioral_risk_score",
	]
	ordered_score_cols = [col for col in preferred_score_order if col in score_cols]
	ordered_score_cols.extend([col for col in score_cols if col not in ordered_score_cols])

	# Warn if any model prediction columns are exactly identical.
	if len(prediction_cols) >= 2:
		identical_prediction_pairs: list[str] = []
		for i in range(len(prediction_cols)):
			for j in range(i + 1, len(prediction_cols)):
				c1_name = prediction_cols[i]
				c2_name = prediction_cols[j]
				if filtered[c1_name].equals(filtered[c2_name]):
					identical_prediction_pairs.append(f"{c1_name} and {c2_name}")
		if identical_prediction_pairs:
			st.warning(
				"Identical prediction columns detected: "
				+ "; ".join(identical_prediction_pairs)
			)

	preferred = [
		col
		for col in [user_col, role_col, risk_col, time_col]
		if col is not None and col in filtered.columns
	]
	display_cols = preferred + ordered_score_cols + prediction_cols
	if score_col is not None and score_col in filtered.columns and score_col not in ordered_score_cols:
		display_cols.append(score_col)
	display_cols = list(dict.fromkeys(display_cols))
	if not display_cols:
		display_cols = list(filtered.columns)

	c1, c2, c3, c4 = st.columns(4)
	c1.metric("Total Records", f"{len(filtered):,}")
	if risk_col is not None:
		counts = filtered[risk_col].astype(str).str.title().value_counts()
		c2.metric("High", int(counts.get("High", 0)))
		c3.metric("Medium", int(counts.get("Medium", 0)))
		c4.metric("Low", int(counts.get("Low", 0)))

	st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
	st.download_button(
		"Download filtered table as CSV",
		data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
		file_name="filtered_selected_behavioral_risk_results.csv",
		mime="text/csv",
	)


def page_feature_importance(results: dict[str, pd.DataFrame | None]) -> None:
	st.subheader("Feature Importance")
	df = results["feature"]
	if df is None or df.empty:
		required_file_warning(FEATURE_FILE)
		st.info("Feature importance is available when selected models include Random Forest or Decision Tree.")
		return

	feature_col = find_col(df, ["Feature", "feature"])
	importance_col = find_col(df, ["Importance", "importance"])
	model_col = find_col(df, ["Model", "model"])
	if feature_col is None or importance_col is None:
		st.warning("Feature importance columns are missing.")
		return

	model_options = ["All"]
	if model_col is not None:
		model_options += sorted(df[model_col].astype(str).unique().tolist())
	selected_model = st.selectbox("Model", options=model_options, index=0)

	plot_df = df.copy()
	if model_col is not None and selected_model != "All":
		plot_df = plot_df[plot_df[model_col].astype(str) == selected_model]

	plot_df[importance_col] = pd.to_numeric(plot_df[importance_col], errors="coerce")
	plot_df = plot_df.dropna(subset=[importance_col]).sort_values(by=importance_col, ascending=False)
	top_n = st.slider("Top features", min_value=5, max_value=min(30, len(plot_df)), value=min(15, len(plot_df)))
	top_df = plot_df.head(top_n)

	display_cols = [c for c in [model_col, feature_col, importance_col] if c is not None]
	st.dataframe(top_df[display_cols], use_container_width=True, hide_index=True)

	fig = px.bar(
		top_df.sort_values(by=importance_col, ascending=True),
		x=importance_col,
		y=feature_col,
		color=model_col if model_col is not None and selected_model == "All" else None,
		orientation="h",
		title="Feature Importance",
	)
	st.plotly_chart(fig, use_container_width=True)


def main() -> None:
	st.set_page_config(
		page_title="Identifying Security Threats in HR Systems",
		page_icon="📈",
		layout="wide",
		initial_sidebar_state="expanded",
	)
	apply_global_style()

	st.title("Identifying security threats in HR systems: a comprehensive analysis")
	st.caption("Flexible and extensible local analysis system")

	page = st.sidebar.radio(
		"Navigation",
		[
			"Dataset and Model Selection",
			"Model Performance",
			"Dynamic Weights",
			"Risk Monitoring",
			"Feature Importance",
		],
	)

	results = get_current_results()

	if page == "Dataset and Model Selection":
		page_dataset_and_selection()
	elif page == "Model Performance":
		page_model_performance(results)
	elif page == "Dynamic Weights":
		page_dynamic_weights(results)
	elif page == "Risk Monitoring":
		page_risk_monitoring(results)
	else:
		page_feature_importance(results)


if __name__ == "__main__":
	main()
