import io
import zipfile
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------
st.set_page_config(
    page_title="Poverty & Decent Work Analytics",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background: #f7f9fc; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e7ecf3;
        padding: 14px; border-radius: 12px;
    }
    h1, h2, h3 { color: #17365d; }
    .muted { color: #667085; }
</style>
""", unsafe_allow_html=True)

POVERTY_ZIP_URL = "https://github.com/r18440140-lang/poverties/archive/refs/heads/main.zip"
POVERTY_CSV = "poverty_dataset_clean.csv"

DECENT_WORK_ZIP_URL = "https://github.com/girlyflores21/Decent_Work_Statistics/archive/refs/heads/main.zip"
DECENT_WORK_CSV = "Decent_Work_Statistics_Processed.csv"

POVERTY_FEATURES = [
    "Region", "Geo_Level", "Threshold_2018", "Poor_Families_2018",
    "CV_2018", "SE_2018", "CI_Lower_2018", "CI_Upper_2018"
]
POVERTY_TARGET = "High_Poverty_2021"


# ---------------------------------------------------------
# DATA DOWNLOAD / LOAD HELPERS
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def download_csv_from_github(zip_url: str, csv_filename: str) -> pd.DataFrame:
    request = Request(zip_url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=45) as response:
        archive_data = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
        matches = [
            item for item in archive.namelist()
            if item.lower().endswith("/" + csv_filename.lower())
            or item.lower() == csv_filename.lower()
        ]
        if not matches:
            raise FileNotFoundError(
                f"Could not find {csv_filename} inside the GitHub ZIP archive."
            )
        with archive.open(matches[0]) as csv_file:
            return pd.read_csv(csv_file)


@st.cache_data(show_spinner=False)
def read_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool = False):
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_columns = [
        column for column in X.columns if column not in categorical_columns
    ]

    transformers = []
    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if numeric_columns:
        numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        numeric_pipeline = Pipeline(numeric_steps)
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    return ColumnTransformer(transformers, remainder="drop")


def evaluate_models(X, y, model_definitions, test_fraction=0.20, seed=42,
                    scale_numeric=False):
    """Fit models using one shared, stratified holdout split."""
    if y.nunique() != 2:
        raise ValueError("The selected target must contain exactly two classes.")
    if y.value_counts().min() < 2:
        raise ValueError("Each target class must have at least two records.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_fraction, random_state=seed, stratify=y
    )

    results = {}
    for model_name, estimator in model_definitions.items():
        pipeline = Pipeline([
            ("preprocess", make_preprocessor(X_train, scale_numeric)),
            ("model", estimator)
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        probabilities = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(X_test)[:, 1]

        results[model_name] = {
            "pipeline": pipeline,
            "predictions": predictions,
            "probabilities": probabilities,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
        }

    return results, y_test


def comparison_dataframe(results):
    return pd.DataFrame([
        {
            "Model": model_name,
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1-Score": result["f1"],
        }
        for model_name, result in results.items()
    ]).set_index("Model").sort_values("F1-Score", ascending=False)


def show_confusion_matrices(results, y_test, class_labels=("Low (0)", "High (1)")):
    model_names = list(results.keys())
    for start in range(0, len(model_names), 2):
        columns = st.columns(2)
        for offset, model_name in enumerate(model_names[start:start + 2]):
            result = results[model_name]
            matrix = confusion_matrix(y_test, result["predictions"], labels=[0, 1])
            figure, axis = plt.subplots(figsize=(5.2, 4.2))
            display = ConfusionMatrixDisplay(
                confusion_matrix=matrix,
                display_labels=list(class_labels)
            )
            display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
            axis.set_title(model_name)
            axis.grid(False)
            figure.tight_layout()
            columns[offset].pyplot(figure, use_container_width=True)
            plt.close(figure)


def show_roc_chart(results, y_test, title):
    figure, axis = plt.subplots(figsize=(8, 6))
    plotted = False
    for model_name, result in results.items():
        probabilities = result["probabilities"]
        if probabilities is None:
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test, probabilities, pos_label=1
        )
        area = auc(false_positive_rate, true_positive_rate)
        axis.plot(
            false_positive_rate, true_positive_rate, linewidth=2,
            label=f"{model_name} (AUC = {area:.4f})"
        )
        plotted = True

    axis.plot([0, 1], [0, 1], linestyle="--", color="gray",
              label="No-skill baseline")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("False Positive Rate (1 - Specificity)")
    axis.set_ylabel("True Positive Rate (Sensitivity)")
    axis.set_title(title)
    axis.grid(alpha=0.25)
    if plotted:
        axis.legend(loc="lower right", fontsize=9)
    figure.tight_layout()
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


# ---------------------------------------------------------
# SIDEBAR: LOAD BOTH DATASETS
# ---------------------------------------------------------
st.title("📊 Poverty & Decent Work Analytics Dashboard")
st.caption(
    "Descriptive analytics, predictive classification, model comparison, "
    "ROC curves and confusion matrices — based on the uploaded notebook."
)

with st.sidebar:
    st.header("Dataset settings")
    st.write("Use the GitHub datasets from the notebook or upload CSV files.")

    poverty_upload = st.file_uploader(
        "Upload Poverty CSV (optional)", type=["csv"], key="poverty_upload"
    )
    decent_upload = st.file_uploader(
        "Upload Decent Work CSV (optional)", type=["csv"], key="decent_upload"
    )

    st.divider()
    test_fraction = st.slider(
        "Test set proportion", min_value=0.15, max_value=0.40,
        value=0.20, step=0.05
    )
    random_seed = st.number_input(
        "Random state", min_value=0, max_value=9999, value=42, step=1
    )
    st.caption(
        "A single stratified train/test split is shared by the models "
        "within each dataset."
    )


def load_dataset(uploaded_file, zip_url, csv_name, label):
    if uploaded_file is not None:
        try:
            return read_uploaded_csv(uploaded_file.getvalue()), f"{label} uploaded CSV"
        except Exception as error:
            st.error(f"Unable to read the uploaded {label} CSV: {error}")
            return None, None
    try:
        with st.spinner(f"Downloading {label} dataset from GitHub..."):
            frame = download_csv_from_github(zip_url, csv_name)
        return frame, f"{label} GitHub dataset"
    except Exception as error:
        st.warning(
            f"Automatic download of the {label} dataset did not work. "
            f"Upload the CSV in the sidebar to continue."
        )
        st.caption(f"Expected filename: {csv_name}")
        st.caption(f"GitHub source: {zip_url}")
        st.exception(error)
        return None, None


poverty_df, poverty_source = load_dataset(
    poverty_upload, POVERTY_ZIP_URL, POVERTY_CSV, "Poverty"
)
decent_df, decent_source = load_dataset(
    decent_upload, DECENT_WORK_ZIP_URL, DECENT_WORK_CSV, "Decent Work"
)

if poverty_df is not None:
    poverty_df.columns = [str(column).strip() for column in poverty_df.columns]
if decent_df is not None:
    decent_df.columns = [str(column).strip() for column in decent_df.columns]

# Session state stores evaluated models between Streamlit reruns.
if "poverty_results" not in st.session_state:
    st.session_state["poverty_results"] = None
if "poverty_y_test" not in st.session_state:
    st.session_state["poverty_y_test"] = None
if "decent_results" not in st.session_state:
    st.session_state["decent_results"] = None
if "decent_y_test" not in st.session_state:
    st.session_state["decent_y_test"] = None


# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tabs = st.tabs([
    "Descriptive Analytics",
    "Poverty Predictive Analytics",
    "Poverty Comparison Matrix",
    "Poverty ROC & Confusion Matrix",
    "Decent Work Analytics",
    "Project Information"
])


# ---------------------------------------------------------
# 1. DESCRIPTIVE ANALYTICS (POVERTY DATASET)
# ---------------------------------------------------------
with tabs[0]:
    st.header("Descriptive Analytics — Poverty Dataset")
    if poverty_df is None:
        st.info("Load the Poverty CSV using the sidebar to view descriptive analytics.")
    else:
        if "Geo_Level" not in poverty_df.columns:
            st.error("The Poverty dataset is missing the Geo_Level column.")
        else:
            metric_columns = st.columns(4)
            metric_columns[0].metric("Total records", f"{len(poverty_df):,}")
            metric_columns[1].metric("Total columns", f"{len(poverty_df.columns):,}")
            metric_columns[2].metric(
                "Missing cells", f"{int(poverty_df.isna().sum().sum()):,}"
            )
            metric_columns[3].metric(
                "Duplicate rows", f"{int(poverty_df.duplicated().sum()):,}"
            )
            st.caption(f"Data source: {poverty_source}")

            with st.expander("Preview Poverty dataset"):
                st.dataframe(poverty_df.head(30), use_container_width=True)
                st.download_button(
                    "Download Poverty CSV",
                    poverty_df.to_csv(index=False).encode("utf-8"),
                    "poverty_dataset.csv",
                    "text/csv"
                )

            needed = {"Region", "Poor_Families_2021"}
            if not needed.issubset(poverty_df.columns):
                st.warning(
                    "Regional visualization requires Region and Poor_Families_2021."
                )
            else:
                regional = poverty_df[
                    numeric(poverty_df["Geo_Level"]).eq(1)
                ].copy()
                regional["Poor_Families_2021"] = numeric(
                    regional["Poor_Families_2021"]
                )
                regional = regional.dropna(
                    subset=["Region", "Poor_Families_2021"]
                ).sort_values("Poor_Families_2021", ascending=False)

                if regional.empty:
                    st.warning("No regional records with Geo_Level = 1 were found.")
                else:
                    left, right = st.columns(2)
                    with left:
                        st.subheader("Number of Poor Families by Region (2021)")
                        figure, axis = plt.subplots(figsize=(10, 5.5))
                        sns.barplot(
                            data=regional, x="Region",
                            y="Poor_Families_2021", color="steelblue", ax=axis
                        )
                        axis.set_xlabel("Region")
                        axis.set_ylabel("Poor Families (Dataset Values)")
                        axis.tick_params(axis="x", rotation=45)
                        axis.grid(axis="y", linestyle="--", alpha=0.5)
                        figure.tight_layout()
                        st.pyplot(figure, use_container_width=True)
                        plt.close(figure)

                    with right:
                        st.subheader("Regional Share of Poor Families (2021)")
                        total_poor = regional["Poor_Families_2021"].sum()
                        regional["Percentage"] = (
                            regional["Poor_Families_2021"] / total_poor * 100
                            if total_poor else 0
                        )
                        main_regions = regional[
                            regional["Percentage"] >= 3.0
                        ].copy()
                        other_regions = regional[
                            regional["Percentage"] < 3.0
                        ]
                        if not other_regions.empty:
                            others = pd.DataFrame({
                                "Region": ["Others (Remaining regions)"],
                                "Poor_Families_2021": [
                                    other_regions["Poor_Families_2021"].sum()
                                ],
                                "Percentage": [other_regions["Percentage"].sum()]
                            })
                            pie_data = pd.concat(
                                [main_regions, others], ignore_index=True
                            )
                        else:
                            pie_data = main_regions
                        if total_poor > 0:
                            figure, axis = plt.subplots(figsize=(8, 5.5))
                            axis.pie(
                                pie_data["Poor_Families_2021"],
                                labels=pie_data["Region"],
                                autopct="%1.1f%%",
                                startangle=140,
                                wedgeprops={"width": 0.38},
                                pctdistance=0.82
                            )
                            axis.set_title("Distribution of Poor Families")
                            figure.tight_layout()
                            st.pyplot(figure, use_container_width=True)
                            plt.close(figure)
                        else:
                            st.info("Cannot create the share chart because the total is zero.")

                    st.subheader("Regional data table")
                    st.dataframe(
                        regional[["Region", "Poor_Families_2021", "Percentage"]]
                        .style.format({
                            "Poor_Families_2021": "{:,.2f}",
                            "Percentage": "{:.2f}%"
                        }),
                        use_container_width=True
                    )

            scatter_columns = {"Threshold_2021", "Poor_Families_2021"}
            if scatter_columns.issubset(poverty_df.columns):
                st.subheader(
                    "Poverty Threshold vs Poor Families (2021) — 85 and Above"
                )
                scatter = poverty_df.copy()
                scatter["Threshold_2021"] = numeric(scatter["Threshold_2021"])
                scatter["Poor_Families_2021"] = numeric(
                    scatter["Poor_Families_2021"]
                )
                minimum = st.number_input(
                    "Minimum Poor_Families_2021 value",
                    min_value=0.0, value=85.0, step=5.0
                )
                scatter = scatter[
                    scatter["Poor_Families_2021"] >= minimum
                ].dropna(subset=["Threshold_2021", "Poor_Families_2021"])
                figure, axis = plt.subplots(figsize=(9, 5.5))
                sns.scatterplot(
                    data=scatter, x="Threshold_2021",
                    y="Poor_Families_2021", alpha=0.7,
                    color="coral", edgecolor="white", s=60, ax=axis
                )
                axis.set_xlabel("Poverty Threshold (2021)")
                axis.set_ylabel("Number of Poor Families (2021)")
                axis.grid(True, linestyle="--", alpha=0.5)
                figure.tight_layout()
                st.pyplot(figure, use_container_width=True)
                plt.close(figure)

            with st.expander("Descriptive statistics"):
                st.dataframe(
                    poverty_df.describe(include="all").transpose(),
                    use_container_width=True
                )


# ---------------------------------------------------------
# 2. POVERTY PREDICTIVE ANALYTICS (NOTEBOOK'S TWO MODELS)
# ---------------------------------------------------------
with tabs[1]:
    st.header("Predictive Analytics — High Poverty Classification")
    st.write(
        "This follows the notebook's Poverty model: the target is "
        "`High_Poverty_2021`, and the default predictors are the eight "
        "poverty features used in the notebook."
    )

    if poverty_df is None:
        st.info("Load the Poverty CSV in the sidebar first.")
    elif not set(POVERTY_FEATURES + [POVERTY_TARGET]).issubset(poverty_df.columns):
        st.error(
            "The dataset does not contain all required notebook columns: "
            + ", ".join(POVERTY_FEATURES + [POVERTY_TARGET])
        )
    else:
        feature_choices = st.multiselect(
            "Predictor columns",
            options=[column for column in poverty_df.columns if column != POVERTY_TARGET],
            default=POVERTY_FEATURES,
            key="poverty_features"
        )
        if st.button("Train Poverty Models", type="primary"):
            if not feature_choices:
                st.error("Select at least one predictor.")
            else:
                model_frame = poverty_df[feature_choices + [POVERTY_TARGET]].copy()
                model_frame[POVERTY_TARGET] = numeric(model_frame[POVERTY_TARGET])
                model_frame = model_frame.dropna(subset=[POVERTY_TARGET])
                model_frame = model_frame[
                    model_frame[POVERTY_TARGET].isin([0, 1])
                ]
                X = model_frame[feature_choices]
                y = model_frame[POVERTY_TARGET].astype(int)

                poverty_models = {
                    "Gaussian Naive Bayes": GaussianNB(),
                    "Decision Tree": DecisionTreeClassifier(random_state=42)
                }
                try:
                    results, y_test = evaluate_models(
                        X, y, poverty_models,
                        test_fraction=float(test_fraction),
                        seed=int(random_seed),
                        scale_numeric=False
                    )
                    st.session_state["poverty_results"] = results
                    st.session_state["poverty_y_test"] = y_test
                    st.success(
                        f"Models trained. Training records: "
                        f"{len(X) - len(y_test):,}; test records: {len(y_test):,}."
                    )
                except Exception as error:
                    st.error(f"Model training could not be completed: {error}")

        results = st.session_state.get("poverty_results")
        if results:
            st.subheader("Poverty model evaluation")
            best_model = max(results, key=lambda name: results[name]["f1"])
            a, b, c, d = st.columns(4)
            a.metric("Top model by F1", best_model)
            b.metric("Accuracy", f"{results[best_model]['accuracy']:.4f}")
            c.metric("Precision", f"{results[best_model]['precision']:.4f}")
            d.metric("F1-Score", f"{results[best_model]['f1']:.4f}")
            st.caption(
                "These are held-out test results. The app does not search "
                "different random seeds to force a target score."
            )


# ---------------------------------------------------------
# 3. POVERTY COMPARISON MATRIX
# ---------------------------------------------------------
with tabs[2]:
    st.header("Poverty Model Performance Comparison Matrix")
    results = st.session_state.get("poverty_results")
    if not results:
        st.info("Train the Poverty models in the previous tab first.")
    else:
        comparison = comparison_dataframe(results)
        st.dataframe(
            comparison.style.format("{:.4f}").background_gradient(
                cmap="Blues", axis=0
            ),
            use_container_width=True
        )
        metric_name = st.selectbox(
            "Select metric for model comparison",
            ["Accuracy", "Precision", "Recall", "F1-Score"],
            key="poverty_comparison_metric"
        )
        figure, axis = plt.subplots(figsize=(8, 4.5))
        sns.barplot(
            x=comparison.index, y=comparison[metric_name],
            color="steelblue", ax=axis
        )
        axis.set_ylim(0, 1)
        axis.set_ylabel(metric_name)
        axis.set_xlabel("Model")
        axis.set_title(f"Poverty Models — {metric_name}")
        figure.tight_layout()
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
        st.download_button(
            "Download Poverty Comparison Matrix",
            comparison.to_csv().encode("utf-8"),
            "poverty_model_comparison.csv",
            "text/csv"
        )


# ---------------------------------------------------------
# 4. POVERTY ROC CURVE + CONFUSION MATRICES
# ---------------------------------------------------------
with tabs[3]:
    st.header("Poverty ROC Curve & Confusion Matrix")
    results = st.session_state.get("poverty_results")
    y_test = st.session_state.get("poverty_y_test")
    if not results or y_test is None:
        st.info("Train the Poverty models in the Predictive Analytics tab first.")
    else:
        st.subheader("ROC Curve Comparison — Poverty Dataset")
        show_roc_chart(results, y_test, "ROC Curve Comparison (Poverty Dataset)")
        st.subheader("Confusion Matrices — Poverty Dataset")
        show_confusion_matrices(results, y_test)
        selected = st.selectbox(
            "Classification report model",
            list(results.keys()),
            key="poverty_report_model"
        )
        report = classification_report(
            y_test, results[selected]["predictions"],
            output_dict=True, zero_division=0
        )
        st.dataframe(
            pd.DataFrame(report).transpose().round(4),
            use_container_width=True
        )


# ---------------------------------------------------------
# 5. DECENT WORK DATASET - NOTEBOOK CELL 10
# ---------------------------------------------------------
with tabs[4]:
    st.header("Decent Work — High Unemployment Classification")
    st.write(
        "This is the separate Decent Work dataset section from the notebook. "
        "The target is created as `High_Unemployment`: 1 when Unemployment "
        "Rate is above the dataset median, otherwise 0. The models are "
        "Gaussian Naive Bayes, Decision Tree, Logistic Regression and Random Forest."
    )

    if decent_df is None:
        st.info("Load the Decent Work CSV in the sidebar to use this section.")
    elif "Unemployment Rate" not in decent_df.columns:
        st.error("The Decent Work dataset must contain 'Unemployment Rate'.")
    else:
        with st.expander("Preview Decent Work dataset"):
            st.dataframe(decent_df.head(25), use_container_width=True)
            st.download_button(
                "Download Decent Work CSV",
                decent_df.to_csv(index=False).encode("utf-8"),
                "Decent_Work_Statistics_Processed.csv",
                "text/csv"
            )

        if st.button("Train Decent Work Models", type="primary"):
            work_frame = decent_df.copy()
            work_frame["Unemployment Rate"] = numeric(
                work_frame["Unemployment Rate"]
            )
            median_rate = work_frame["Unemployment Rate"].median()
            work_frame = work_frame.dropna(subset=["Unemployment Rate"])
            work_frame["High_Unemployment"] = (
                work_frame["Unemployment Rate"] > median_rate
            ).astype(int)

            excluded = [
                "High_Unemployment", "Unemployment Rate", "Employment Rate"
            ]
            # The notebook excludes the original unemployment target and
            # the Employment Rate column from its predictors.
            X = work_frame.drop(
                columns=[column for column in excluded if column in work_frame.columns]
            )
            y = work_frame["High_Unemployment"]

            # Remove columns that are entirely empty and records with no
            # usable target. Preprocessing imputes remaining feature gaps.
            X = X.loc[:, X.notna().any(axis=0)]
            valid_columns = X.select_dtypes(
                include=["number", "object", "category", "bool"]
            ).columns.tolist()
            X = X[valid_columns]

            decent_models = {
                "Gaussian Naive Bayes": GaussianNB(),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Logistic Regression": LogisticRegression(
                    random_state=42, max_iter=1500
                ),
                "Random Forest": RandomForestClassifier(
                    random_state=42, n_estimators=250
                )
            }
            try:
                if X.shape[1] == 0:
                    raise ValueError("No usable predictor columns remain.")
                results, y_test = evaluate_models(
                    X, y, decent_models,
                    test_fraction=float(test_fraction),
                    seed=int(random_seed),
                    scale_numeric=True
                )
                st.session_state["decent_results"] = results
                st.session_state["decent_y_test"] = y_test
                st.success(
                    f"Four models trained using {len(y) - len(y_test):,} "
                    f"training rows and {len(y_test):,} test rows. "
                    f"Median unemployment rate: {median_rate:.4f}."
                )
            except Exception as error:
                st.error(f"Decent Work model training failed: {error}")

        results = st.session_state.get("decent_results")
        y_test = st.session_state.get("decent_y_test")
        if results and y_test is not None:
            st.subheader("Decent Work model comparison")
            comparison = comparison_dataframe(results)
            st.dataframe(
                comparison.style.format("{:.4f}").background_gradient(
                    cmap="Blues", axis=0
                ),
                use_container_width=True
            )
            st.subheader("Decent Work ROC Curve Matrix")
            show_roc_chart(
                results, y_test,
                "ROC Curve Comparison (Decent Work Dataset)"
            )
            st.subheader("Decent Work Confusion Matrices — Four Models")
            show_confusion_matrices(
                results, y_test,
                class_labels=("Low unemployment", "High unemployment")
            )
            st.download_button(
                "Download Decent Work Comparison Matrix",
                comparison.to_csv().encode("utf-8"),
                "decent_work_model_comparison.csv",
                "text/csv"
            )


# ---------------------------------------------------------
# 6. PROJECT INFORMATION
# ---------------------------------------------------------
with tabs[5]:
    st.header("Project Information")
    st.markdown("""
    ### Project scope

    This application follows the two datasets and analysis sections in the
    supplied `FinalProject (2).ipynb` notebook.

    **Poverty dataset**
    - Descriptive charts use regional records where `Geo_Level == 1`.
    - Regional bar chart: `Poor_Families_2021`.
    - Regional donut chart: groups regions below 3% into Others.
    - Scatter plot: `Threshold_2021` against `Poor_Families_2021`, with a
      default minimum of 85.
    - Predictive target: `High_Poverty_2021`.
    - Default predictors: `Region`, `Geo_Level`, `Threshold_2018`,
      `Poor_Families_2018`, `CV_2018`, `SE_2018`, `CI_Lower_2018`,
      `CI_Upper_2018`.
    - Models: Gaussian Naive Bayes and Decision Tree.
    - Outputs: accuracy, precision, recall, F1-score, comparison matrix,
      ROC curves and confusion matrices.

    **Decent Work dataset**
    - Target: `High_Unemployment`, created from whether `Unemployment Rate`
      is above the dataset median.
    - Predictors exclude `Unemployment Rate` and `Employment Rate`.
    - Models: Gaussian Naive Bayes, Decision Tree, Logistic Regression and
      Random Forest.
    - Outputs: model comparison, ROC curves and four confusion matrices.

    ### Data sources from the notebook
    - Poverty GitHub repository:
      `r18440140-lang/poverties`
    - Decent Work GitHub repository:
      `girlyflores21/Decent_Work_Statistics`

    ### Important modeling note
    The original notebook searches multiple random seeds for selected poverty
    model scores. This web application does not repeat that score-seeking
    procedure. It uses one shared stratified train/test split for a fairer,
    reproducible comparison. The results may therefore differ from the
    notebook's printed scores. The classification outputs are educational
    model estimates, not official government forecasts or causal findings.
    """)

st.divider()
st.caption(
    "Educational project • Built with Streamlit, pandas, scikit-learn, "
    "Matplotlib and Seaborn"
)
