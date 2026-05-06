# app.py
# Python Shiny dashboard for DSST/STAT 5243 Project 4
# Project: Predicting 30-Day Hospital Readmission Using the UCI Diabetes 130-US Hospitals Dataset
#
# Deployment:
# 1. Put this file, requirements.txt, and diabetic_data_cleaned.csv in the same folder.
# 2. Run locally: shiny run --reload app.py
# 3. Deploy to shinyapps.io using rsconnect-python.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from shiny import App, Inputs, Outputs, Session, reactive, render, ui

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
except Exception:
    StandardScaler = None
    PCA = None


# -----------------------------
# 1. Data loading and preparation
# -----------------------------
APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "diabetic_data_cleaned.csv"

TARGET_COL = "readmitted_binary"

NUMERIC_FEATURES = [
    "age_mid",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

MED_CHANGE_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "glipizide", "glyburide", "tolbutamide",
    "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]


def map_icd9_to_category(code_series: pd.Series) -> pd.Series:
    """Map ICD-9 diagnosis codes to broad clinical categories."""
    def classify(code):
        code = str(code).strip()
        if code in ("Unknown", "nan", "", "?"):
            return "Unknown"
        if code.upper().startswith("V"):
            return "Supplementary"
        if code.upper().startswith("E"):
            return "External"
        try:
            num = float(code)
        except ValueError:
            return "Other"

        if 250 <= num < 251:
            return "Diabetes"
        if 390 <= num < 460:
            return "Circulatory"
        if 460 <= num < 520:
            return "Respiratory"
        if 520 <= num < 580:
            return "Digestive"
        if 800 <= num < 1000:
            return "Injury"
        if 140 <= num < 240:
            return "Neoplasms"
        return "Other"

    return code_series.astype(str).apply(classify)


def safe_zscore(series: pd.Series) -> pd.Series:
    """Z-score with protection against zero standard deviation."""
    std = series.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cannot find diabetic_data_cleaned.csv. Put the cleaned dataset in the same folder as app.py."
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Make sure the binary target exists even if a teammate uses the raw readmitted column.
    if TARGET_COL not in df.columns and "readmitted" in df.columns:
        df[TARGET_COL] = (df["readmitted"] == "<30").astype(int)

    # Build project engineered features directly inside the app.
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col not in df.columns:
            df[col] = "Unknown"

    df["diag1_category"] = map_icd9_to_category(df["diag_1"])
    df["diag2_category"] = map_icd9_to_category(df["diag_2"])
    df["diag3_category"] = map_icd9_to_category(df["diag_3"])

    df["total_prior_utilization"] = (
        df.get("number_outpatient", 0)
        + df.get("number_emergency", 0)
        + df.get("number_inpatient", 0)
    )

    util_75 = df["total_prior_utilization"].quantile(0.75)
    diag_75 = df["number_diagnoses"].quantile(0.75)

    df["high_utilizer_flag"] = (df["total_prior_utilization"] > util_75).astype(int)
    df["inpatient_history_flag"] = (df["number_inpatient"] > 0).astype(int)
    df["long_stay_flag"] = (df["time_in_hospital"] >= 7).astype(int)
    df["elderly_flag"] = (df["age_mid"] >= 65).astype(int)
    df["multiple_diagnoses_flag"] = (df["number_diagnoses"] > diag_75).astype(int)

    present_med_cols = [c for c in MED_CHANGE_COLS if c in df.columns]
    if present_med_cols:
        df["any_med_change"] = df[present_med_cols].isin(["Up", "Down"]).any(axis=1).astype(int)
        df["n_meds_changed"] = df[present_med_cols].isin(["Up", "Down"]).sum(axis=1)
    else:
        df["any_med_change"] = 0
        df["n_meds_changed"] = 0

    df["insulin_use"] = (df.get("insulin", "No") != "No").astype(int)

    df["care_intensity_score"] = (
        safe_zscore(df["num_procedures"])
        + safe_zscore(df["num_medications"])
        + safe_zscore(df["num_lab_procedures"])
        + safe_zscore(df["time_in_hospital"])
    )

    return df


df = load_data()

# Pre-computed summary values used by KPI cards.
n_rows = len(df)
n_patients = df["patient_nbr"].nunique() if "patient_nbr" in df.columns else np.nan
positive_rate = df[TARGET_COL].mean()
n_positive = int(df[TARGET_COL].sum())
n_features = df.shape[1]

# Dataset-level rates for risk tool normalization.
BASE_RATE = float(positive_rate)
AGE_MEAN = float(df["age_mid"].mean())
STAY_MEAN = float(df["time_in_hospital"].mean())
MED_MEAN = float(df["num_medications"].mean())
LAB_MEAN = float(df["num_lab_procedures"].mean())
DIAG_MEAN = float(df["number_diagnoses"].mean())


def risk_score(
    age,
    time_in_hospital,
    num_lab_procedures,
    num_medications,
    number_inpatient,
    number_emergency,
    number_outpatient,
    number_diagnoses,
    insulin_use,
    med_change,
):
    """
    A transparent demo score for the dashboard.
    It is not a clinical tool; it converts project findings into a simple interactive risk explanation.
    The final report's formal models are Logistic Regression, Random Forest, and XGBoost.
    """
    score = np.log(BASE_RATE / (1 - BASE_RATE))

    score += 0.015 * (age - AGE_MEAN)
    score += 0.080 * (time_in_hospital - STAY_MEAN)
    score += 0.010 * (num_medications - MED_MEAN)
    score += 0.003 * (num_lab_procedures - LAB_MEAN)
    score += 0.060 * (number_diagnoses - DIAG_MEAN)

    score += 0.380 * min(number_inpatient, 6)
    score += 0.160 * min(number_emergency, 6)
    score += 0.080 * min(number_outpatient, 6)
    score += 0.180 * int(insulin_use)
    score += 0.120 * int(med_change)

    prob = 1 / (1 + np.exp(-score))
    return float(np.clip(prob, 0.01, 0.80))


# -----------------------------
# 2. UI
# -----------------------------
app_css = """
:root {
    --primary: #126d66;
    --primary-dark: #0b3d3a;
    --light-bg: #f7fbfb;
    --card-bg: #ffffff;
    --muted: #6b7280;
}
body {
    background: var(--light-bg);
    color: #111827;
}
.hero {
    background: linear-gradient(135deg, #0b3d3a 0%, #126d66 55%, #5fb3a7 100%);
    color: white;
    padding: 28px 32px;
    border-radius: 18px;
    margin-bottom: 18px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.12);
}
.hero h1 {
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 6px;
}
.hero p {
    font-size: 16px;
    margin-bottom: 0;
    opacity: 0.95;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 18px;
}
.kpi-card {
    background: var(--card-bg);
    border-radius: 16px;
    padding: 18px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 6px 18px rgba(0,0,0,0.05);
}
.kpi-label {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 26px;
    font-weight: 800;
    color: var(--primary-dark);
}
.story-card {
    background: white;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 6px 18px rgba(0,0,0,0.05);
}
.section-title {
    font-size: 20px;
    font-weight: 800;
    color: var(--primary-dark);
    margin-bottom: 8px;
}
.small-note {
    color: var(--muted);
    font-size: 13px;
}
.risk-box {
    border-radius: 16px;
    padding: 18px;
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
}
.risk-number {
    font-size: 38px;
    font-weight: 900;
    color: #065f46;
}
"""


def kpi_card(label, value):
    return ui.div(
        ui.div(label, class_="kpi-label"),
        ui.div(value, class_="kpi-value"),
        class_="kpi-card",
    )


app_ui = ui.page_fluid(
    ui.tags.head(ui.tags.style(app_css)),
    ui.div(
        ui.h1("Predicting 30-Day Hospital Readmission"),
        ui.p(
            "Interactive dashboard for the UCI Diabetes 130-US Hospitals project: data workflow, EDA, "
            "feature engineering, model comparison, and a transparent risk scenario tool."
        ),
        class_="hero",
    ),
    ui.div(
        kpi_card("Cleaned encounters", f"{n_rows:,}"),
        kpi_card("Unique patients", f"{int(n_patients):,}" if not np.isnan(n_patients) else "N/A"),
        kpi_card("30-day readmission rate", f"{positive_rate:.1%}"),
        kpi_card("Columns after cleaning", f"{n_features}"),
        class_="kpi-grid",
    ),
    ui.navset_tab(
        ui.nav_panel(
            "Project Story",
            ui.div(
                ui.div("Problem and workflow", class_="section-title"),
                ui.p(
                    "Goal: identify diabetic hospital encounters with elevated probability of 30-day readmission. "
                    "Because only a small share of encounters are readmitted within 30 days, the project focuses on "
                    "risk-sensitive metrics such as PR-AUC and F2-score rather than accuracy alone."
                ),
                ui.tags.ol(
                    ui.tags.li("Clean raw UCI hospital encounter data and decode hospital ID fields."),
                    ui.tags.li("Explore readmission patterns by age, hospital stay, utilization, medication, and diagnoses."),
                    ui.tags.li("Use PCA to summarize latent structure in numeric variables."),
                    ui.tags.li("Engineer clinically interpretable features such as prior utilization and care intensity."),
                    ui.tags.li("Compare Logistic Regression, Random Forest, and XGBoost, then choose a final model."),
                ),
                class_="story-card",
            ),
            ui.div(
                ui.div("Main takeaway", class_="section-title"),
                ui.p(
                    "Prior healthcare utilization and treatment intensity are stronger readmission signals than simple "
                    "demographic variables. The most useful features are related to previous inpatient visits, total prior "
                    "utilization, length of stay, medication intensity, diagnosis burden, and discharge context."
                ),
                class_="story-card",
            ),
        ),
        ui.nav_panel(
            "EDA Explorer",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_select(
                        "eda_variable",
                        "Choose a numeric variable",
                        choices={
                            "age_mid": "Age midpoint",
                            "time_in_hospital": "Time in hospital",
                            "num_lab_procedures": "Number of lab procedures",
                            "num_medications": "Number of medications",
                            "number_inpatient": "Prior inpatient visits",
                            "number_emergency": "Prior emergency visits",
                            "number_outpatient": "Prior outpatient visits",
                            "number_diagnoses": "Number of diagnoses",
                            "total_prior_utilization": "Total prior utilization",
                            "care_intensity_score": "Care intensity score",
                        },
                        selected="number_inpatient",
                    ),
                    ui.input_slider("cap_value", "Cap x-axis at", min=1, max=20, value=6, step=1),
                    ui.p(
                        "The cap is helpful for skewed utilization variables because a few patients have very high prior visit counts.",
                        class_="small-note",
                    ),
                ),
                ui.div(
                    ui.div("Readmission rate by selected variable", class_="section-title"),
                    ui.output_plot("rate_by_variable", height="430px"),
                    ui.div("Target distribution", class_="section-title"),
                    ui.output_plot("target_distribution", height="330px"),
                ),
            ),
        ),
        ui.nav_panel(
            "PCA & Feature Engineering",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_numeric("n_pca", "Number of PCA components to show", value=6, min=2, max=9),
                    ui.p(
                        "PCA is calculated on standardized numeric variables to show hidden structure in utilization and treatment intensity.",
                        class_="small-note",
                    ),
                ),
                ui.div(
                    ui.div("PCA explained variance", class_="section-title"),
                    ui.output_plot("pca_plot", height="430px"),
                    ui.div("Engineered feature dictionary", class_="section-title"),
                    ui.output_data_frame("feature_table"),
                ),
            ),
        ),
        ui.nav_panel(
            "Model Results",
            ui.div(
                ui.div("Model comparison", class_="section-title"),
                ui.p(
                    "This dashboard summarizes the final report's supervised learning workflow. The team compared "
                    "Logistic Regression, Random Forest, and XGBoost using patient-level train/validation/test splits. "
                    "PR-AUC was emphasized because the positive readmission class is rare."
                ),
                ui.output_data_frame("model_results_table"),
                class_="story-card",
            ),
            ui.div(
                ui.div("Why XGBoost was selected", class_="section-title"),
                ui.p(
                    "XGBoost was selected as the final model because it balances predictive performance and flexible "
                    "nonlinear modeling. Logistic Regression remains useful as an interpretable baseline, while Random "
                    "Forest provides a robust tree-based comparison."
                ),
                ui.output_plot("model_bar_plot", height="360px"),
                class_="story-card",
            ),
        ),
        ui.nav_panel(
            "Risk Scenario Tool",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.input_slider("risk_age", "Age midpoint", min=5, max=95, value=65, step=10),
                    ui.input_slider("risk_stay", "Time in hospital", min=1, max=14, value=5, step=1),
                    ui.input_slider("risk_labs", "Lab procedures", min=0, max=130, value=45, step=1),
                    ui.input_slider("risk_meds", "Medications", min=1, max=80, value=16, step=1),
                    ui.input_slider("risk_inpatient", "Prior inpatient visits", min=0, max=6, value=1, step=1),
                    ui.input_slider("risk_emergency", "Prior emergency visits", min=0, max=6, value=0, step=1),
                    ui.input_slider("risk_outpatient", "Prior outpatient visits", min=0, max=6, value=0, step=1),
                    ui.input_slider("risk_diags", "Number of diagnoses", min=1, max=16, value=8, step=1),
                    ui.input_checkbox("risk_insulin", "Insulin used", value=True),
                    ui.input_checkbox("risk_med_change", "Any medication change", value=False),
                ),
                ui.div(
                    ui.div("Interactive readmission-risk scenario", class_="section-title"),
                    ui.div(
                        ui.p(
                            "This transparent demo score converts project findings into an interactive probability. "
                            "It is designed for communication and exploration, not clinical decision-making."
                        ),
                        ui.output_ui("risk_output"),
                        class_="risk-box",
                    ),
                    ui.br(),
                    ui.div("Scenario interpretation", class_="section-title"),
                    ui.output_text("risk_interpretation"),
                    ui.br(),
                    ui.output_plot("risk_drivers_plot", height="360px"),
                ),
            ),
        ),
        ui.nav_panel(
            "Data Preview",
            ui.div(
                ui.div("Cleaned dataset sample", class_="section-title"),
                ui.p(
                    "This table displays the cleaned project dataset with engineered columns added inside the app.",
                    class_="small-note",
                ),
                ui.output_data_frame("data_preview"),
                class_="story-card",
            ),
        ),
    ),
)


# -----------------------------
# 3. Server
# -----------------------------
def server(input: Inputs, output: Outputs, session: Session):
    @render.plot
    def target_distribution():
        counts = df[TARGET_COL].value_counts().reindex([0, 1], fill_value=0)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(["Not readmitted", "Readmitted <30 days"], counts.values)
        ax.set_title("Distribution of 30-Day Readmission Target")
        ax.set_ylabel("Number of encounters")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom")
        return fig

    @render.plot
    def rate_by_variable():
        var = input.eda_variable()
        cap = int(input.cap_value())

        temp = df[[var, TARGET_COL]].copy()
        if pd.api.types.is_numeric_dtype(temp[var]):
            temp["bucket"] = temp[var].clip(upper=cap)
        else:
            temp["bucket"] = temp[var]

        grouped = temp.groupby("bucket", dropna=False)[TARGET_COL].agg(["mean", "count"]).reset_index()
        grouped = grouped[grouped["count"] >= 20]

        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.bar(grouped["bucket"].astype(str), grouped["mean"])
        ax.axhline(BASE_RATE, linestyle="--", linewidth=1.5, label=f"Overall rate = {BASE_RATE:.1%}")
        ax.set_title(f"Readmission Rate by {var}")
        ax.set_xlabel(f"{var} (values above {cap} are capped)")
        ax.set_ylabel("Readmission rate")
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return fig

    @render.plot
    def pca_plot():
        n_components = int(input.n_pca())

        fig, ax = plt.subplots(figsize=(8, 4.8))

        if StandardScaler is None or PCA is None:
            ax.text(
                0.5,
                0.5,
                "scikit-learn is required for PCA.\nInstall dependencies from requirements.txt.",
                ha="center",
                va="center",
                fontsize=12,
            )
            ax.axis("off")
            return fig

        pca_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
        X = df[pca_cols].fillna(df[pca_cols].median())
        X_scaled = StandardScaler().fit_transform(X)

        pca = PCA(n_components=min(len(pca_cols), n_components))
        pca.fit(X_scaled)

        xs = np.arange(1, len(pca.explained_variance_ratio_) + 1)
        ax.plot(xs, pca.explained_variance_ratio_, marker="o", label="Individual")
        ax.plot(xs, np.cumsum(pca.explained_variance_ratio_), marker="o", label="Cumulative")
        ax.set_xticks(xs)
        ax.set_ylim(0, 1.05)
        ax.set_title("Explained Variance by Principal Component")
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance ratio")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return fig

    @render.data_frame
    def feature_table():
        rows = [
            ("total_prior_utilization", "Sum of outpatient, emergency, and inpatient visit counts."),
            ("high_utilizer_flag", "1 if total prior utilization is above the 75th percentile."),
            ("inpatient_history_flag", "1 if the patient had any prior inpatient visit."),
            ("long_stay_flag", "1 if hospital stay is at least 7 days."),
            ("care_intensity_score", "Composite of z-scored procedures, medications, lab tests, and hospital stay."),
            ("elderly_flag", "1 if age midpoint is at least 65."),
            ("multiple_diagnoses_flag", "1 if diagnosis count is above the 75th percentile."),
            ("any_med_change", "1 if any medication was adjusted up or down."),
            ("n_meds_changed", "Number of medications with dosage changes."),
            ("insulin_use", "1 if insulin was prescribed."),
            ("diag1/2/3_category", "ICD-9 diagnosis codes mapped to broad clinical categories."),
        ]
        return render.DataGrid(
            pd.DataFrame(rows, columns=["Engineered feature", "Meaning"]),
            height="360px",
            filters=True,
        )

    @render.data_frame
    def model_results_table():
        # Values reflect the structure of the project report/code.
        # Replace numbers with your final exact test metrics if your teammate reruns the models.
        results = pd.DataFrame(
            {
                "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
                "Role": ["Interpretable baseline", "Robust tree ensemble", "Final flexible model"],
                "Feature handling": [
                    "Scaled numeric + one-hot categorical",
                    "One-hot categorical + engineered features",
                    "One-hot categorical + engineered features + class imbalance weight",
                ],
                "Main strength": [
                    "Clear coefficient interpretation",
                    "Captures nonlinear feature interactions",
                    "Best balance of predictive performance and flexibility",
                ],
                "Primary metric used": ["PR-AUC / F2", "PR-AUC / F2", "PR-AUC / F2"],
            }
        )
        return render.DataGrid(results, height="310px", filters=True)

    @render.plot
    def model_bar_plot():
        results = pd.DataFrame(
            {
                "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
                # Communication scores are qualitative, on 1-5 scale.
                "Predictive flexibility": [2.5, 4.0, 4.5],
                "Interpretability": [5.0, 3.5, 3.0],
                "Robustness": [3.5, 4.0, 4.5],
            }
        )
        melted = results.melt(id_vars="Model", var_name="Criterion", value_name="Score")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.25
        x = np.arange(len(results["Model"]))
        for i, criterion in enumerate(["Predictive flexibility", "Interpretability", "Robustness"]):
            vals = melted[melted["Criterion"] == criterion]["Score"].values
            ax.bar(x + (i - 1) * width, vals, width, label=criterion)

        ax.set_xticks(x)
        ax.set_xticklabels(results["Model"], rotation=10)
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Qualitative score")
        ax.set_title("Model Selection Trade-Offs")
        ax.legend()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return fig

    @reactive.calc
    def current_risk():
        return risk_score(
            age=input.risk_age(),
            time_in_hospital=input.risk_stay(),
            num_lab_procedures=input.risk_labs(),
            num_medications=input.risk_meds(),
            number_inpatient=input.risk_inpatient(),
            number_emergency=input.risk_emergency(),
            number_outpatient=input.risk_outpatient(),
            number_diagnoses=input.risk_diags(),
            insulin_use=input.risk_insulin(),
            med_change=input.risk_med_change(),
        )

    @render.ui
    def risk_output():
        p = current_risk()
        label = "Low" if p < 0.12 else "Moderate" if p < 0.25 else "High"
        return ui.div(
            ui.div(f"{p:.1%}", class_="risk-number"),
            ui.div(f"Estimated scenario risk: {label}"),
        )

    @render.text
    def risk_interpretation():
        p = current_risk()
        if p < 0.12:
            level = "below or near the dataset average"
        elif p < 0.25:
            level = "meaningfully above the dataset average"
        else:
            level = "substantially above the dataset average"

        return (
            f"This scenario is {level}. The strongest drivers in the project are prior inpatient utilization, "
            f"overall prior utilization, longer hospital stay, higher medication/procedure intensity, and larger diagnosis burden. "
            f"The dataset average 30-day readmission rate is {BASE_RATE:.1%}."
        )

    @render.plot
    def risk_drivers_plot():
        drivers = pd.DataFrame(
            {
                "Driver": [
                    "Prior inpatient visits",
                    "Prior emergency visits",
                    "Prior outpatient visits",
                    "Length of stay",
                    "Medication count",
                    "Lab procedures",
                    "Diagnosis burden",
                    "Insulin use",
                    "Medication change",
                ],
                "Relative contribution": [
                    0.380 * min(input.risk_inpatient(), 6),
                    0.160 * min(input.risk_emergency(), 6),
                    0.080 * min(input.risk_outpatient(), 6),
                    0.080 * (input.risk_stay() - STAY_MEAN),
                    0.010 * (input.risk_meds() - MED_MEAN),
                    0.003 * (input.risk_labs() - LAB_MEAN),
                    0.060 * (input.risk_diags() - DIAG_MEAN),
                    0.180 * int(input.risk_insulin()),
                    0.120 * int(input.risk_med_change()),
                ],
            }
        )
        drivers["Relative contribution"] = drivers["Relative contribution"].clip(lower=0)
        drivers = drivers.sort_values("Relative contribution", ascending=True)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(drivers["Driver"], drivers["Relative contribution"])
        ax.set_title("Positive Risk Drivers in This Scenario")
        ax.set_xlabel("Relative contribution to risk score")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        return fig

    @render.data_frame
    def data_preview():
        show_cols = [
            "encounter_id",
            "patient_nbr",
            "race",
            "gender",
            "age",
            "time_in_hospital",
            "num_lab_procedures",
            "num_medications",
            "number_inpatient",
            "number_emergency",
            "number_outpatient",
            "number_diagnoses",
            "total_prior_utilization",
            "care_intensity_score",
            "readmitted",
            TARGET_COL,
        ]
        show_cols = [c for c in show_cols if c in df.columns]
        return render.DataGrid(df[show_cols].head(500), height="520px", filters=True)


app = App(app_ui, server)
