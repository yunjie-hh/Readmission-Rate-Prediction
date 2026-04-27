# =============================================================================
# Feature Set Comparison: Full vs Reduced across LR, RF, and XGBoost
# Dataset: Diabetes 130-US Hospitals (1999–2008), cleaned version
# Target:  readmitted_binary  (1 = readmitted within 30 days, 0 = otherwise)
#
# Purpose
# -------
# Compare two feature sets across all three models:
#
#   FULL     (134 features): all raw + engineered features, identical to v3.
#            Includes both the engineered summaries AND their raw ingredients,
#            which creates multicollinearity — particularly harmful for LR.
#
#   REDUCED  (~50 features): engineered summaries only; raw ingredients that
#            were used to construct them are dropped to reduce redundancy.
#            Specifically:
#              - number_inpatient / number_outpatient / number_emergency
#                → replaced by total_prior_utilization + high_utilizer_flag
#              - num_procedures / num_medications / num_lab_procedures /
#                time_in_hospital
#                → replaced by care_intensity_score + long_stay_flag
#            age_mid and number_diagnoses are KEPT alongside their flag
#            counterparts because the flags only capture a coarse binary
#            threshold and the continuous variables carry additional signal.
#
# Primary metric: PR-AUC (most informative under class imbalance)
# Secondary:      ROC-AUC, F2-score, F1-score
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from scipy.stats import zscore

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, fbeta_score
)

import xgboost as xgb

# =============================================================================
# SECTION 0: CONFIGURATION
# =============================================================================

DATA_PATH      = "diabetic_data_cleaned.csv"
TARGET_COL     = "readmitted_binary"
PATIENT_ID_COL = "patient_nbr"
RANDOM_STATE   = 42

MED_CHANGE_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "glipizide", "glyburide", "tolbutamide",
    "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "insulin",
    "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

# =============================================================================
# SECTION 1: LOAD DATA
# =============================================================================

print("=" * 60)
print("SECTION 1: Loading data")
print("=" * 60)

df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

# =============================================================================
# SECTION 2: FEATURE ENGINEERING (identical to v3)
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 2: Feature engineering")
print("=" * 60)

def map_icd9_to_category(code_series):
    def classify(code):
        code = str(code).strip()
        if code in ("Unknown", "nan", ""):
            return "Unknown"
        if code.upper().startswith("V"):
            return "Supplementary"
        if code.upper().startswith("E"):
            return "External"
        try:
            num = float(code)
        except ValueError:
            return "Other"
        if 250 <= num < 251:  return "Diabetes"
        if 390 <= num < 460:  return "Circulatory"
        if 460 <= num < 520:  return "Respiratory"
        if 520 <= num < 580:  return "Digestive"
        if 800 <= num < 1000: return "Injury"
        if 140 <= num < 240:  return "Neoplasms"
        return "Other"
    return code_series.astype(str).apply(classify)

df["diag1_category"] = map_icd9_to_category(df["diag_1"])
df["diag2_category"] = map_icd9_to_category(df["diag_2"])
df["diag3_category"] = map_icd9_to_category(df["diag_3"])

df["total_prior_utilization"] = (
    df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
)
util_75 = df["total_prior_utilization"].quantile(0.75)
df["high_utilizer_flag"]    = (df["total_prior_utilization"] > util_75).astype(int)
df["inpatient_history_flag"] = (df["number_inpatient"] > 0).astype(int)
df["long_stay_flag"]         = (df["time_in_hospital"] >= 7).astype(int)

df["care_intensity_score"] = (
    zscore(df["num_procedures"])     +
    zscore(df["num_medications"])    +
    zscore(df["num_lab_procedures"]) +
    zscore(df["time_in_hospital"])
)

df["elderly_flag"]           = (df["age_mid"] >= 65).astype(int)
diag_75 = df["number_diagnoses"].quantile(0.75)
df["multiple_diagnoses_flag"] = (df["number_diagnoses"] > diag_75).astype(int)
df["any_med_change"]          = df[MED_CHANGE_COLS].isin(["Up", "Down"]).any(axis=1).astype(int)
df["n_meds_changed"]          = df[MED_CHANGE_COLS].isin(["Up", "Down"]).sum(axis=1)
df["insulin_use"]             = (df["insulin"] != "No").astype(int)

print("  Feature engineering complete.")

# =============================================================================
# SECTION 3: DEFINE FULL AND REDUCED FEATURE SETS
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 3: Defining feature sets")
print("=" * 60)

# Categorical features are the same for both versions —
# no derived relationships exist among them.
CATEGORICAL_FEATURES = [
    "diag1_category", "diag2_category", "diag3_category",
    "admission_type_desc", "discharge_disposition_desc", "admission_source_desc",
    "race", "gender", "change", "diabetesMed",
    "metformin", "insulin", "glipizide", "glyburide",
    "pioglitazone", "rosiglitazone",
]

# ---- FULL feature set (identical to v3) ----
# Includes both engineered summaries AND their raw ingredients.
FULL_NUMERIC = [
    "age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
    "total_prior_utilization", "care_intensity_score", "n_meds_changed",
]
FULL_FLAGS = [
    "high_utilizer_flag", "long_stay_flag", "elderly_flag",
    "inpatient_history_flag", "multiple_diagnoses_flag",
    "any_med_change", "insulin_use",
]

# ---- REDUCED feature set ----
# Raw ingredients used to build engineered features are dropped.
# Kept: engineered summaries, age_mid, number_diagnoses (continuous signal
# beyond what the binary flags capture).
REDUCED_NUMERIC = [
    "age_mid",                   # kept: continuous, not fully captured by elderly_flag
    "number_diagnoses",          # kept: continuous, not fully captured by multiple_diagnoses_flag
    "total_prior_utilization",   # replaces: number_inpatient/outpatient/emergency
    "care_intensity_score",      # replaces: num_procedures/medications/lab_procedures/time_in_hospital
    "n_meds_changed",
]
REDUCED_FLAGS = [
    "high_utilizer_flag",        # summary of total_prior_utilization
    "long_stay_flag",            # summary of time_in_hospital
    "elderly_flag",              # summary of age_mid
    "inpatient_history_flag",    # kept: number_inpatient is already removed
    "multiple_diagnoses_flag",   # summary of number_diagnoses
    "any_med_change",
    "insulin_use",
]

# ---- RAW-ONLY feature set ----
# No engineered features at all — only the original variables from the
# cleaned dataset, plus the ICD-9 category mapping (which is necessary
# to make diag_1/2/3 usable; without it they are free-text strings).
# This tests whether feature engineering adds value over raw inputs alone.
RAW_NUMERIC = [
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
RAW_FLAGS = []   # no engineered binary flags

feature_sets = {
    "Full"    : (FULL_NUMERIC,    FULL_FLAGS),
    "Reduced" : (REDUCED_NUMERIC, REDUCED_FLAGS),
    "Raw-only": (RAW_NUMERIC,     RAW_FLAGS),
}

for name, (num, flg) in feature_sets.items():
    print(f"  {name:8s}: {len(num)} numeric + {len(flg)} flags + "
          f"{len(CATEGORICAL_FEATURES)} categorical")

# =============================================================================
# SECTION 4: PATIENT-LEVEL SPLIT (identical to v3)
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 4: Patient-level split  (70 / 15 / 15)")
print("=" * 60)

unique_patients = df[PATIENT_ID_COL].unique()
train_patients, temp_patients = train_test_split(
    unique_patients, test_size=0.30, random_state=RANDOM_STATE
)
val_patients, test_patients = train_test_split(
    temp_patients, test_size=0.50, random_state=RANDOM_STATE
)

train_df = df[df[PATIENT_ID_COL].isin(train_patients)].copy()
val_df   = df[df[PATIENT_ID_COL].isin(val_patients)].copy()
test_df  = df[df[PATIENT_ID_COL].isin(test_patients)].copy()

y_train = train_df[TARGET_COL].values
y_val   = val_df[TARGET_COL].values
y_test  = test_df[TARGET_COL].values

n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos

print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")
print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

# =============================================================================
# SECTION 5: FEATURE MATRIX BUILDER
# =============================================================================

def build_matrix(df_split, num_feats, flag_feats, cat_feats,
                 train_medians=None, ohe_columns=None):
    """Build feature matrix; fit scaler/encoder on train, apply to val/test."""
    parts, names = [], []

    all_num   = num_feats + flag_feats
    num_block = df_split[all_num].copy()
    if train_medians is None:
        train_medians = num_block.median()
    num_block = num_block.fillna(train_medians)
    parts.append(num_block.values)
    names.extend(all_num)

    cat_block = df_split[cat_feats].copy().fillna("Unknown")
    dummies   = pd.get_dummies(cat_block, columns=cat_feats, drop_first=False)
    if ohe_columns is None:
        ohe_columns = dummies.columns.tolist()
    else:
        dummies = dummies.reindex(columns=ohe_columns, fill_value=0)
    parts.append(dummies.values.astype(float))
    names.extend(ohe_columns)

    return np.hstack(parts), names, train_medians, ohe_columns

# =============================================================================
# SECTION 6: EVALUATION HELPERS
# =============================================================================

def evaluate(model, X, y, threshold=0.5):
    """Return dict of metrics for one split."""
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y, y_prob),
        "pr_auc" : average_precision_score(y, y_prob),
        "f2"     : fbeta_score(y, y_pred, beta=2, zero_division=0),
        "f1"     : f1_score(y, y_pred, zero_division=0),
        "y_prob" : y_prob,
    }

def best_threshold(model, X_val, y_val, beta=2):
    """Sweep thresholds on val set, return the one maximising F-beta."""
    y_prob = model.predict_proba(X_val)[:, 1]
    best_t, best_s = 0.5, 0.0
    for t in np.arange(0.10, 0.91, 0.01):
        s = fbeta_score(y_val, (y_prob >= t).astype(int), beta=beta, zero_division=0)
        if s > best_s:
            best_s, best_t = s, t
    return best_t

# =============================================================================
# SECTION 7: RUN COMPARISON EXPERIMENT
# For each feature set (Full / Reduced), train all three models and evaluate.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 7: Running comparison experiment")
print("=" * 60)

# Store all results: results[feature_set][model_name] = metrics dict
results = {}

for fs_name, (num_feats, flag_feats) in feature_sets.items():

    print(f"\n{'='*20} Feature set: {fs_name} {'='*20}")

    # Build matrices for this feature set
    X_tr, feat_names, tr_med, ohe_cols = build_matrix(
        train_df, num_feats, flag_feats, CATEGORICAL_FEATURES
    )
    X_va, _, _, _ = build_matrix(
        val_df, num_feats, flag_feats, CATEGORICAL_FEATURES,
        train_medians=tr_med, ohe_columns=ohe_cols
    )
    X_te, _, _, _ = build_matrix(
        test_df, num_feats, flag_feats, CATEGORICAL_FEATURES,
        train_medians=tr_med, ohe_columns=ohe_cols
    )
    print(f"  Feature matrix shape: {X_tr.shape}")

    results[fs_name] = {}

    # ---- Logistic Regression ----
    print(f"\n  [LR] Training …")
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            class_weight="balanced", solver="lbfgs",
            max_iter=1000, random_state=RANDOM_STATE,
        )),
    ])
    lr_cv = GridSearchCV(
        lr_pipe, {"lr__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        scoring="roc_auc", cv=3, n_jobs=-1
    )
    lr_cv.fit(X_tr, y_train)
    lr_model = lr_cv.best_estimator_
    print(f"  [LR] Best C = {lr_cv.best_params_['lr__C']}")

    lr_thresh = best_threshold(lr_model, X_va, y_val)
    lr_metrics = evaluate(lr_model, X_te, y_test, threshold=lr_thresh)
    results[fs_name]["LR"] = lr_metrics
    print(f"  [LR] PR-AUC = {lr_metrics['pr_auc']:.4f}  |  "
          f"ROC-AUC = {lr_metrics['roc_auc']:.4f}  |  "
          f"F2 = {lr_metrics['f2']:.4f}  |  threshold = {lr_thresh:.2f}")

    # ---- Random Forest ----
    print(f"\n  [RF] Training …")
    rf_cv = RandomizedSearchCV(
        RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        param_distributions={
            "n_estimators"    : [200, 300, 500],
            "max_depth"       : [6, 8, 10, None],
            "min_samples_leaf": [10, 20, 50],
            "max_features"    : ["sqrt", "log2", 0.3],
        },
        n_iter=20, scoring="roc_auc", cv=3,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=0,
    )
    rf_cv.fit(X_tr, y_train)
    rf_model = rf_cv.best_estimator_
    print(f"  [RF] Best params = {rf_cv.best_params_}")

    rf_thresh  = best_threshold(rf_model, X_va, y_val)
    rf_metrics = evaluate(rf_model, X_te, y_test, threshold=rf_thresh)
    results[fs_name]["RF"] = rf_metrics
    print(f"  [RF] PR-AUC = {rf_metrics['pr_auc']:.4f}  |  "
          f"ROC-AUC = {rf_metrics['roc_auc']:.4f}  |  "
          f"F2 = {rf_metrics['f2']:.4f}  |  threshold = {rf_thresh:.2f}")

    # ---- XGBoost ----
    print(f"\n  [XGB] Training …")
    xgb_cv = RandomizedSearchCV(
        xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        param_distributions={
            "n_estimators"    : [200, 400, 600],
            "max_depth"       : [4, 5, 6],
            "learning_rate"   : [0.05, 0.1, 0.2],
            "subsample"       : [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
            "min_child_weight": [5, 10, 20],
        },
        n_iter=20, scoring="roc_auc", cv=3,
        random_state=RANDOM_STATE, n_jobs=-1, verbose=0,
    )
    xgb_cv.fit(X_tr, y_train)
    xgb_model = xgb_cv.best_estimator_
    print(f"  [XGB] Best params = {xgb_cv.best_params_}")

    xgb_thresh  = best_threshold(xgb_model, X_va, y_val)
    xgb_metrics = evaluate(xgb_model, X_te, y_test, threshold=xgb_thresh)
    results[fs_name]["XGB"] = xgb_metrics
    print(f"  [XGB] PR-AUC = {xgb_metrics['pr_auc']:.4f}  |  "
          f"ROC-AUC = {xgb_metrics['roc_auc']:.4f}  |  "
          f"F2 = {xgb_metrics['f2']:.4f}  |  threshold = {xgb_thresh:.2f}")

# =============================================================================
# SECTION 8: RESULTS TABLE AND VISUALISATION
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 8: Comparison Results (Test Set)")
print("=" * 60)

# ---- Summary table ----
rows = []
for fs_name in ["Full", "Reduced", "Raw-only"]:
    for model_name in ["LR", "RF", "XGB"]:
        m = results[fs_name][model_name]
        rows.append({
            "Feature Set": fs_name,
            "Model"      : model_name,
            "PR-AUC"     : round(m["pr_auc"],  4),
            "ROC-AUC"    : round(m["roc_auc"], 4),
            "F2-score"   : round(m["f2"],       4),
            "F1-score"   : round(m["f1"],       4),
        })

summary_df = pd.DataFrame(rows)
print("\n", summary_df.to_string(index=False))
summary_df.to_csv("feature_comparison_results.csv", index=False)
print("\nSaved: feature_comparison_results.csv")

# ---- PR-AUC and ROC-AUC bar chart — three feature sets side by side ----
models    = ["LR", "RF", "XGB"]
fs_labels = ["Full", "Reduced", "Raw-only"]
colors    = ["#4C72B0", "#DD8452", "#55A868"]
width     = 0.25
x         = np.arange(len(models))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, (fs_name, color) in enumerate(zip(fs_labels, colors)):
    pr_vals  = [results[fs_name][m]["pr_auc"]  for m in models]
    roc_vals = [results[fs_name][m]["roc_auc"] for m in models]
    offset   = (i - 1) * width   # -width, 0, +width centres the three bars

    axes[0].bar(x + offset, pr_vals,  width, label=fs_name, color=color)
    axes[1].bar(x + offset, roc_vals, width, label=fs_name, color=color)

    for j, (pv, rv) in enumerate(zip(pr_vals, roc_vals)):
        axes[0].text(x[j] + offset, pv  + 0.002, f"{pv:.4f}",  ha="center", fontsize=7)
        axes[1].text(x[j] + offset, rv  + 0.001, f"{rv:.4f}",  ha="center", fontsize=7)

for ax, ylabel, title, ylim_fn in [
    (axes[0], "PR-AUC",  "PR-AUC: Full vs Reduced vs Raw-only\n(primary metric)",
     lambda vals: (0, max(vals) * 1.18)),
    (axes[1], "ROC-AUC", "ROC-AUC: Full vs Reduced vs Raw-only\n(secondary metric)",
     lambda vals: (0.55, max(vals) * 1.04)),
]:
    all_vals = [results[fs][m][ylabel.lower().replace("-", "_")]
                for fs in fs_labels for m in models]
    ax.set_xticks(x)
    ax.set_xticklabels(["Logistic\nRegression", "Random\nForest", "XGBoost"])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(*ylim_fn(all_vals))

plt.suptitle("Feature Set Comparison: Full vs Reduced vs Raw-only", fontsize=13)
plt.tight_layout()
plt.savefig("feature_comparison_chart.png", dpi=150)
plt.show()
print("Saved: feature_comparison_chart.png")

# ---- Delta table: Reduced vs Full, and Raw-only vs Full ----
print("\nDelta vs Full — positive means that version is better than Full:")
delta_rows = []
for model_name in ["LR", "RF", "XGB"]:
    f = results["Full"][model_name]
    r = results["Reduced"][model_name]
    w = results["Raw-only"][model_name]
    delta_rows.append({
        "Model"              : model_name,
        "Reduced ΔPR-AUC"   : round(r["pr_auc"] - f["pr_auc"], 4),
        "Raw-only ΔPR-AUC"  : round(w["pr_auc"] - f["pr_auc"], 4),
        "Reduced ΔROC-AUC"  : round(r["roc_auc"] - f["roc_auc"], 4),
        "Raw-only ΔROC-AUC" : round(w["roc_auc"] - f["roc_auc"], 4),
    })
delta_df = pd.DataFrame(delta_rows)
print(delta_df.to_string(index=False))

print("\nAll done. Key files:")
print("  feature_comparison_results.csv  — full numeric results")
print("  feature_comparison_chart.png    — PR-AUC and ROC-AUC bar charts")
