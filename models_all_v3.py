# =============================================================================
# Supervised Learning: Logistic Regression + Random Forest + XGBoost
# Dataset: Diabetes 130-US Hospitals (1999–2008), cleaned version
# Target:  readmitted_binary  (1 = readmitted within 30 days, 0 = otherwise)
#
# v3 additions over v2
# --------------------
# NEW    Section 6: Logistic Regression baseline with StandardScaler inside a
#        Pipeline, GridSearchCV over regularisation strength C, coefficient
#        interpretation table, and threshold tuning on the val set.
# UPD    Section 9: final test evaluation now covers all three models.
# UPD    Section 11: summary table and ROC/PR curves include all three models.
#
# Changes from v1 (carried over from v2)
# ---------------
# FIX 1  All engineered features (flags, totals, diag categories) were listed
#        in NUMERIC/FLAG/CATEGORICAL_FEATURES but do NOT exist in the cleaned
#        CSV yet. They are now built inside this script from raw columns so
#        the code runs end-to-end without a teammate's file.
#
# FIX 2  diag_1/2/3 are mixed-type: mostly numeric ICD-9 codes (e.g. "250.83")
#        but also V-codes ("V57"), E-codes ("E909"), and "Unknown".  The old
#        code assumed pre-mapped category columns that don't exist. A proper
#        ICD-9 → broad-category mapping is now applied directly to these cols.
#
# FIX 3  Medication columns 'examide' and 'citoglipton' are zero-variance
#        (only one unique value across all rows) — added to a DROP list so
#        they don't silently inflate the feature matrix.
#
# FIX 4  SHAP 3-D slice logic was fragile: XGBoost's TreeExplainer returns
#        2-D for binary classification; only multi-class returns 3-D.
#        The guard is now correct and won't crash on either version of shap.
#
# FIX 5  RandomizedSearchCV was run on X_train only (correct) but the val
#        set was never passed to early-stopping. Threshold tuning on val is
#        now clearly separated from CV tuning to avoid any data leakage.
#
# FIX 6  prepare_features() previously called df.median() inside the function
#        on whatever df was passed in, meaning val/test medians were used for
#        val/test imputation instead of train medians. Median is now computed
#        once on train and reused.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    f1_score, fbeta_score, RocCurveDisplay, PrecisionRecallDisplay
)

import xgboost as xgb
import shap

# =============================================================================
# SECTION 0: CONFIGURATION
# =============================================================================

DATA_PATH      = "diabetic_data_cleaned.csv"
TARGET_COL     = "readmitted_binary"
PATIENT_ID_COL = "patient_nbr"
RANDOM_STATE   = 42

# Columns that are identifiers or post-hoc labels — never used as features
DROP_COLS = [
    "encounter_id", "patient_nbr",
    "readmitted",           # original multi-class label; target is readmitted_binary
    "readmitted_binary",    # target, handled separately
    "age",                  # replaced by age_mid
    "examide", "citoglipton",   # FIX 3: zero-variance — all rows = "No"
]

# Medication columns whose values encode dosage change direction
# (No / Steady / Up / Down)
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
print(f"Unique patients : {df[PATIENT_ID_COL].nunique():,}")
print(f"Positive class  : {df[TARGET_COL].mean():.4f}  ({df[TARGET_COL].sum():,} readmissions)")

# =============================================================================
# SECTION 2: FEATURE ENGINEERING
# Build all engineered features directly from the raw cleaned columns.
# FIX 1: these were assumed to exist in v1 but are absent from the CSV.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 2: Feature engineering")
print("=" * 60)

# --- 2a. ICD-9 broad-category mapping (FIX 2) ---
# diag_1/2/3 contain ICD-9 codes as strings: numeric ("250.83"),
# V-codes ("V57"), E-codes ("E909"), or "Unknown".
# We map each to one of 8 clinically meaningful categories.

def map_icd9_to_category(code_series):
    """
    Map a Series of ICD-9 code strings to broad clinical categories.
    Rules follow the standard ICD-9 chapter boundaries.
    """
    def classify(code):
        code = str(code).strip()
        if code in ("Unknown", "nan", ""):
            return "Unknown"
        if code.upper().startswith("V"):
            return "Supplementary"       # V-codes: supplementary factors
        if code.upper().startswith("E"):
            return "External"            # E-codes: external causes of injury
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

df["diag1_category"] = map_icd9_to_category(df["diag_1"])
df["diag2_category"] = map_icd9_to_category(df["diag_2"])
df["diag3_category"] = map_icd9_to_category(df["diag_3"])
print("  Mapped diag_1/2/3 → diag1/2/3_category")
print("  diag1_category distribution:\n", df["diag1_category"].value_counts().to_string())

# --- 2b. Prior utilisation features ---
df["total_prior_utilization"] = (
    df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
)
# High-utilizer: total prior visits above the 75th percentile
util_75 = df["total_prior_utilization"].quantile(0.75)
df["high_utilizer_flag"] = (df["total_prior_utilization"] > util_75).astype(int)
df["inpatient_history_flag"] = (df["number_inpatient"] > 0).astype(int)

# --- 2c. Hospitalisation intensity features ---
df["long_stay_flag"] = (df["time_in_hospital"] >= 7).astype(int)

# care_intensity_score: z-score each component then sum, so all four
# contribute equally regardless of original scale
from scipy.stats import zscore
df["care_intensity_score"] = (
    zscore(df["num_procedures"])      +
    zscore(df["num_medications"])     +
    zscore(df["num_lab_procedures"])  +
    zscore(df["time_in_hospital"])
)

# --- 2d. Patient characteristic features ---
df["elderly_flag"] = (df["age_mid"] >= 65).astype(int)
diag_75 = df["number_diagnoses"].quantile(0.75)
df["multiple_diagnoses_flag"] = (df["number_diagnoses"] > diag_75).astype(int)

# --- 2e. Medication summary features ---
# any_med_change: 1 if any medication was adjusted (Up or Down) during this encounter
df["any_med_change"] = df[MED_CHANGE_COLS].isin(["Up", "Down"]).any(axis=1).astype(int)

# n_meds_changed: count of medications that were adjusted
df["n_meds_changed"] = df[MED_CHANGE_COLS].isin(["Up", "Down"]).sum(axis=1)

# insulin_use: 1 if insulin was prescribed at any dose level other than "No"
df["insulin_use"] = (df["insulin"] != "No").astype(int)

print("\n  Engineered features created:")
eng_cols = [
    "total_prior_utilization", "high_utilizer_flag", "inpatient_history_flag",
    "long_stay_flag", "care_intensity_score", "elderly_flag",
    "multiple_diagnoses_flag", "any_med_change", "n_meds_changed", "insulin_use",
    "diag1_category", "diag2_category", "diag3_category",
]
for c in eng_cols:
    print(f"    {c}")

# =============================================================================
# SECTION 3: DEFINE FEATURE SETS
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 3: Defining feature sets")
print("=" * 60)

NUMERIC_FEATURES = [
    # Raw utilisation / stay
    "age_mid",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
    # Engineered
    "total_prior_utilization",
    "care_intensity_score",
    "n_meds_changed",
]

FLAG_FEATURES = [
    "high_utilizer_flag",
    "long_stay_flag",
    "elderly_flag",
    "inpatient_history_flag",
    "multiple_diagnoses_flag",
    "any_med_change",
    "insulin_use",
]

# Categorical features to one-hot encode.
# Note: raw medication columns (No/Steady/Up/Down) are kept for richer signal;
# the engineered summaries above are included as well.
CATEGORICAL_FEATURES = [
    # Mapped diagnosis categories
    "diag1_category",
    "diag2_category",
    "diag3_category",
    # Admission/discharge context (already mapped to text in cleaning step)
    "admission_type_desc",
    "discharge_disposition_desc",
    "admission_source_desc",
    # Demographics
    "race",
    "gender",
    # Diabetes management
    "change",
    "diabetesMed",
    # Individual medication columns (No / Steady / Up / Down)
    "metformin", "insulin", "glipizide", "glyburide",
    "pioglitazone", "rosiglitazone",
]

print(f"  Numeric  : {len(NUMERIC_FEATURES)} features")
print(f"  Flag     : {len(FLAG_FEATURES)} features")
print(f"  Categoric: {len(CATEGORICAL_FEATURES)} features")

# =============================================================================
# SECTION 4: PATIENT-LEVEL TRAIN / VAL / TEST SPLIT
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

for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    print(f"  {name:5s}: {len(split):>7,} encounters  |  "
          f"positive rate = {split[TARGET_COL].mean():.4f}")

# Verify zero patient overlap between splits
assert len(set(train_patients) & set(val_patients))  == 0, "Train/Val patient overlap!"
assert len(set(train_patients) & set(test_patients)) == 0, "Train/Test patient overlap!"
assert len(set(val_patients)   & set(test_patients)) == 0, "Val/Test patient overlap!"
print("  Patient-level isolation verified — no overlap across splits.")

# =============================================================================
# SECTION 5: FEATURE MATRIX CONSTRUCTION
# FIX 6: train medians are computed once and reused for val/test imputation.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 5: Building feature matrices")
print("=" * 60)

def build_feature_matrix(df_split, num_feats, flag_feats, cat_feats,
                          train_medians=None, ohe_columns=None):
    """
    Assemble the final feature matrix for one data split.

    Parameters
    ----------
    df_split      : the DataFrame for this split (train / val / test)
    num_feats     : numeric column names
    flag_feats    : binary 0/1 column names
    cat_feats     : categorical column names for one-hot encoding
    train_medians : pd.Series of medians computed on the training set.
                    Pass None when processing the training split (will compute
                    and return them). Pass the returned Series for val/test.
                    (FIX 6: avoids using val/test statistics for imputation)
    ohe_columns   : column names produced by OHE on the training set.
                    Pass None for training; pass the list for val/test so
                    that the column layout is guaranteed to match.

    Returns
    -------
    X             : np.ndarray, shape (n_samples, n_features)
    feature_names : list[str]
    train_medians : pd.Series  (same object if provided, newly computed if not)
    ohe_columns   : list[str]  (same object if provided, newly computed if not)
    """
    parts, feat_names = [], []

    # ---- Numeric + flag block ----
    all_num = num_feats + flag_feats
    num_block = df_split[all_num].copy()

    if train_medians is None:
        train_medians = num_block.median()   # computed on train only

    num_block = num_block.fillna(train_medians)
    parts.append(num_block.values)
    feat_names.extend(all_num)

    # ---- Categorical block (one-hot encoding) ----
    if cat_feats:
        cat_block = df_split[cat_feats].copy().fillna("Unknown")
        dummies   = pd.get_dummies(cat_block, columns=cat_feats, drop_first=False)

        if ohe_columns is None:
            ohe_columns = dummies.columns.tolist()   # recorded from train
        else:
            # Align to training columns: add missing cols as 0, drop extras
            dummies = dummies.reindex(columns=ohe_columns, fill_value=0)

        parts.append(dummies.values.astype(float))
        feat_names.extend(ohe_columns)

    X = np.hstack(parts)
    return X, feat_names, train_medians, ohe_columns


y_train = train_df[TARGET_COL].values
y_val   = val_df[TARGET_COL].values
y_test  = test_df[TARGET_COL].values

X_train, feature_names, train_medians, ohe_columns = build_feature_matrix(
    train_df, NUMERIC_FEATURES, FLAG_FEATURES, CATEGORICAL_FEATURES
)
X_val, _, _, _ = build_feature_matrix(
    val_df, NUMERIC_FEATURES, FLAG_FEATURES, CATEGORICAL_FEATURES,
    train_medians=train_medians, ohe_columns=ohe_columns
)
X_test, _, _, _ = build_feature_matrix(
    test_df, NUMERIC_FEATURES, FLAG_FEATURES, CATEGORICAL_FEATURES,
    train_medians=train_medians, ohe_columns=ohe_columns
)

print(f"  Train : {X_train.shape}   Val : {X_val.shape}   Test : {X_test.shape}")
print(f"  Total features: {len(feature_names)}")

# Class imbalance ratio for XGBoost
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale_pos_weight = n_neg / n_pos
print(f"\n  Positive rate in train: {n_pos/(n_neg+n_pos):.4f}")
print(f"  scale_pos_weight for XGBoost: {scale_pos_weight:.2f}")

# =============================================================================
# SECTION 6: EVALUATION HELPERS
# =============================================================================

def evaluate_model(model, X, y, model_name="Model", threshold=0.5):
    """
    Print full evaluation for one split.
    Primary metric: F2-score (beta=2) — recall weighted 2x over precision.
    This is appropriate for readmission prediction where missing a high-risk
    patient (false negative) is more costly than a false alarm (false positive).
    """
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    roc_auc = roc_auc_score(y, y_prob)
    pr_auc  = average_precision_score(y, y_prob)
    f2      = fbeta_score(y, y_pred, beta=2, zero_division=0)
    f1      = f1_score(y, y_pred, zero_division=0)

    print(f"\n--- {model_name}  (threshold = {threshold:.2f}) ---")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print(f"  PR-AUC   : {pr_auc:.4f}")
    print(f"  F2-score : {f2:.4f}   ← primary metric")
    print(f"  F1-score : {f1:.4f}")
    print(classification_report(y, y_pred, digits=4, zero_division=0))

    return {"roc_auc": roc_auc, "pr_auc": pr_auc, "f2": f2, "f1": f1,
            "y_prob": y_prob}


def find_best_threshold(model, X_val, y_val, beta=2):
    """
    Sweep thresholds on the validation set and return the one that
    maximises F-beta.  Never touches the test set.
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    best_t, best_score = 0.5, 0.0
    for t in np.arange(0.10, 0.91, 0.01):
        score = fbeta_score(y_val, (y_prob >= t).astype(int),
                            beta=beta, zero_division=0)
        if score > best_score:
            best_score, best_t = score, t
    print(f"  Best threshold on val : {best_t:.2f}  (F{beta} = {best_score:.4f})")
    return best_t

# =============================================================================
# SECTION 6: LOGISTIC REGRESSION (interpretable baseline)
#
# LR requires feature scaling because gradient-based solvers and the L2
# penalty treat all features on an equal footing. We wrap StandardScaler
# and LogisticRegression in a Pipeline so that:
#   (a) the scaler is fitted only on X_train and applied to val/test,
#   (b) GridSearchCV cross-validates the full pipeline without leakage.
#
# class_weight='balanced' applies the same minority-class up-weighting as RF.
# We tune the regularisation strength C (inverse of lambda):
#   small C  = strong regularisation (simpler model, higher bias)
#   large C  = weak regularisation  (more complex, can overfit)
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 6: Logistic Regression (baseline)")
print("=" * 60)

lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(
        class_weight="balanced",
        solver="lbfgs",          # efficient for medium-sized dense data
        max_iter=1000,           # increase from default 100 to ensure convergence
        random_state=RANDOM_STATE,
    )),
])

# GridSearchCV over C — small grid is sufficient for LR
lr_param_grid = {
    "lr__C": [0.001, 0.01, 0.1, 1.0, 10.0],
}

lr_search = GridSearchCV(
    lr_pipeline,
    param_grid=lr_param_grid,
    scoring="roc_auc",
    cv=3,
    n_jobs=-1,
    verbose=1,
)

print("Running GridSearchCV for Logistic Regression …")
lr_search.fit(X_train, y_train)
print(f"Best C : {lr_search.best_params_['lr__C']}")
print(f"Best CV ROC-AUC : {lr_search.best_score_:.4f}")

lr_model = lr_search.best_estimator_

# ---- Coefficient interpretation ----
# Extract the fitted LR coefficients and pair them with feature names.
# A positive coefficient means higher feature value → higher log-odds of
# readmission; negative means protective. We show the top 15 by magnitude.
lr_coefs = lr_model.named_steps["lr"].coef_[0]   # shape: (n_features,)
coef_df = (
    pd.DataFrame({"feature": feature_names, "coefficient": lr_coefs})
    .assign(abs_coef=lambda d: d["coefficient"].abs())
    .sort_values("abs_coef", ascending=False)
    .head(15)
    .reset_index(drop=True)
)

print("\nTop 15 features by absolute LR coefficient:")
print(coef_df[["feature", "coefficient"]].to_string(index=False))

# Bar chart of top-15 coefficients (positive = increases risk, negative = reduces risk)
colors = ["#d62728" if c > 0 else "#1f77b4" for c in coef_df["coefficient"]]
plt.figure(figsize=(20, 6))
plt.subplots_adjust(left=0.55)
plt.barh(coef_df["feature"][::-1], coef_df["coefficient"][::-1], color=colors[::-1])
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Logistic Regression Coefficient")
plt.title("Top 15 Features by Absolute Coefficient\n"
          "(red = increases readmission risk, blue = reduces risk)")
plt.tight_layout()
plt.subplots_adjust(left=0.55)
plt.savefig("lr_coefficients.png", dpi=150)
plt.show()
print("Saved: lr_coefficients.png")

# ---- Threshold tuning on val set ----
print("\nTuning decision threshold on val set:")
lr_threshold = find_best_threshold(lr_model, X_val, y_val, beta=2)
lr_val_metrics = evaluate_model(lr_model, X_val, y_val,
                                "Logistic Regression — Val", threshold=lr_threshold)



print("\n" + "=" * 60)
print("SECTION 7: Random Forest")
print("=" * 60)

rf_param_dist = {
    "n_estimators"     : [200, 300, 500],
    "max_depth"        : [6, 8, 10, None],
    "min_samples_leaf" : [10, 20, 50],
    "max_features"     : ["sqrt", "log2", 0.3],
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced",
                           random_state=RANDOM_STATE, n_jobs=-1),
    param_distributions=rf_param_dist,
    n_iter=20,
    scoring="roc_auc",
    cv=3,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)

print("Running RandomizedSearchCV for Random Forest …")
rf_search.fit(X_train, y_train)
print(f"Best params : {rf_search.best_params_}")

rf_model = rf_search.best_estimator_

print("\nTuning decision threshold on val set:")
rf_threshold = find_best_threshold(rf_model, X_val, y_val, beta=2)
rf_val_metrics = evaluate_model(rf_model, X_val, y_val,
                                "Random Forest — Val", threshold=rf_threshold)

# =============================================================================
# SECTION 8: XGBOOST
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 8: XGBoost")
print("=" * 60)

# scale_pos_weight re-weights the positive class in the cross-entropy loss,
# making false negatives ~8-9x more costly than false positives.
# This is the XGBoost equivalent of class_weight='balanced' in sklearn.

xgb_param_dist = {
    "n_estimators"     : [200, 400, 600],
    "max_depth"        : [4, 5, 6],
    "learning_rate"    : [0.05, 0.1, 0.2],
    "subsample"        : [0.7, 0.8, 1.0],
    "colsample_bytree" : [0.7, 0.8, 1.0],
    "min_child_weight" : [5, 10, 20],
}

xgb_search = RandomizedSearchCV(
    xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    param_distributions=xgb_param_dist,
    n_iter=20,
    scoring="roc_auc",
    cv=3,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)

print("Running RandomizedSearchCV for XGBoost …")
xgb_search.fit(X_train, y_train)
print(f"Best params : {xgb_search.best_params_}")

xgb_model = xgb_search.best_estimator_

print("\nTuning decision threshold on val set:")
xgb_threshold = find_best_threshold(xgb_model, X_val, y_val, beta=2)
xgb_val_metrics = evaluate_model(xgb_model, X_val, y_val,
                                 "XGBoost — Val", threshold=xgb_threshold)

# =============================================================================
# SECTION 9: FINAL TEST SET EVALUATION
# Run only once — after all tuning is locked in from the val set.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 9: Final Test Set Evaluation")
print("=" * 60)

lr_test_metrics  = evaluate_model(lr_model,  X_test, y_test,
                                  "Logistic Regression — Test", threshold=lr_threshold)
rf_test_metrics  = evaluate_model(rf_model,  X_test, y_test,
                                  "Random Forest — Test", threshold=rf_threshold)
xgb_test_metrics = evaluate_model(xgb_model, X_test, y_test,
                                  "XGBoost — Test",       threshold=xgb_threshold)

# ROC + PR curves — all three models on the same axes
fig, axes = plt.subplots(1, 2, figsize=(18, 5))

for metrics, name in [
    (lr_test_metrics,  "Logistic Regression"),
    (rf_test_metrics,  "Random Forest"),
    (xgb_test_metrics, "XGBoost"),
]:
    RocCurveDisplay.from_predictions(
        y_test, metrics["y_prob"], name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(
        y_test, metrics["y_prob"], name=name, ax=axes[1])

axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
axes[0].set_title("ROC Curve — Test Set")
axes[1].set_title("Precision-Recall Curve — Test Set")

plt.tight_layout()
plt.savefig("roc_pr_curves.png", dpi=150)
plt.show()
print("Saved: roc_pr_curves.png")

# =============================================================================
# SECTION 10: SHAP INTERPRETATION
# FIX 4: XGBoost TreeExplainer returns 2-D SHAP values for binary
#         classification; only multi-class returns 3-D. The slice guard now
#         correctly handles both cases without crashing.
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 10: SHAP Interpretation")
print("=" * 60)

N_BG      = 500   # background sample size for TreeExplainer
N_EXPLAIN = 1000  # test instances to explain

np.random.seed(RANDOM_STATE)
bg_idx  = np.random.choice(len(X_train), size=N_BG,      replace=False)
exp_idx = np.random.choice(len(X_test),  size=N_EXPLAIN,  replace=False)

X_bg  = X_train[bg_idx]
X_exp = X_test[exp_idx]
y_exp = y_test[exp_idx]


def extract_positive_class_shap(shap_explanation):
    """
    Return a 2-D SHAP value array (n_samples x n_features) for the
    positive class (readmitted = 1).

    TreeExplainer output shape depends on shap version and model type:
      - Binary XGBoost / RF: may be 2-D already, OR 3-D (n, f, 2).
    FIX 4: handle both without assuming a fixed number of dimensions.
    """
    vals = shap_explanation.values
    if vals.ndim == 3:
        # Shape (n_samples, n_features, n_classes) — take class index 1
        return shap_explanation[:, :, 1]
    else:
        # Shape (n_samples, n_features) — already the positive class
        return shap_explanation


def plot_shap_summary(shap_obj, X, feature_names, title, filename, plot_type="dot"):
    plt.figure(figsize=(16, 7))
    shap.summary_plot(shap_obj, X, feature_names=feature_names,
                      show=False, max_display=15, plot_type=plot_type)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"Saved: {filename}")


# ---- 10a. Random Forest SHAP ----
print("\nComputing SHAP values for Random Forest …")
rf_explainer = shap.TreeExplainer(rf_model, data=X_bg,
                                  feature_names=feature_names)
rf_shap_raw  = rf_explainer(X_exp)
rf_shap      = extract_positive_class_shap(rf_shap_raw)   # FIX 4

plot_shap_summary(rf_shap, X_exp, feature_names,
                  "SHAP Beeswarm — Random Forest (Positive Class)",
                  "shap_rf_summary.png", plot_type="dot")
plot_shap_summary(rf_shap, X_exp, feature_names,
                  "SHAP Feature Importance (mean |SHAP|) — Random Forest",
                  "shap_rf_bar.png", plot_type="bar")

# ---- 10b. XGBoost SHAP ----
print("\nComputing SHAP values for XGBoost …")
xgb_explainer = shap.TreeExplainer(xgb_model, data=X_bg,
                                   feature_names=feature_names)
xgb_shap_raw  = xgb_explainer(X_exp)
xgb_shap      = extract_positive_class_shap(xgb_shap_raw)   # FIX 4

plot_shap_summary(xgb_shap, X_exp, feature_names,
                  "SHAP Beeswarm — XGBoost (Positive Class)",
                  "shap_xgb_summary.png", plot_type="dot")
plot_shap_summary(xgb_shap, X_exp, feature_names,
                  "SHAP Feature Importance (mean |SHAP|) — XGBoost",
                  "shap_xgb_bar.png", plot_type="bar")

# ---- 10c. Cross-model top-feature comparison ----
def top_features(shap_obj, feature_names, top_n=15):
    vals = shap_obj.values if hasattr(shap_obj, "values") else shap_obj
    mean_abs = np.abs(vals).mean(axis=0)
    return (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
        .assign(rank=lambda d: d.index + 1)
    )

rf_top  = top_features(rf_shap,  feature_names)
xgb_top = top_features(xgb_shap, feature_names)

comparison = (
    rf_top[["rank", "feature"]].rename(columns={"feature": "RF_feature"})
    .merge(xgb_top[["rank", "feature"]].rename(columns={"feature": "XGB_feature"}),
           on="rank")
)
print("\nTop-15 SHAP feature ranking — RF vs XGBoost:")
print(comparison.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
axes[0].barh(rf_top["feature"][::-1],  rf_top["mean_abs_shap"][::-1],  color="#4C72B0")
axes[0].set_title("Random Forest — Top 15 Features\n(mean |SHAP|)")
axes[0].set_xlabel("Mean |SHAP value|")

axes[1].barh(xgb_top["feature"][::-1], xgb_top["mean_abs_shap"][::-1], color="#DD8452")
axes[1].set_title("XGBoost — Top 15 Features\n(mean |SHAP|)")
axes[1].set_xlabel("Mean |SHAP value|")

plt.suptitle("SHAP Comparison: Random Forest vs XGBoost", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("shap_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: shap_comparison.png")

# ---- 10d. Waterfall plot for one high-confidence true positive ----
xgb_probs_exp = xgb_model.predict_proba(X_exp)[:, 1]
tp_mask = (y_exp == 1) & (xgb_probs_exp >= xgb_threshold)

if tp_mask.sum() > 0:
    tp_idx = np.where(tp_mask)[0][np.argmax(xgb_probs_exp[tp_mask])]
    prob   = xgb_probs_exp[tp_idx]
    print(f"\nWaterfall plot — XGBoost: instance {tp_idx}  "
          f"(true positive, predicted prob = {prob:.3f})")
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(xgb_shap_raw[tp_idx], max_display=12, show=False)
    plt.title(f"XGBoost SHAP Waterfall — High-Risk Patient Example  "
              f"(predicted prob = {prob:.3f})")
    plt.tight_layout()
    plt.savefig("shap_xgb_waterfall.png", dpi=150)
    plt.show()
    print("Saved: shap_xgb_waterfall.png")
else:
    print("No true positives in the explanation sample — waterfall skipped.")

# =============================================================================
# SECTION 11: SUMMARY TABLE
# =============================================================================

print("\n" + "=" * 60)
print("SECTION 11: Model Comparison Summary (Test Set)")
print("=" * 60)

summary = pd.DataFrame({
    "Model"     : ["Logistic Regression", "Random Forest", "XGBoost"],
    "ROC-AUC"   : [lr_test_metrics["roc_auc"],  rf_test_metrics["roc_auc"],  xgb_test_metrics["roc_auc"]],
    "PR-AUC"    : [lr_test_metrics["pr_auc"],   rf_test_metrics["pr_auc"],   xgb_test_metrics["pr_auc"]],
    "F2-score"  : [lr_test_metrics["f2"],        rf_test_metrics["f2"],        xgb_test_metrics["f2"]],
    "F1-score"  : [lr_test_metrics["f1"],        rf_test_metrics["f1"],        xgb_test_metrics["f1"]],
    "Threshold" : [lr_threshold,                 rf_threshold,                 xgb_threshold],
})
print(summary.to_string(index=False))

print("\nAll done. Output files saved to the working directory.")

