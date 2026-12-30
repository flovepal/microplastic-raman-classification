# ================================================================
# SLoPP / SLoPP-E RAMAN ML BENCHMARK
# ================================================================
#
# Purpose:
#   Train and compare multiple ML models on Raman spectra.
#
# Dataset:
#   processed/SLoPP_SLoPP-E_ML_ready.csv
#
# Current experiment:
#   Only polymer classes with >= MIN_SAMPLES samples are used.
#
# Models:
#   1. Logistic Regression
#   2. Linear SVM
#   3. RBF SVM
#   4. Random Forest
#   5. Extra Trees
#   6. k-Nearest Neighbours
#   7. Gradient Boosting
#
# Outputs:
#   results/model_comparison.csv
#   results/model_predictions.csv
#   results/confusion_matrix_<model>.png
#   results/<model>_classification_report.csv
#   results/best_model.joblib
#
# ================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

import joblib

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_DIR
    / "processed"
    / "SLoPP_SLoPP-E_ML_ready.csv"
)

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Minimum number of spectra required for a class
MIN_SAMPLES = 5

# Test-set fraction
TEST_SIZE = 0.20


# ================================================================
# HELPER FUNCTIONS
# ================================================================

def print_header(title):
    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


def clean_filename(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )


# ================================================================
# LOAD DATA
# ================================================================

print_header("LOADING RAMAN DATASET")

print(f"Project directory:\n{PROJECT_DIR}")
print(f"\nDataset:\n{DATA_FILE}")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_FILE}"
    )

df = pd.read_csv(DATA_FILE)

print(f"\nOriginal dataset shape: {df.shape}")


# ================================================================
# IDENTIFY FEATURES AND LABEL
# ================================================================

# Raman columns created by prepare_slopp.py
raman_columns = [
    col for col in df.columns
    if str(col).startswith("Raman_")
]

if not raman_columns:
    raise ValueError(
        "No Raman feature columns were found."
    )

# We verified earlier that Polymer is the useful target label.
if "Polymer" not in df.columns:
    raise ValueError(
        "Column 'Polymer' was not found in the dataset."
    )

X_all = df[raman_columns].copy()
y_all = df["Polymer"].copy()

print(f"\nTotal spectra: {len(df)}")
print(f"Raman features: {len(raman_columns)}")
print(f"Total polymer classes: {y_all.nunique()}")


# ================================================================
# CHECK DATA QUALITY
# ================================================================

print_header("DATA QUALITY CHECK")

print(
    "Missing Raman values:",
    X_all.isna().sum().sum()
)

print(
    "Infinite Raman values:",
    np.isinf(X_all.to_numpy()).sum()
)

print(
    "Duplicate spectra:",
    X_all.duplicated().sum()
)

print("\nOriginal class distribution:")
print(y_all.value_counts())


# ================================================================
# REMOVE VERY SMALL CLASSES
# ================================================================

print_header(
    f"SELECTING CLASSES WITH AT LEAST {MIN_SAMPLES} SAMPLES"
)

class_counts = y_all.value_counts()

valid_classes = class_counts[
    class_counts >= MIN_SAMPLES
].index

excluded_classes = class_counts[
    class_counts < MIN_SAMPLES
]

print("\nClasses retained:")
print(class_counts.loc[valid_classes])

print("\nClasses excluded:")
print(excluded_classes)


mask = y_all.isin(valid_classes)

X = X_all.loc[mask].copy()
y = y_all.loc[mask].copy()

print("\nFinal dataset:")
print("Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", y.nunique())


# ================================================================
# SAVE DATASET USED FOR THIS EXPERIMENT
# ================================================================

benchmark_df = df.loc[mask].copy()

benchmark_df.to_csv(
    RESULTS_DIR / "benchmark_dataset.csv",
    index=False
)

print(
    "\nBenchmark dataset saved to:",
    RESULTS_DIR / "benchmark_dataset.csv"
)


# ================================================================
# TRAIN / TEST SPLIT
# ================================================================

print_header("TRAIN / TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())


# ================================================================
# DEFINE MODELS
# ================================================================

print_header("CREATING MODELS")

models = {

    # ------------------------------------------------------------
    # 1. Logistic Regression
    # ------------------------------------------------------------
    "Logistic Regression": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=5000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ]),

    # ------------------------------------------------------------
    # 2. Linear SVM
    # ------------------------------------------------------------
    "Linear SVM": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            SVC(
                kernel="linear",
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ]),

    # ------------------------------------------------------------
    # 3. RBF SVM
    # ------------------------------------------------------------
    "RBF SVM": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_STATE
            )
        )
    ]),

    # ------------------------------------------------------------
    # 4. Random Forest
    # ------------------------------------------------------------
    "Random Forest": RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    # ------------------------------------------------------------
    # 5. Extra Trees
    # ------------------------------------------------------------
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    # ------------------------------------------------------------
    # 6. k-Nearest Neighbours
    # ------------------------------------------------------------
    "KNN": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                n_jobs=-1
            )
        )
    ]),

    # ------------------------------------------------------------
    # 7. HistGradientBoosting
    # ------------------------------------------------------------
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        random_state=RANDOM_STATE
    ),
}


print("\nModels to evaluate:")

for name in models:
    print("  -", name)


# ================================================================
# CROSS VALIDATION
# ================================================================

print_header("CROSS-VALIDATION")

# We use 5-fold CV because all retained classes have >=5 samples.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_results = []

for name, model in models.items():

    print(f"\nRunning CV: {name}")

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="balanced_accuracy",
        n_jobs=-1
    )

    print(
        f"Balanced accuracy: "
        f"{scores.mean():.4f} ± {scores.std():.4f}"
    )

    cv_results.append({
        "Model": name,
        "CV_Balanced_Accuracy_Mean": scores.mean(),
        "CV_Balanced_Accuracy_STD": scores.std(),
    })


cv_df = pd.DataFrame(cv_results)


# ================================================================
# TRAIN AND TEST MODELS
# ================================================================

print_header("TRAINING AND TESTING MODELS")

results = []

prediction_records = []

trained_models = {}

for name, model in models.items():

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    trained_models[name] = model

    # ------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------

    y_pred = model.predict(X_test)

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )

    print(
        f"Accuracy:           {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy:  {balanced_accuracy:.4f}"
    )

    print(
        f"Macro F1:            {macro_f1:.4f}"
    )

    print(
        f"Weighted F1:        {weighted_f1:.4f}"
    )

    # ------------------------------------------------------------
    # Classification report
    # ------------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_filename = (
        clean_filename(name)
        + "_classification_report.csv"
    )

    report_df.to_csv(
        RESULTS_DIR / report_filename
    )

    # ------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------

    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    plt.figure(
        figsize=(12, 10)
    )

    plt.imshow(cm)

    plt.title(
        f"Confusion Matrix - {name}"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "True Label"
    )

    plt.xticks(
        range(len(labels)),
        labels,
        rotation=90
    )

    plt.yticks(
        range(len(labels)),
        labels
    )

    plt.colorbar()

    # Put numbers inside cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    cm_filename = (
        "confusion_matrix_"
        + clean_filename(name)
        + ".png"
    )

    plt.savefig(
        RESULTS_DIR / cm_filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ------------------------------------------------------------
    # Store predictions
    # ------------------------------------------------------------

    for true_label, predicted_label in zip(
        y_test,
        y_pred
    ):

        prediction_records.append({
            "Model": name,
            "True_Label": true_label,
            "Predicted_Label": predicted_label,
            "Correct": (
                true_label == predicted_label
            )
        })

    # ------------------------------------------------------------
    # Store metrics
    # ------------------------------------------------------------

    results.append({
        "Model": name,
        "Test_Accuracy": accuracy,
        "Test_Balanced_Accuracy": balanced_accuracy,
        "Test_Macro_F1": macro_f1,
        "Test_Weighted_F1": weighted_f1,
    })


# ================================================================
# COMBINE RESULTS
# ================================================================

print_header("MODEL COMPARISON")

results_df = pd.DataFrame(results)

results_df = results_df.merge(
    cv_df,
    on="Model",
    how="left"
)

results_df = results_df.sort_values(
    "Test_Balanced_Accuracy",
    ascending=False
)

print(
    results_df.to_string(
        index=False
    )
)


# ================================================================
# SAVE MODEL COMPARISON
# ================================================================

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)


# ================================================================
# SAVE PREDICTIONS
# ================================================================

predictions_df = pd.DataFrame(
    prediction_records
)

predictions_df.to_csv(
    RESULTS_DIR / "model_predictions.csv",
    index=False
)


# ================================================================
# FIND BEST MODEL
# ================================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[
    best_model_name
]

print_header("BEST MODEL")

print(
    "Best model:",
    best_model_name
)

best_row = results_df.iloc[0]

print(
    f"\nTest Accuracy: "
    f"{best_row['Test_Accuracy']:.4f}"
)

print(
    f"Test Balanced Accuracy: "
    f"{best_row['Test_Balanced_Accuracy']:.4f}"
)

print(
    f"Test Macro F1: "
    f"{best_row['Test_Macro_F1']:.4f}"
)

print(
    f"Test Weighted F1: "
    f"{best_row['Test_Weighted_F1']:.4f}"
)


# ================================================================
# SAVE BEST MODEL
# ================================================================

joblib.dump(
    best_model,
    RESULTS_DIR / "best_model.joblib"
)

print(
    "\nBest model saved to:"
)

print(
    RESULTS_DIR / "best_model.joblib"
)


# ================================================================
# SAVE TEST SET
# ================================================================

test_output = X_test.copy()

test_output["True_Label"] = y_test.values

test_output.to_csv(
    RESULTS_DIR / "test_set.csv",
    index=False
)


# ================================================================
# SAVE TRAINING SET
# ================================================================

train_output = X_train.copy()

train_output["True_Label"] = y_train.values

train_output.to_csv(
    RESULTS_DIR / "train_set.csv",
    index=False
)


# ================================================================
# FINAL SUMMARY
# ================================================================

print_header("EXPERIMENT COMPLETE")

print(
    f"""
Dataset
-------
Original samples:       {len(df)}
Original classes:       {y_all.nunique()}

Benchmark dataset
-----------------
Samples used:           {len(X)}
Classes used:           {y.nunique()}
Raman features:         {X.shape[1]}

Split
-----
Training samples:       {len(X_train)}
Testing samples:        {len(X_test)}

Best model
----------
{best_model_name}

Test accuracy:
{best_row['Test_Accuracy']:.4f}

Test balanced accuracy:
{best_row['Test_Balanced_Accuracy']:.4f}

Test macro F1:
{best_row['Test_Macro_F1']:.4f}

Results directory:
{RESULTS_DIR}
"""
)

print(
    "Done."
)