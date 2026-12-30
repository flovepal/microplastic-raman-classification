"""
Raman Spectroscopy Preprocessing Experiment
============================================

Purpose:
    Compare multiple Raman preprocessing methods across several
    machine-learning models for polymer classification.

Dataset:
    processed/SLoPP_SLoPP-E_ML_ready.csv

Benchmark:
    - Minimum 5 samples per class
    - Fixed train/test split
    - Same split for every preprocessing method
    - Stratified cross-validation
    - No test-set leakage

Preprocessing methods:
    1. Raw
    2. StandardScaler
    3. SNV
    4. Vector Normalization
    5. Savitzky-Golay
    6. Savitzky-Golay + SNV
    7. First Derivative
    8. Savitzky-Golay + First Derivative
    9. Second Derivative
    10. Savitzky-Golay + Second Derivative

Models:
    1. Logistic Regression
    2. Linear SVM
    3. Random Forest
    4. Extra Trees
    5. KNN
    6. HistGradientBoosting

Metrics:
    - Accuracy
    - Balanced Accuracy
    - Macro F1
    - Weighted F1
    - Cross-validation Balanced Accuracy

Outputs:
    results/preprocessing_experiment/
"""

# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from scipy.signal import savgol_filter

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import joblib

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

MIN_SAMPLES_PER_CLASS = 5

TEST_SIZE = 0.20

CV_FOLDS = 5

# Raman preprocessing parameters
SG_WINDOW = 11
SG_POLYORDER = 3

# Output directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_DIR
    / "processed"
    / "SLoPP_SLoPP-E_ML_ready.csv"
)

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "preprocessing_experiment"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 70)
print("RAMAN PREPROCESSING EXPERIMENT")
print("=" * 70)

print()
print("Project directory:")
print(PROJECT_DIR)

print()
print("Dataset:")
print(DATASET_PATH)

print()
print("Results directory:")
print(RESULTS_DIR)


# ============================================================
# CUSTOM TRANSFORMERS
# ============================================================

class SNVTransformer(BaseEstimator, TransformerMixin):
    """
    Standard Normal Variate.

    Each individual spectrum is centered and scaled independently.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        mean = np.mean(X, axis=1, keepdims=True)
        std = np.std(X, axis=1, keepdims=True)

        std[std == 0] = 1.0

        return (X - mean) / std


class VectorNormalizationTransformer(
    BaseEstimator,
    TransformerMixin
):
    """
    Normalize each spectrum to unit Euclidean norm.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        norms = np.linalg.norm(X, axis=1, keepdims=True)

        norms[norms == 0] = 1.0

        return X / norms


class SavitzkyGolayTransformer(
    BaseEstimator,
    TransformerMixin
):
    """
    Savitzky-Golay smoothing.
    """

    def __init__(
        self,
        window_length=11,
        polyorder=3
    ):
        self.window_length = window_length
        self.polyorder = polyorder

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return savgol_filter(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            axis=1
        )


class FirstDerivativeTransformer(
    BaseEstimator,
    TransformerMixin
):
    """
    First derivative using Savitzky-Golay.
    """

    def __init__(
        self,
        window_length=11,
        polyorder=3
    ):
        self.window_length = window_length
        self.polyorder = polyorder

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return savgol_filter(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=1,
            axis=1
        )


class SecondDerivativeTransformer(
    BaseEstimator,
    TransformerMixin
):
    """
    Second derivative using Savitzky-Golay.
    """

    def __init__(
        self,
        window_length=11,
        polyorder=3
    ):
        self.window_length = window_length
        self.polyorder = polyorder

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        return savgol_filter(
            X,
            window_length=self.window_length,
            polyorder=self.polyorder,
            deriv=2,
            axis=1
        )


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("=" * 70)
print("LOADING DATASET")
print("=" * 70)

if not DATASET_PATH.exists():

    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print()
print("Original dataset shape:")
print(df.shape)


# ============================================================
# IDENTIFY FEATURES
# ============================================================

raman_columns = [
    column
    for column in df.columns
    if column.startswith("Raman_")
]

if len(raman_columns) == 0:

    raise ValueError(
        "No Raman features found."
    )

TARGET_COLUMN = "Polymer"

if TARGET_COLUMN not in df.columns:

    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found."
    )


X = df[raman_columns].copy()

y = df[TARGET_COLUMN].copy()


print()
print("Total samples:", len(df))
print("Raman features:", len(raman_columns))
print("Polymer classes:", y.nunique())


# ============================================================
# DATA QUALITY
# ============================================================

print()
print("=" * 70)
print("DATA QUALITY CHECK")
print("=" * 70)

missing_values = X.isna().sum().sum()

infinite_values = np.isinf(
    X.to_numpy()
).sum()

duplicate_spectra = X.duplicated().sum()

print()
print("Missing Raman values:", missing_values)
print("Infinite Raman values:", infinite_values)
print("Duplicate spectra:", duplicate_spectra)

if missing_values > 0:

    raise ValueError(
        "Dataset contains missing Raman values."
    )

if infinite_values > 0:

    raise ValueError(
        "Dataset contains infinite Raman values."
    )


# ============================================================
# CLASS FILTERING
# ============================================================

print()
print("=" * 70)
print("FILTERING CLASSES")
print("=" * 70)

class_counts = y.value_counts()

retained_classes = (
    class_counts[
        class_counts >= MIN_SAMPLES_PER_CLASS
    ]
    .index
)

excluded_classes = (
    class_counts[
        class_counts < MIN_SAMPLES_PER_CLASS
    ]
    .index
)

mask = y.isin(retained_classes)

X = X.loc[mask].reset_index(drop=True)

y = y.loc[mask].reset_index(drop=True)


print()
print("Minimum samples/class:")
print(MIN_SAMPLES_PER_CLASS)

print()
print("Classes retained:")
print(y.value_counts())

print()
print("Classes excluded:")
print(class_counts[
    class_counts < MIN_SAMPLES_PER_CLASS
])

print()
print("Final benchmark dataset:")
print("Samples:", len(X))
print("Features:", X.shape[1])
print("Classes:", y.nunique())


# ============================================================
# SAVE BENCHMARK DATASET
# ============================================================

benchmark_df = pd.concat(
    [
        y.rename("Polymer"),
        X
    ],
    axis=1
)

benchmark_path = (
    RESULTS_DIR
    / "benchmark_dataset.csv"
)

benchmark_df.to_csv(
    benchmark_path,
    index=False
)

print()
print("Benchmark dataset saved:")
print(benchmark_path)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print()
print("=" * 70)
print("CREATING FIXED TRAIN / TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print()
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# SAVE SPLIT
# ============================================================

train_indices, test_indices = train_test_split(
    np.arange(len(X)),
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

split_df = pd.DataFrame({
    "index": np.arange(len(X)),
    "split": [
        "train"
        if i in set(train_indices)
        else "test"
        for i in range(len(X))
    ]
})

split_df.to_csv(
    RESULTS_DIR / "train_test_split.csv",
    index=False
)


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# MODELS
# ============================================================

def create_models():

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=5000,
                C=1.0,
                solver="lbfgs"
            ),

        "Linear SVM":
            SVC(
                kernel="linear",
                C=1.0
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=500,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1
            ),

        "Extra Trees":
            ExtraTreesClassifier(
                n_estimators=500,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=-1
            ),

        "KNN":
            KNeighborsClassifier(
                n_neighbors=5
            ),

        "HistGradientBoosting":
            HistGradientBoostingClassifier(
                max_iter=300,
                learning_rate=0.05,
                random_state=RANDOM_STATE
            )
    }

    return models


# ============================================================
# PREPROCESSING PIPELINES
# ============================================================

def create_preprocessing():

    preprocessing = {

        "Raw":
            [],

        "StandardScaler":
            [
                StandardScaler()
            ],

        "SNV":
            [
                SNVTransformer()
            ],

        "Vector_Normalization":
            [
                VectorNormalizationTransformer()
            ],

        "Savitzky_Golay":
            [
                SavitzkyGolayTransformer(
                    window_length=SG_WINDOW,
                    polyorder=SG_POLYORDER
                )
            ],

        "Savitzky_Golay_SNV":
            [
                SavitzkyGolayTransformer(
                    window_length=SG_WINDOW,
                    polyorder=SG_POLYORDER
                ),
                SNVTransformer()
            ],

        "First_Derivative":
            [
                FirstDerivativeTransformer(
                    window_length=SG_WINDOW,
                    polyorder=SG_POLYORDER
                )
            ],

        "Savitzky_Golay_First_Derivative":
            [
                FirstDerivativeTransformer(
                    window_length=SG_WINDOW,
                    polyorder=SG_POLYORDER
                )
            ],

        "Second_Derivative":
            [
                SecondDerivativeTransformer(
                    window_length=SG_WINDOW,
                    polyorder=SG_POLYORDER
                )
            ],

        "Savitzky_Golay_Second_Derivative":
            [
                SecondDerivativeTransformer(
                    window_length=SG_WINDOW,
                    polyorder=SG_POLYORDER
                )
            ]
    }

    return preprocessing


# ============================================================
# BUILD PIPELINE
# ============================================================

def build_pipeline(
    preprocessing_steps,
    model
):

    steps = []

    for i, transformer in enumerate(
        preprocessing_steps
    ):

        steps.append(
            (
                f"preprocess_{i}",
                transformer
            )
        )

    steps.append(
        (
            "model",
            model
        )
    )

    return Pipeline(steps)


# ============================================================
# RUN EXPERIMENT
# ============================================================

print()
print("=" * 70)
print("PREPROCESSING METHODS")
print("=" * 70)

preprocessing_methods = (
    create_preprocessing()
)

for name in preprocessing_methods:

    print(" -", name)


models = create_models()

print()
print("=" * 70)
print("MODELS")
print("=" * 70)

for name in models:

    print(" -", name)


# ============================================================
# RESULTS STORAGE
# ============================================================

results = []

best_model = None
best_pipeline = None

best_score = -np.inf


# ============================================================
# EXPERIMENT LOOP
# ============================================================

for preprocessing_name, preprocessing_steps in (
    preprocessing_methods.items()
):

    print()
    print("=" * 70)
    print(
        f"PREPROCESSING: {preprocessing_name}"
    )
    print("=" * 70)

    for model_name, model in models.items():

        print()
        print("-" * 60)
        print(
            f"{preprocessing_name} + "
            f"{model_name}"
        )
        print("-" * 60)

        pipeline = build_pipeline(
            preprocessing_steps,
            model
        )

        # ----------------------------------------------------
        # CROSS VALIDATION
        # ----------------------------------------------------

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="balanced_accuracy",
            n_jobs=-1
        )

        cv_mean = cv_scores.mean()

        cv_std = cv_scores.std()

        print(
            f"CV Balanced Accuracy: "
            f"{cv_mean:.4f} ± {cv_std:.4f}"
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        pipeline.fit(
            X_train,
            y_train
        )

        # ----------------------------------------------------
        # TEST
        # ----------------------------------------------------

        y_pred = pipeline.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            y_pred
        )

        balanced_accuracy = (
            balanced_accuracy_score(
                y_test,
                y_pred
            )
        )

        macro_f1 = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        print(
            f"Test Accuracy:           "
            f"{accuracy:.4f}"
        )

        print(
            f"Test Balanced Accuracy:  "
            f"{balanced_accuracy:.4f}"
        )

        print(
            f"Test Macro F1:            "
            f"{macro_f1:.4f}"
        )

        print(
            f"Test Weighted F1:         "
            f"{weighted_f1:.4f}"
        )

        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        results.append({

            "Preprocessing":
                preprocessing_name,

            "Model":
                model_name,

            "Test_Accuracy":
                accuracy,

            "Test_Balanced_Accuracy":
                balanced_accuracy,

            "Test_Macro_F1":
                macro_f1,

            "Test_Weighted_F1":
                weighted_f1,

            "CV_Balanced_Accuracy_Mean":
                cv_mean,

            "CV_Balanced_Accuracy_STD":
                cv_std
        })

        # ----------------------------------------------------
        # BEST MODEL
        # ----------------------------------------------------

        # Primary selection criterion:
        # CV balanced accuracy.
        #
        # This is safer than selecting based on
        # test-set performance.

        if cv_mean > best_score:

            best_score = cv_mean

            best_model = (
                f"{preprocessing_name} + "
                f"{model_name}"
            )

            best_pipeline = pipeline


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=[
        "CV_Balanced_Accuracy_Mean",
        "Test_Balanced_Accuracy",
        "Test_Macro_F1"
    ],
    ascending=False
)

results_df = results_df.reset_index(
    drop=True
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = (
    RESULTS_DIR
    / "raman_preprocessing_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# PRINT COMPARISON
# ============================================================

print()
print("=" * 70)
print("RAMAN PREPROCESSING MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# BEST MODEL
# ============================================================

print()
print("=" * 70)
print("BEST MODEL")
print("=" * 70)

print()
print("Best pipeline:")
print(best_model)

print()
print(
    "Best CV Balanced Accuracy:"
)
print(
    f"{best_score:.4f}"
)


# ============================================================
# FIT BEST MODEL ON TRAINING DATA
# ============================================================

best_pipeline.fit(
    X_train,
    y_train
)

best_predictions = (
    best_pipeline.predict(X_test)
)


# ============================================================
# BEST MODEL TEST METRICS
# ============================================================

best_accuracy = accuracy_score(
    y_test,
    best_predictions
)

best_balanced_accuracy = (
    balanced_accuracy_score(
        y_test,
        best_predictions
    )
)

best_macro_f1 = f1_score(
    y_test,
    best_predictions,
    average="macro",
    zero_division=0
)

best_weighted_f1 = f1_score(
    y_test,
    best_predictions,
    average="weighted",
    zero_division=0
)


print()
print("Best model test performance:")
print()
print(
    f"Accuracy: "
    f"{best_accuracy:.4f}"
)

print(
    f"Balanced Accuracy: "
    f"{best_balanced_accuracy:.4f}"
)

print(
    f"Macro F1: "
    f"{best_macro_f1:.4f}"
)

print(
    f"Weighted F1: "
    f"{best_weighted_f1:.4f}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

classification_report_text = (
    classification_report(
        y_test,
        best_predictions,
        zero_division=0
    )
)

print()
print("=" * 70)
print("BEST MODEL CLASSIFICATION REPORT")
print("=" * 70)

print()
print(classification_report_text)


with open(
    RESULTS_DIR
    / "best_model_classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        classification_report_text
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

labels = sorted(
    y.unique()
)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    RESULTS_DIR
    / "best_model_confusion_matrix.csv"
)


# ============================================================
# SAVE BEST MODEL
# ============================================================

best_model_path = (
    RESULTS_DIR
    / "best_preprocessing_model.joblib"
)

joblib.dump(
    best_pipeline,
    best_model_path
)

print()
print("Best model saved:")
print(best_model_path)


# ============================================================
# SAVE EXPERIMENT SUMMARY
# ============================================================

summary = {

    "original_samples":
        len(df),

    "benchmark_samples":
        len(X),

    "original_classes":
        y.nunique(),

    "raman_features":
        len(raman_columns),

    "training_samples":
        len(X_train),

    "testing_samples":
        len(X_test),

    "minimum_samples_per_class":
        MIN_SAMPLES_PER_CLASS,

    "cv_folds":
        CV_FOLDS,

    "random_state":
        RANDOM_STATE,

    "best_pipeline":
        best_model,

    "best_cv_balanced_accuracy":
        best_score,

    "best_test_accuracy":
        best_accuracy,

    "best_test_balanced_accuracy":
        best_balanced_accuracy,

    "best_test_macro_f1":
        best_macro_f1,

    "best_test_weighted_f1":
        best_weighted_f1
}

summary_df = pd.DataFrame(
    [summary]
)

summary_df.to_csv(
    RESULTS_DIR
    / "experiment_summary.csv",
    index=False
)


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("EXPERIMENT COMPLETE")
print("=" * 70)

print()
print("Benchmark:")
print(
    f"{len(X)} samples / "
    f"{y.nunique()} classes / "
    f"{len(raman_columns)} Raman features"
)

print()
print("Best pipeline:")
print(best_model)

print()
print(
    f"CV Balanced Accuracy: "
    f"{best_score:.4f}"
)

print(
    f"Test Balanced Accuracy: "
    f"{best_balanced_accuracy:.4f}"
)

print(
    f"Test Macro F1: "
    f"{best_macro_f1:.4f}"
)

print()
print("Results directory:")
print(RESULTS_DIR)

print()
print("Done.")