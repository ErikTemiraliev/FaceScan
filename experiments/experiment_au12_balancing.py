
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / 'training') not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / 'training'))
from train_au_intensity_mediapipe import load_dataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.30
N_SPLITS = 5

FEATURE_START = 136
FEATURE_END = 157

OUTPUT_DIR = PROJECT_ROOT / "ckplus_results" / "au12_balancing_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions):
    mae = mean_absolute_error(y_true, predictions)
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    within_one = np.mean(
        np.abs(np.round(predictions) - y_true) <= 1
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "within_one_level_percent": float(within_one),
    }


def balanced_sample_weights(y):
    """
    Give less frequent intensity levels more weight.
    Weights are calculated from the training labels only.
    """
    _, inverse, counts = np.unique(
        y, return_inverse=True, return_counts=True
    )

    weights = len(y) / (len(counts) * counts[inverse])

    # Normalize weights to have an average of 1.
    weights = weights / np.mean(weights)

    return weights


# --------------------------------------------------
# MODELS
# --------------------------------------------------

def create_models():
    return {
        "Gradient Boosting (unweighted)": {
            "model": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=2,
                random_state=RANDOM_STATE,
            ),
            "balanced": False,
        },

        "Random Forest (balanced)": {
            "model": RandomForestRegressor(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "balanced": True,
        },

        "Extra Trees (balanced)": {
            "model": ExtraTreesRegressor(
                n_estimators=300,
                max_depth=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "balanced": True,
        },
    }


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nAU12 BALANCING EXPERIMENT")
print("=" * 60)

print("Loading CK+ dataset...")
samples = load_dataset()

au12 = samples[12]

X_all = np.asarray(au12["X"], dtype=float)
y_all = np.asarray(au12["y"], dtype=float)
groups = np.asarray(au12["groups"])

X = X_all[:, FEATURE_START:FEATURE_END]

print("\nDATASET")
print("-" * 40)
print("AU12 samples:", len(y_all))
print("Unique subjects:", len(np.unique(groups)))
print("Features:", X.shape[1])
print("Feature range:", FEATURE_START, "to", FEATURE_END - 1)


# --------------------------------------------------
# SUBJECT-LEVEL TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(X, y_all, groups)
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y_all[train_idx], y_all[test_idx]

groups_train = groups[train_idx]
groups_test = groups[test_idx]

shared_subjects = set(groups_train) & set(groups_test)

if shared_subjects:
    raise RuntimeError(
        f"Subject leakage detected: {shared_subjects}"
    )

print("\nSUBJECT-LEVEL SPLIT")
print("-" * 40)
print("Training samples:", len(y_train))
print("Testing samples:", len(y_test))
print("Training subjects:", len(np.unique(groups_train)))
print("Testing subjects:", len(np.unique(groups_test)))
print("Shared subjects:", len(shared_subjects))


# --------------------------------------------------
# TRAINING-ONLY CROSS-VALIDATION
# --------------------------------------------------

print("\nMODEL SELECTION")
print("-" * 60)
print("Using 5-fold GroupKFold on training subjects only.")

models = create_models()
cv = GroupKFold(n_splits=N_SPLITS)

cv_results = {}

for model_name, config in models.items():
    print(f"\nEvaluating: {model_name}")

    oof_predictions = np.full(len(y_train), np.nan)

    for fold, (fit_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups_train), start=1
    ):
        model = create_models()[model_name]["model"]

        X_fit = X_train[fit_idx]
        y_fit = y_train[fit_idx]

        if config["balanced"]:
            weights = balanced_sample_weights(y_fit)
            model.fit(X_fit, y_fit, sample_weight=weights)
        else:
            model.fit(X_fit, y_fit)

        oof_predictions[val_idx] = model.predict(X_train[val_idx])

    if np.isnan(oof_predictions).any():
        raise RuntimeError("Some cross-validation predictions are missing.")

    metrics = calculate_metrics(y_train, oof_predictions)
    cv_results[model_name] = metrics

    print(
        f"CV MAE={metrics['mae']:.4f} | "
        f"RMSE={metrics['rmse']:.4f} | "
        f"Within one level={metrics['within_one_level_percent']:.2f}%"
    )


# --------------------------------------------------
# SELECT MODEL USING CV MAE
# --------------------------------------------------

best_model_name = min(
    cv_results,
    key=lambda name: cv_results[name]["mae"]
)

best_config = create_models()[best_model_name]

print("\nSELECTED MODEL")
print("-" * 40)
print(best_model_name)
print("Selected using training-only CV MAE.")


# --------------------------------------------------
# FINAL TEST EVALUATION
# --------------------------------------------------

print("\nINDEPENDENT TEST RESULTS")
print("-" * 60)

test_results = {}

for model_name, config in models.items():
    model = create_models()[model_name]["model"]

    if config["balanced"]:
        weights = balanced_sample_weights(y_train)
        model.fit(X_train, y_train, sample_weight=weights)
    else:
        model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)

    test_results[model_name] = metrics

    print(f"\n{model_name}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(
        "Within one intensity level: "
        f"{metrics['within_one_level_percent']:.2f}%"
    )


# --------------------------------------------------
# MEDIAN BASELINE
# --------------------------------------------------

baseline_predictions = np.full(
    len(y_test), np.median(y_train)
)

baseline_metrics = calculate_metrics(
    y_test, baseline_predictions
)

test_results["Median baseline"] = baseline_metrics

print("\nMedian baseline")
print(f"MAE: {baseline_metrics['mae']:.4f}")
print(f"RMSE: {baseline_metrics['rmse']:.4f}")
print(
    "Within one intensity level: "
    f"{baseline_metrics['within_one_level_percent']:.2f}%"
)


# --------------------------------------------------
# SAVE BEST MODEL
# --------------------------------------------------

best_model = best_config["model"]

if best_config["balanced"]:
    final_weights = balanced_sample_weights(y_train)
    best_model.fit(
        X_train, y_train, sample_weight=final_weights
    )
else:
    best_model.fit(X_train, y_train)

joblib.dump(
    {
        "model": best_model,
        "feature_start": FEATURE_START,
        "feature_end": FEATURE_END,
        "feature_name": "Geometric only",
        "algorithm_name": best_model_name,
        "training_subjects": sorted(
            set(groups_train.tolist())
        ),
        "test_subjects": sorted(
            set(groups_test.tolist())
        ),
    },
    OUTPUT_DIR / "au12_balanced_experiment_model.joblib",
)


# --------------------------------------------------
# SAVE TEST PREDICTIONS
# --------------------------------------------------

final_predictions = best_model.predict(X_test)

with open(
    OUTPUT_DIR / "au12_balanced_experiment_predictions.csv",
    "w",
    newline="",
) as f:
    writer = csv.writer(f)

    writer.writerow([
        "subject",
        "actual_intensity",
        "predicted_intensity",
        "rounded_prediction",
        "absolute_error",
    ])

    for subject, actual, prediction in zip(
        groups_test, y_test, final_predictions
    ):
        writer.writerow([
            subject,
            float(actual),
            float(prediction),
            int(np.round(prediction)),
            float(abs(actual - prediction)),
        ])


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results = {
    "experiment": "AU12 balanced sample-weight comparison",
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "feature_range": [FEATURE_START, FEATURE_END],
    "training_samples": int(len(y_train)),
    "test_samples": int(len(y_test)),
    "training_subjects": int(len(np.unique(groups_train))),
    "test_subjects": int(len(np.unique(groups_test))),
    "shared_subjects": int(len(shared_subjects)),
    "selected_model": best_model_name,
    "cross_validation_results": cv_results,
    "independent_test_results": test_results,
}

with open(
    OUTPUT_DIR / "au12_balanced_experiment_results.json",
    "w",
) as f:
    json.dump(results, f, indent=4)

print("\nRESULTS SAVED")
print("-" * 40)
print("Folder:", OUTPUT_DIR)
print("Model: au12_balanced_experiment_model.joblib")
print("Predictions: au12_balanced_experiment_predictions.csv")
print("Results: au12_balanced_experiment_results.json")

print("\nExperiment completed successfully.")
