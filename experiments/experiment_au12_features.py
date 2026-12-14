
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

OUTPUT_DIR = PROJECT_ROOT / "ckplus_results" / "au12_feature_experiment"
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


# --------------------------------------------------
# FEATURE CONFIGURATIONS
# --------------------------------------------------

FEATURE_CONFIGS = {
    "Geometric only": (136, 157),
    "Landmark coordinates only": (0, 136),
    "Combined": (0, 157),
}


# --------------------------------------------------
# MODEL CONFIGURATIONS
# --------------------------------------------------

def create_models():
    return {
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            max_depth=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nAU12 FEATURE COMPARISON EXPERIMENT")
print("=" * 65)

print("Loading CK+ dataset...")
samples = load_dataset()

au12 = samples[12]

X_all = np.asarray(au12["X"], dtype=float)
y = np.asarray(au12["y"], dtype=float)
groups = np.asarray(au12["groups"])

print("\nDATASET")
print("-" * 40)
print("AU12 samples:", len(y))
print("Unique subjects:", len(np.unique(groups)))
print("Total available features:", X_all.shape[1])


# --------------------------------------------------
# SUBJECT-LEVEL TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(X_all, y, groups)
)

y_train = y[train_idx]
y_test = y[test_idx]

groups_train = groups[train_idx]
groups_test = groups[test_idx]

shared_subjects = set(groups_train) & set(groups_test)

if shared_subjects:
    raise RuntimeError(
        f"Subject leakage detected: {shared_subjects}"
    )

print("\nSUBJECT-LEVEL SPLIT")
print("-" * 40)
print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))
print("Training subjects:", len(np.unique(groups_train)))
print("Testing subjects:", len(np.unique(groups_test)))
print("Shared subjects:", len(shared_subjects))


# --------------------------------------------------
# CROSS-VALIDATION AND TEST EVALUATION
# --------------------------------------------------

cv = GroupKFold(n_splits=N_SPLITS)

cv_results = {}
test_results = {}
fitted_models = {}
test_predictions = {}

print("\nFEATURE AND MODEL COMPARISON")
print("=" * 65)
print("Cross-validation uses training subjects only.")

for feature_name, (start, end) in FEATURE_CONFIGS.items():

    X = X_all[:, start:end]

    X_train = X[train_idx]
    X_test = X[test_idx]

    print(f"\nFEATURE CONFIGURATION: {feature_name}")
    print(f"Number of features: {end - start}")
    print("-" * 65)

    for model_name in create_models():

        oof_predictions = np.full(len(y_train), np.nan)

        # Training-only grouped cross-validation
        for fit_idx, val_idx in cv.split(
            X_train, y_train, groups_train
        ):
            model = create_models()[model_name]

            model.fit(
                X_train[fit_idx],
                y_train[fit_idx],
            )

            oof_predictions[val_idx] = model.predict(
                X_train[val_idx]
            )

        if np.isnan(oof_predictions).any():
            raise RuntimeError(
                "Missing cross-validation predictions."
            )

        cv_metrics = calculate_metrics(
            y_train, oof_predictions
        )

        key = f"{feature_name} + {model_name}"
        cv_results[key] = cv_metrics

        # Fit on all training subjects
        final_model = create_models()[model_name]
        final_model.fit(X_train, y_train)

        predictions = final_model.predict(X_test)

        test_metrics = calculate_metrics(
            y_test, predictions
        )

        test_results[key] = test_metrics
        fitted_models[key] = final_model
        test_predictions[key] = predictions

        print(
            f"{model_name}: "
            f"CV MAE={cv_metrics['mae']:.4f} | "
            f"Test MAE={test_metrics['mae']:.4f} | "
            f"Test RMSE={test_metrics['rmse']:.4f} | "
            f"Within ±1={test_metrics['within_one_level_percent']:.2f}%"
        )


# --------------------------------------------------
# SELECT MODEL USING CV ONLY
# --------------------------------------------------

selected_key = min(
    cv_results,
    key=lambda key: cv_results[key]["mae"]
)

selected_feature_name, selected_model_name = selected_key.split(
    " + ", 1
)

selected_start, selected_end = FEATURE_CONFIGS[
    selected_feature_name
]

selected_model = fitted_models[selected_key]
selected_predictions = test_predictions[selected_key]

print("\nSELECTED CONFIGURATION")
print("-" * 50)
print("Feature configuration:", selected_feature_name)
print("Algorithm:", selected_model_name)
print("Selected using training-only CV MAE.")
print("Independent test MAE:", test_results[selected_key]["mae"])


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

print("\nMEDIAN BASELINE")
print("-" * 50)
print(f"MAE: {baseline_metrics['mae']:.4f}")
print(f"RMSE: {baseline_metrics['rmse']:.4f}")
print(
    "Within ±1 intensity level: "
    f"{baseline_metrics['within_one_level_percent']:.2f}%"
)


# --------------------------------------------------
# SAVE SELECTED MODEL
# --------------------------------------------------

joblib.dump(
    {
        "model": selected_model,
        "feature_start": selected_start,
        "feature_end": selected_end,
        "feature_name": selected_feature_name,
        "algorithm_name": selected_model_name,
        "training_subjects": sorted(
            set(groups_train.tolist())
        ),
        "test_subjects": sorted(
            set(groups_test.tolist())
        ),
    },
    OUTPUT_DIR / "au12_feature_experiment_model.joblib",
)


# --------------------------------------------------
# SAVE SELECTED MODEL PREDICTIONS
# --------------------------------------------------

with open(
    OUTPUT_DIR / "au12_feature_experiment_predictions.csv",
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
        groups_test, y_test, selected_predictions
    ):
        writer.writerow([
            subject,
            float(actual),
            float(prediction),
            int(np.round(prediction)),
            float(abs(actual - prediction)),
        ])


# --------------------------------------------------
# SAVE ALL RESULTS
# --------------------------------------------------

results = {
    "experiment": "AU12 feature configuration comparison",
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "training_samples": int(len(train_idx)),
    "test_samples": int(len(test_idx)),
    "training_subjects": int(len(np.unique(groups_train))),
    "test_subjects": int(len(np.unique(groups_test))),
    "shared_subjects": int(len(shared_subjects)),
    "feature_configurations": {
        name: {
            "start": start,
            "end": end,
            "number_of_features": end - start,
        }
        for name, (start, end) in FEATURE_CONFIGS.items()
    },
    "cross_validation_results": cv_results,
    "independent_test_results": test_results,
    "selected_configuration": selected_key,
}

with open(
    OUTPUT_DIR / "au12_feature_experiment_results.json",
    "w",
) as f:
    json.dump(results, f, indent=4)


print("\nRESULTS SAVED")
print("-" * 50)
print("Folder:", OUTPUT_DIR)
print("Model: au12_feature_experiment_model.joblib")
print("Predictions: au12_feature_experiment_predictions.csv")
print("Results: au12_feature_experiment_results.json")

print("\nFeature comparison completed successfully.")
