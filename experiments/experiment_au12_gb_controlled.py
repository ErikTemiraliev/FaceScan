
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor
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

BASE = Path(__file__).resolve().parent.parent
OUTPUT = BASE / "ckplus_results" / "au12_gb_controlled"
OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.30
N_SPLITS = 5

FEATURE_START = 136
FEATURE_END = 157

CONFIGURATIONS = {
    "Original: 150 estimators + Huber": {
        "n_estimators": 150,
        "loss": "huber",
    },
    "100 estimators + Huber": {
        "n_estimators": 100,
        "loss": "huber",
    },
    "100 estimators + squared error": {
        "n_estimators": 100,
        "loss": "squared_error",
    },
}


def create_model(params):
    return GradientBoostingRegressor(
        n_estimators=params["n_estimators"],
        learning_rate=0.05,
        max_depth=2,
        loss=params["loss"],
        random_state=RANDOM_STATE,
    )


def calculate_metrics(y_true, predictions):
    rounded = np.clip(np.rint(predictions), 0, 5)

    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, predictions))
        ),
        "within_one_level_percent": float(
            np.mean(np.abs(y_true - rounded) <= 1) * 100
        ),
    }


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nAU12 CONTROLLED GRADIENT BOOSTING EXPERIMENT")
print("=" * 65)

print("Loading CK+ dataset...")
samples = load_dataset()

au12 = samples[12]

X_all = np.asarray(au12["X"], dtype=float)
y = np.asarray(au12["y"], dtype=float)
groups = np.asarray(au12["groups"])

X = X_all[:, FEATURE_START:FEATURE_END]

print("\nDATASET")
print("-" * 40)
print("AU12 samples:", len(y))
print("Subjects:", len(np.unique(groups)))
print("Features:", X.shape[1])


# --------------------------------------------------
# SUBJECT-LEVEL TRAIN / TEST SPLIT
# --------------------------------------------------

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X[train_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_test = y[test_idx]

groups_train = groups[train_idx]
groups_test = groups[test_idx]

shared = set(groups_train) & set(groups_test)

if shared:
    raise RuntimeError(f"Subject leakage detected: {shared}")

print("\nSUBJECT-LEVEL SPLIT")
print("-" * 40)
print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))
print("Training subjects:", len(np.unique(groups_train)))
print("Testing subjects:", len(np.unique(groups_test)))
print("Shared subjects:", len(shared))


# --------------------------------------------------
# CROSS-VALIDATION AND FINAL TEST
# --------------------------------------------------

cv = GroupKFold(n_splits=N_SPLITS)

results = {}
fitted_models = {}
test_predictions = {}

for name, params in CONFIGURATIONS.items():

    print("\n" + "=" * 65)
    print(name)

    fold_maes = []

    for fold, (tr, val) in enumerate(
        cv.split(X_train, y_train, groups_train), start=1
    ):
        model = create_model(params)
        model.fit(X_train[tr], y_train[tr])

        predictions = model.predict(X_train[val])
        mae = mean_absolute_error(y_train[val], predictions)

        fold_maes.append(float(mae))
        print(f"Fold {fold}: MAE={mae:.4f}")

    cv_mae = float(np.mean(fold_maes))

    final_model = create_model(params)
    final_model.fit(X_train, y_train)

    predictions = final_model.predict(X_test)
    metrics = calculate_metrics(y_test, predictions)

    results[name] = {
        "parameters": params,
        "cv_mae": cv_mae,
        "test_metrics": metrics,
    }

    fitted_models[name] = final_model
    test_predictions[name] = predictions

    print(f"Mean CV MAE: {cv_mae:.4f}")
    print(f"Test MAE: {metrics['mae']:.4f}")
    print(f"Test RMSE: {metrics['rmse']:.4f}")
    print(
        "Within ±1:",
        f"{metrics['within_one_level_percent']:.2f}%"
    )


# --------------------------------------------------
# SELECT BY TRAINING CROSS-VALIDATION ONLY
# --------------------------------------------------

selected_name = min(
    results,
    key=lambda name: results[name]["cv_mae"]
)

selected_model = fitted_models[selected_name]

joblib.dump(
    {
        "model": selected_model,
        "selected_configuration": selected_name,
        "feature_start": FEATURE_START,
        "feature_end": FEATURE_END,
        "feature_name": "Geometric only",
        "results": results,
    },
    OUTPUT / "au12_gb_controlled_models.joblib",
)


# --------------------------------------------------
# SAVE TEST PREDICTIONS
# --------------------------------------------------

prediction_data = {
    "subject": groups_test.astype(str).tolist(),
    "actual_intensity": y_test.tolist(),
}

for name, predictions in test_predictions.items():
    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
    )
    prediction_data[safe_name] = predictions.tolist()

import csv

csv_path = OUTPUT / "au12_gb_controlled_predictions.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(prediction_data.keys())

    for i in range(len(y_test)):
        writer.writerow([
            prediction_data[key][i]
            for key in prediction_data
        ])


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report = {
    "experiment": "AU12 controlled Gradient Boosting comparison",
    "samples": len(y),
    "training_samples": len(train_idx),
    "test_samples": len(test_idx),
    "training_subjects": len(np.unique(groups_train)),
    "test_subjects": len(np.unique(groups_test)),
    "shared_subjects": len(shared),
    "features": "Geometric only",
    "feature_count": X.shape[1],
    "selection_method": "5-fold GroupKFold on training subjects",
    "selected_configuration": selected_name,
    "results": results,
}

with open(OUTPUT / "au12_gb_controlled_results.json", "w") as file:
    json.dump(report, file, indent=4)

print("\n" + "=" * 65)
print("FINAL COMPARISON")
print("=" * 65)

for name, result in results.items():
    metrics = result["test_metrics"]
    print(
        f"{name}: "
        f"CV MAE={result['cv_mae']:.4f} | "
        f"Test MAE={metrics['mae']:.4f} | "
        f"RMSE={metrics['rmse']:.4f} | "
        f"Within ±1={metrics['within_one_level_percent']:.2f}%"
    )

print("\nSelected by training CV:", selected_name)
print("Results saved to:", OUTPUT)
print("Production model was not changed.")
