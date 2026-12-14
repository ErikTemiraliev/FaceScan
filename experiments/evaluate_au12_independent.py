
import csv
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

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
OUTPUT = BASE / "ckplus_results" / "au12_independent_test"
OUTPUT.mkdir(parents=True, exist_ok=True)

AU = 12
RANDOM_STATE = 42
TEST_SIZE = 0.30

FEATURE_TYPES = {
    "Geometric only": (136, 157),
    "Landmark coordinates only": (0, 136),
    "Combined": (0, 157)
}

ALGORITHM_FACTORIES = {
    "Extra Trees": lambda: ExtraTreesRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "Gradient Boosting": lambda: GradientBoostingRegressor(
        n_estimators=150,
        max_depth=2,
        learning_rate=0.05,
        loss="huber",
        random_state=RANDOM_STATE
    )
}


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(y_true, predictions):
    predictions = np.clip(predictions, 0, 5)

    rounded = np.clip(np.rint(predictions), 0, 5)

    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(
            np.sqrt(mean_squared_error(y_true, predictions))
        ),
        "within_one_level_percent": float(
            np.mean(np.abs(rounded - y_true) <= 1) * 100
        )
    }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("AU12 INDEPENDENT SUBJECT-LEVEL EVALUATION")
    print("=" * 60)

    print("\nLoading CK+ dataset...")
    samples = load_dataset()

    X = np.asarray(samples[AU]["X"], dtype=np.float64)
    y = np.asarray(samples[AU]["y"], dtype=np.float64)
    groups = np.asarray(samples[AU]["groups"])

    unique_subjects = np.unique(groups)

    print(f"\nAU12 samples: {len(y)}")
    print(f"AU12 subjects: {len(unique_subjects)}")

    if len(y) < 20 or len(unique_subjects) < 10:
        raise RuntimeError(
            "Not enough AU12 data for independent evaluation."
        )

    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("Dataset contains invalid numeric values.")

    # --------------------------------------------------
    # SUBJECT-LEVEL TRAIN / TEST SPLIT
    # --------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X[train_idx]
    y_train = y[train_idx]
    groups_train = groups[train_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]
    groups_test = groups[test_idx]

    train_subjects = np.unique(groups_train)
    test_subjects = np.unique(groups_test)

    overlap = set(train_subjects) & set(test_subjects)

    if overlap:
        raise RuntimeError(
            f"Subject leakage detected: {overlap}"
        )

    if len(train_subjects) < 5:
        raise RuntimeError(
            "Fewer than five training subjects; cannot run 5-fold GroupKFold."
        )

    print("\nSUBJECT-LEVEL SPLIT")
    print(f"Training samples: {len(train_idx)}")
    print(f"Testing samples: {len(test_idx)}")
    print(f"Training subjects: {len(train_subjects)}")
    print(f"Testing subjects: {len(test_subjects)}")
    print(f"Shared subjects: {len(overlap)}")

    # --------------------------------------------------
    # MODEL SELECTION USING TRAINING SUBJECTS ONLY
    # --------------------------------------------------

    print("\nMODEL SELECTION")
    print("Using 5-fold GroupKFold on training subjects only.")

    cv = GroupKFold(n_splits=5)

    best = None
    selection_results = {}

    for feature_name, (start, end) in FEATURE_TYPES.items():

        X_feature = X_train[:, start:end]

        for algorithm_name, factory in ALGORITHM_FACTORIES.items():

            oof_predictions = np.zeros(len(y_train))

            for fold, (fold_train, fold_valid) in enumerate(
                cv.split(X_feature, y_train, groups_train),
                start=1
            ):

                model = factory()

                model.fit(
                    X_feature[fold_train],
                    y_train[fold_train]
                )

                oof_predictions[fold_valid] = np.clip(
                    model.predict(X_feature[fold_valid]),
                    0,
                    5
                )

            metrics = calculate_metrics(
                y_train,
                oof_predictions
            )

            key = f"{feature_name} + {algorithm_name}"
            selection_results[key] = metrics

            print(
                f"{key}: "
                f"MAE={metrics['mae']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, "
                f"Within one level="
                f"{metrics['within_one_level_percent']:.2f}%"
            )

            if best is None or metrics["mae"] < best["mae"]:
                best = {
                    "feature_name": feature_name,
                    "algorithm_name": algorithm_name,
                    "start": start,
                    "end": end,
                    "mae": metrics["mae"]
                }

    print("\nSELECTED MODEL")
    print(best)

    # --------------------------------------------------
    # TRAIN SELECTED MODEL ON ALL TRAINING SUBJECTS
    # --------------------------------------------------

    X_train_selected = X_train[:, best["start"]:best["end"]]
    X_test_selected = X_test[:, best["start"]:best["end"]]

    final_model = ALGORITHM_FACTORIES[
        best["algorithm_name"]
    ]()

    final_model.fit(X_train_selected, y_train)

    # --------------------------------------------------
    # ONE-TIME INDEPENDENT TEST
    # --------------------------------------------------

    predictions = np.clip(
        final_model.predict(X_test_selected),
        0,
        5
    )

    test_metrics = calculate_metrics(y_test, predictions)

    # Training-only median baseline
    baseline_predictions = np.full(
        len(y_test),
        np.median(y_train),
        dtype=float
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    print("\nINDEPENDENT TEST RESULTS")
    print(f"Selected model: {best['feature_name']} + {best['algorithm_name']}")

    print("\nModel:")
    print(f"MAE: {test_metrics['mae']:.4f}")
    print(f"RMSE: {test_metrics['rmse']:.4f}")
    print(
        "Within one intensity level: "
        f"{test_metrics['within_one_level_percent']:.2f}%"
    )

    print("\nMedian baseline:")
    print(f"MAE: {baseline_metrics['mae']:.4f}")
    print(f"RMSE: {baseline_metrics['rmse']:.4f}")
    print(
        "Within one intensity level: "
        f"{baseline_metrics['within_one_level_percent']:.2f}%"
    )

    # --------------------------------------------------
    # SAVE RESULTS SEPARATELY
    # --------------------------------------------------

    results = {
        "evaluation": "Independent subject-level AU12 test",
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cross_validation": "5-fold GroupKFold on training subjects only",
        "samples_total": int(len(y)),
        "subjects_total": int(len(unique_subjects)),
        "training_samples": int(len(train_idx)),
        "testing_samples": int(len(test_idx)),
        "training_subjects": int(len(train_subjects)),
        "testing_subjects": int(len(test_subjects)),
        "shared_subjects": int(len(overlap)),
        "selected_model": {
            "feature_name": best["feature_name"],
            "algorithm_name": best["algorithm_name"],
            "feature_start": best["start"],
            "feature_end": best["end"],
            "training_cv_mae": best["mae"]
        },
        "selection_results": selection_results,
        "independent_test": test_metrics,
        "median_baseline": baseline_metrics
    }

    json_path = OUTPUT / "au12_independent_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    report_path = OUTPUT / "au12_independent_report.txt"

    report = [
        "FaceScan - AU12 Independent Evaluation",
        "=" * 48,
        "Split: subject-level GroupShuffleSplit",
        "Model selection: 5-fold GroupKFold on training subjects only",
        "Test subjects were not used for model selection.",
        "",
        f"Total samples: {len(y)}",
        f"Total subjects: {len(unique_subjects)}",
        f"Training samples: {len(train_idx)}",
        f"Testing samples: {len(test_idx)}",
        f"Training subjects: {len(train_subjects)}",
        f"Testing subjects: {len(test_subjects)}",
        f"Shared subjects: {len(overlap)}",
        "",
        f"Selected features: {best['feature_name']}",
        f"Selected algorithm: {best['algorithm_name']}",
        "",
        "INDEPENDENT TEST",
        f"MAE: {test_metrics['mae']:.4f}",
        f"RMSE: {test_metrics['rmse']:.4f}",
        f"Within one level: {test_metrics['within_one_level_percent']:.2f}%",
        "",
        "MEDIAN BASELINE",
        f"MAE: {baseline_metrics['mae']:.4f}",
        f"RMSE: {baseline_metrics['rmse']:.4f}",
        f"Within one level: {baseline_metrics['within_one_level_percent']:.2f}%",
        ""
    ]

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    csv_path = OUTPUT / "au12_independent_predictions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "subject",
            "actual_intensity",
            "predicted_intensity",
            "rounded_prediction",
            "absolute_error"
        ])

        for subject, actual, predicted in zip(
            groups_test, y_test, predictions
        ):
            writer.writerow([
                subject,
                float(actual),
                float(predicted),
                int(np.clip(np.rint(predicted), 0, 5)),
                float(abs(actual - predicted))
            ])

    model_path = OUTPUT / "au12_independent_model.joblib"

    joblib.dump(
        {
            "model": final_model,
            "feature_start": best["start"],
            "feature_end": best["end"],
            "feature_name": best["feature_name"],
            "algorithm_name": best["algorithm_name"],
            "training_subjects": train_subjects.tolist(),
            "test_subjects": test_subjects.tolist()
        },
        model_path
    )

    print("\nRESULTS SAVED")
    print(f"Report: {report_path}")
    print(f"JSON: {json_path}")
    print(f"Predictions: {csv_path}")
    print(f"Model: {model_path}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
