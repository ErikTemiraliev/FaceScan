import zipfile
import json
from pathlib import Path
from collections import defaultdict

import cv2
import mediapipe as mp
import numpy as np
import joblib

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

from train_mediapipe_ckplus import mesh_to_68, extract_features

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "CK+" / "data"

FACS_ZIP = DATA / "FACS_labels.zip"
IMAGE_ROOT = DATA / "cohn-kanade-images"

OUTPUT = BASE / "ckplus_results" / "au_intensity_mediapipe"
OUTPUT.mkdir(parents=True, exist_ok=True)

SELECTED_AUS = [17, 4, 12, 9, 5]
RANDOM_STATE = 42


def load_dataset():
    samples = {
        au: {"X": [], "y": [], "groups": []}
        for au in SELECTED_AUS
    }

    stats = defaultdict(int)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5
    )

    try:
        with zipfile.ZipFile(FACS_ZIP, "r") as facs_zip:
            facs_files = [
                name for name in facs_zip.namelist()
                if name.endswith("_facs.txt") and not Path(name).name.startswith("._")
            ]

            print(f"Found {len(facs_files)} FACS annotation files.")

            for index, facs_path in enumerate(facs_files, start=1):
                parts = Path(facs_path).parts

                try:
                    facs_index = parts.index("FACS")
                    subject = parts[facs_index + 1]
                    sequence = parts[facs_index + 2]
                except (ValueError, IndexError):
                    stats["invalid_paths"] += 1
                    continue

                stem = Path(facs_path).name.replace(
                    "_facs.txt", ""
                )

                image_path = (
                    IMAGE_ROOT / subject / sequence / f"{stem}.png"
                )

                if not image_path.is_file():
                    stats["missing_images"] += 1
                    continue

                try:
                    labels = np.loadtxt(
                        facs_zip.open(facs_path),
                        dtype=float,
                        ndmin=2
                    )
                except Exception:
                    stats["invalid_labels"] += 1
                    continue

                if labels.shape[1] < 2:
                    stats["invalid_labels"] += 1
                    continue

                au_labels = {
                    int(row[0]): float(row[1])
                    for row in labels
                    if int(row[0]) in SELECTED_AUS
                }

                if not au_labels:
                    continue

                image = cv2.imread(str(image_path))

                if image is None:
                    stats["unreadable_images"] += 1
                    continue

                height, width = image.shape[:2]
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                try:
                    result = face_mesh.process(rgb)

                    if not result.multi_face_landmarks:
                        stats["no_face_detected"] += 1
                        continue

                    face = result.multi_face_landmarks[0]
                    points = mesh_to_68(face, width, height)
                    features = extract_features(points)

                except Exception:
                    stats["landmark_errors"] += 1
                    continue

                for au, intensity in au_labels.items():
                    if 0 <= intensity <= 5:
                        samples[au]["X"].append(features)
                        samples[au]["y"].append(intensity)
                        samples[au]["groups"].append(subject)

                stats["processed_images"] += 1

                if index % 100 == 0:
                    print(
                        f"Processed {index}/{len(facs_files)} "
                        f"FACS files..."
                    )

    finally:
        face_mesh.close()

    print("\nDataset loading completed.")
    print("Processing statistics:")

    for name, count in sorted(stats.items()):
        print(f"  {name}: {count}")

    return samples


def train_models(samples):
    feature_types = {
        "Geometric only": (136, 157),
        "Landmark coordinates only": (0, 136),
        "Combined": (0, 157)
    }

    algorithm_factories = {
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

    best_models = {}
    evaluation = {}

    for au in SELECTED_AUS:
        X_full = np.asarray(samples[au]["X"], dtype=np.float64)
        y = np.asarray(samples[au]["y"], dtype=np.float64)
        groups = np.asarray(samples[au]["groups"])

        unique_subjects = len(np.unique(groups))

        print(f"\n{'=' * 55}")
        print(f"AU {au} | Samples: {len(y)}")
        print(f"Subjects: {unique_subjects}")

        if len(y) < 20 or unique_subjects < 5:
            print("Not enough data. Skipping.")
            continue

        cv = GroupKFold(n_splits=5)
        au_results = {}
        best_overall = None

        for feature_name, (start, end) in feature_types.items():
            X = X_full[:, start:end]

            print(
                f"\n--- {feature_name} "
                f"({X.shape[1]} features) ---"
            )

            feature_results = {}

            # Calculate the median baseline separately in each fold.
            baseline_predictions = np.zeros(len(y), dtype=float)

            for train_idx, test_idx in cv.split(X, y, groups):
                baseline_predictions[test_idx] = np.median(
                    y[train_idx]
                )

            baseline_mae = mean_absolute_error(
                y, baseline_predictions
            )

            for algorithm_name, factory in algorithm_factories.items():
                predictions = np.zeros(len(y), dtype=float)

                for fold, (train_idx, test_idx) in enumerate(
                    cv.split(X, y, groups), start=1
                ):
                    model = factory()

                    model.fit(
                        X[train_idx],
                        y[train_idx]
                    )

                    predictions[test_idx] = np.clip(
                        model.predict(X[test_idx]), 0, 5
                    )

                mae = mean_absolute_error(y, predictions)

                rmse = np.sqrt(
                    mean_squared_error(y, predictions)
                )

                rounded = np.clip(
                    np.rint(predictions), 0, 5
                )

                within_one = np.mean(
                    np.abs(rounded - y) <= 1
                ) * 100

                feature_results[algorithm_name] = {
                    "mae": float(mae),
                    "rmse": float(rmse),
                    "within_one_level_percent": float(within_one)
                }

                print(
                    f"{algorithm_name}: "
                    f"MAE={mae:.4f}, "
                    f"RMSE={rmse:.4f}, "
                    f"Within one={within_one:.2f}%"
                )

                if (
                    best_overall is None
                    or mae < best_overall["mae"]
                ):
                    best_overall = {
                        "mae": float(mae),
                        "feature_name": feature_name,
                        "algorithm_name": algorithm_name,
                        "start": start,
                        "end": end,
                        "baseline_mae": float(baseline_mae)
                    }

            au_results[feature_name] = {
                "feature_count": int(X.shape[1]),
                "median_baseline_mae": float(baseline_mae),
                "algorithms": feature_results
            }

            print(
                f"Median baseline MAE: {baseline_mae:.4f}"
            )

        # Refit the selected configuration on all available samples.
        selected_features = X_full[
            :, best_overall["start"]:best_overall["end"]
        ]

        selected_factory = algorithm_factories[
            best_overall["algorithm_name"]
        ]

        final_model = selected_factory()
        final_model.fit(selected_features, y)

        best_models[au] = {
            "model": final_model,
            "feature_start": best_overall["start"],
            "feature_end": best_overall["end"],
            "feature_name": best_overall["feature_name"],
            "algorithm_name": best_overall["algorithm_name"]
        }

        evaluation[str(au)] = {
            "samples": int(len(y)),
            "subjects": int(unique_subjects),
            "test_samples": int(len(y)),
            "cross_validation": "5-fold GroupKFold",
            "feature_comparison": au_results,
            "best_combination": {
                "feature_name": best_overall["feature_name"],
                "algorithm_name": best_overall["algorithm_name"],
                "mae": best_overall["mae"],
                "median_baseline_mae": best_overall["baseline_mae"]
            }
        }

        print("\nBest combination:")
        print(best_overall)

    return best_models, evaluation


def save_results(models, evaluation):
    selected_algorithms = {
        au: result["best_combination"]["algorithm_name"]
        for au, result in evaluation.items()
    }

    selected_features = {
        au: result["best_combination"]["feature_name"]
        for au, result in evaluation.items()
    }

    bundle = {
        "models": models,
        "action_units": list(models.keys()),
        "feature_method": "FaceScan MediaPipe 68-point landmarks",
        "intensity_range": [0, 5],
        "model_type": "Per-AU selected feature and regression algorithm",
        "selected_algorithms": selected_algorithms,
        "selected_features": selected_features,
        "evaluation": evaluation
    }

    model_path = OUTPUT / "au_intensity_models_mediapipe.joblib"
    json_path = OUTPUT / "evaluation_results_mediapipe.json"
    report_path = OUTPUT / "evaluation_report_mediapipe.txt"

    joblib.dump(bundle, model_path)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=4)

    lines = [
        "FaceScan MediaPipe AU Intensity Evaluation",
        "=" * 48,
        "Evaluation: 80/20 subject-level GroupShuffleSplit",
        "Feature approaches: geometric, coordinates, combined",
        ""
    ]

    for au, result in evaluation.items():
        lines.append(f"AU {au}")
        lines.append(f"Samples: {result['samples']}")
        lines.append(f"Subjects: {result['subjects']}")
        lines.append("")
        
        for feature_name, feature_result in result["feature_comparison"].items():
            lines.append(
                f"{feature_name} "
                f"({feature_result['feature_count']} features)"
            )
            lines.append(
                f"Median baseline MAE: "
                f"{feature_result['median_baseline_mae']:.4f}"
            )

            for algorithm, metrics in feature_result["algorithms"].items():
                lines.append(
                    f"{algorithm}: "
                    f"MAE={metrics['mae']:.4f}, "
                    f"RMSE={metrics['rmse']:.4f}, "
                    f"Within one level="
                    f"{metrics['within_one_level_percent']:.2f}%"
                )

            lines.append("")

        best = result["best_combination"]
        lines.append(
            f"Selected: {best['feature_name']} + "
            f"{best['algorithm_name']}"
        )
        lines.append(f"Selected MAE: {best['mae']:.4f}")
        lines.append(
            f"Median baseline MAE: "
            f"{best['median_baseline_mae']:.4f}"
        )
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))

    print("\nRESULTS SAVED")
    print(f"Models: {model_path}")
    print(f"JSON: {json_path}")
    print(f"Report: {report_path}")



def main():
    if not FACS_ZIP.is_file():
        raise FileNotFoundError(FACS_ZIP)

    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(IMAGE_ROOT)

    samples = load_dataset()
    models, evaluation = train_models(samples)

    if not models:
        raise RuntimeError(
            "No AU models were trained. Check the dataset and MediaPipe detection."
        )

    save_results(models, evaluation)


if __name__ == "__main__":
    main()
