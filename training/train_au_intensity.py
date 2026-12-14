
import zipfile
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import joblib

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "CK+" / "data"

FACS_ZIP = DATA / "FACS_labels.zip"
LANDMARKS_ZIP = DATA / "Landmarks.zip"

OUTPUT = BASE / "ckplus_results" / "au_intensity"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Start with the five best-supported Action Units.
SELECTED_AUS = [17, 4, 12, 9, 5]

RANDOM_STATE = 42


# --------------------------------------------------
# FACIAL LANDMARK FEATURE EXTRACTION
# Same 157-feature method as FaceScan
# --------------------------------------------------

def distance(points, a, b):
    return np.linalg.norm(points[a] - points[b])


def normalize_landmarks(points):
    points = points.astype(float).copy()

    left_eye = points[36:42].mean(axis=0)
    right_eye = points[42:48].mean(axis=0)

    eye_vector = right_eye - left_eye
    eye_distance = np.linalg.norm(eye_vector)

    if eye_distance < 1e-8:
        raise ValueError("Invalid eye distance")

    center = (left_eye + right_eye) / 2
    points -= center

    angle = np.arctan2(eye_vector[1], eye_vector[0])

    rotation = np.array([
        [np.cos(angle), np.sin(angle)],
        [-np.sin(angle), np.cos(angle)]
    ])

    points = points @ rotation.T
    points /= eye_distance

    return points


def extract_features(points):
    p = normalize_landmarks(points)

    coordinates = p.flatten()

    left_eye_width = distance(p, 36, 39)
    right_eye_width = distance(p, 42, 45)

    left_eye_opening = (
        distance(p, 37, 41) + distance(p, 38, 40)
    ) / 2

    right_eye_opening = (
        distance(p, 43, 47) + distance(p, 44, 46)
    ) / 2

    left_brow_eye = np.mean([
        distance(p, 19, 37),
        distance(p, 20, 38),
        distance(p, 21, 39)
    ])

    right_brow_eye = np.mean([
        distance(p, 24, 44),
        distance(p, 23, 43),
        distance(p, 22, 42)
    ])

    inner_brow_distance = distance(p, 21, 22)
    mouth_width = distance(p, 48, 54)

    mouth_opening = (
        distance(p, 62, 66) + distance(p, 63, 65)
    ) / 2

    upper_lip_height = distance(p, 51, 62)
    lower_lip_height = distance(p, 57, 66)

    mouth_corner_height = (p[48, 1] + p[54, 1]) / 2
    mouth_center_height = (p[51, 1] + p[57, 1]) / 2

    nose_width = distance(p, 31, 35)
    nose_length = distance(p, 27, 33)

    face_width = distance(p, 0, 16)
    jaw_width = distance(p, 4, 12)
    face_height = distance(p, 27, 8)

    geometric = np.array([
        left_eye_width,
        right_eye_width,
        left_eye_opening,
        right_eye_opening,
        left_eye_opening / (left_eye_width + 1e-8),
        right_eye_opening / (right_eye_width + 1e-8),
        left_brow_eye,
        right_brow_eye,
        inner_brow_distance,
        mouth_width,
        mouth_opening,
        mouth_opening / (mouth_width + 1e-8),
        upper_lip_height,
        lower_lip_height,
        mouth_corner_height,
        mouth_center_height,
        nose_width,
        nose_length,
        face_width,
        jaw_width,
        face_height
    ])

    return np.concatenate([coordinates, geometric])


# --------------------------------------------------
# LOAD FACS LABELS AND MATCH LANDMARKS
# --------------------------------------------------

def load_dataset():
    samples = defaultdict(lambda: {
        "X": [],
        "y": [],
        "groups": []
    })

    skipped = 0

    with zipfile.ZipFile(FACS_ZIP) as facs_zip, \
         zipfile.ZipFile(LANDMARKS_ZIP) as landmarks_zip:

        landmark_names = set(landmarks_zip.namelist())

        facs_files = [
            name for name in facs_zip.namelist()
            if name.endswith("_facs.txt")
            and "/._" not in name
        ]

        for index, facs_name in enumerate(facs_files, 1):
            parts = Path(facs_name).parts

            if len(parts) < 4:
                skipped += 1
                continue

            subject = parts[1]
            sequence = parts[2]

            stem = Path(facs_name).name.replace(
                "_facs.txt", ""
            )

            landmark_name = (
                f"Landmarks/{subject}/{sequence}/"
                f"{stem}_landmarks.txt"
            )

            if landmark_name not in landmark_names:
                skipped += 1
                continue

            try:
                with facs_zip.open(facs_name) as f:
                    facs_data = np.atleast_2d(
                        np.loadtxt(f)
                    )

                with landmarks_zip.open(landmark_name) as f:
                    points = np.loadtxt(f)

                if points.shape != (68, 2):
                    skipped += 1
                    continue

                features = extract_features(points)

                if features.shape != (157,):
                    skipped += 1
                    continue

                # Only use AUs explicitly listed in the FACS file.
                # Do not assume an unlisted AU has intensity zero.
                for au_value, intensity_value in facs_data[:, :2]:
                    au = int(au_value)
                    intensity = int(intensity_value)

                    if au not in SELECTED_AUS:
                        continue

                    if intensity < 0 or intensity > 5:
                        continue

                    samples[au]["X"].append(features)
                    samples[au]["y"].append(intensity)
                    samples[au]["groups"].append(subject)

            except (ValueError, OSError, IndexError):
                skipped += 1

            if index % 100 == 0:
                print(
                    f"Processed {index}/{len(facs_files)} "
                    "FACS files..."
                )

    print("\nDataset loading completed.")
    print("Skipped sequences:", skipped)

    return samples


# --------------------------------------------------
# TRAIN AND EVALUATE EACH ACTION UNIT
# --------------------------------------------------

def train_models(samples):
    models = {}
    results = {}

    for au in SELECTED_AUS:
        if au not in samples:
            print(f"\nAU {au}: No samples found.")
            continue

        X = np.asarray(samples[au]["X"], dtype=float)
        y = np.asarray(samples[au]["y"], dtype=int)
        groups = np.asarray(samples[au]["groups"])

        unique_groups = np.unique(groups)

        print(f"\n{'=' * 45}")
        print(f"TRAINING AU {au}")
        print(f"{'=' * 45}")

        print("Samples:", len(y))
        print("Subjects:", len(unique_groups))
        print("Intensity distribution:",
              {int(k): int(v) for k, v in
               zip(*np.unique(y, return_counts=True))})

        if len(y) < 30 or len(unique_groups) < 5:
            print("Not enough data. Skipping this AU.")
            continue

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.20,
            random_state=RANDOM_STATE
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups)
        )

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # Convert predictions to the nearest 0-5 level.
        rounded = np.clip(
            np.rint(predictions), 0, 5
        ).astype(int)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        within_one = np.mean(
            np.abs(rounded - y_test) <= 1
        )

        result = {
            "samples": int(len(y)),
            "subjects": int(len(unique_groups)),
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "within_one_level": round(
                float(within_one), 4
            ),
            "true_test_distribution": {
                str(int(k)): int(v)
                for k, v in zip(
                    *np.unique(y_test, return_counts=True)
                )
            }
        }

        results[au] = result

        print("Test samples:", len(test_idx))
        print("MAE:", round(mae, 4))
        print("RMSE:", round(rmse, 4))
        print("Within one intensity level:",
              round(within_one * 100, 2), "%")

        # Refit on all available samples for later use.
        final_model = ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        final_model.fit(X, y)
        models[au] = final_model

    return models, results


# --------------------------------------------------
# SAVE MODELS AND RESULTS
# --------------------------------------------------

def save_results(models, results):
    model_path = OUTPUT / "au_intensity_models.joblib"
    results_path = OUTPUT / "evaluation_results.json"
    report_path = OUTPUT / "evaluation_report.txt"

    bundle = {
        "models": models,
        "action_units": list(models.keys()),
        "feature_count": 157,
        "feature_method": "FaceScan normalized 68-point landmarks",
        "intensity_range": [0, 5],
        "model_type": "ExtraTreesRegressor",
        "evaluation": results
    }

    joblib.dump(bundle, model_path)

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("FACIAL ACTION UNIT INTENSITY EVALUATION\n")
        f.write("=" * 50 + "\n\n")

        f.write("Evaluation method: subject-independent holdout\n")
        f.write("Test size: 20% of subjects\n")
        f.write("Feature count: 157\n\n")

        for au, result in results.items():
            f.write(f"AU {au}\n")
            f.write("-" * 30 + "\n")
            f.write(f"Samples: {result['samples']}\n")
            f.write(f"Subjects: {result['subjects']}\n")
            f.write(f"Test samples: {result['test_samples']}\n")
            f.write(f"MAE: {result['mae']}\n")
            f.write(f"RMSE: {result['rmse']}\n")
            f.write(
                "Within one level: "
                f"{result['within_one_level'] * 100:.2f}%\n\n"
            )

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)
    print("Saved model:", model_path)
    print("Saved results:", results_path)
    print("Saved report:", report_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    if not FACS_ZIP.exists():
        raise FileNotFoundError(FACS_ZIP)

    if not LANDMARKS_ZIP.exists():
        raise FileNotFoundError(LANDMARKS_ZIP)

    samples = load_dataset()
    models, results = train_models(samples)

    if not models:
        raise RuntimeError(
            "No AU models were trained. Check the dataset."
        )

    save_results(models, results)


if __name__ == "__main__":
    main()
