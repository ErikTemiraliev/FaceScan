"""
Train FaceScan's CK+ emotion SVM using MediaPipe Face Mesh landmarks.

Run from the FaceScan project folder:
    python train_mediapipe_ckplus.py

This creates:
    ckplus_results/mediapipe_model/facescan_mediapipe_svm.joblib
    ckplus_results/mediapipe_model/training_summary.txt

The model is trained and evaluated with subject-grouped cross-validation.
Its performance must be measured again; the previous 85.63% result belongs
to the different CK+ annotation-landmark feature pipeline.
"""
from pathlib import Path
import json
import cv2
import joblib
import mediapipe as mp
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "CK+" / "data"
OUT = ROOT / "ckplus_results" / "mediapipe_model"
OUT.mkdir(parents=True, exist_ok=True)

EMOTIONS = {
    1: "Anger", 2: "Contempt", 3: "Disgust", 4: "Fear",
    5: "Happiness", 6: "Sadness", 7: "Surprise"
}
LABELS = sorted(EMOTIONS)

# Approximate 68-point layout mapped to MediaPipe Face Mesh vertex indices.
# Both training and FaceScan inference use this exact mapping.
MESH_68 = [
    234,93,132,58,172,136,150,149,176,148,152,377,400,378,379,365,397,
    70,63,105,66,107,336,296,334,293,300,
    168,6,197,195,5,4,1,19,94,
    33,160,158,133,153,144,362,385,387,263,373,380,
    61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88
]
assert len(MESH_68) == 68

def mesh_to_68(face_landmarks, width, height):
    pts = np.array([
        [face_landmarks.landmark[i].x * width,
         face_landmarks.landmark[i].y * height]
        for i in MESH_68
    ], dtype=np.float64)
    if pts.shape != (68, 2) or not np.isfinite(pts).all():
        raise ValueError("Invalid MediaPipe landmark coordinates")
    return pts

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

def distance(points, a, b):
    return np.linalg.norm(points[a] - points[b])

def extract_features(points):
    p = normalize_landmarks(points)
    coordinates = p.flatten()
    left_eye_width = distance(p, 36, 39)
    right_eye_width = distance(p, 42, 45)
    left_eye_opening = (distance(p, 37, 41) + distance(p, 38, 40)) / 2
    right_eye_opening = (distance(p, 43, 47) + distance(p, 44, 46)) / 2
    left_brow_eye = np.mean([
        distance(p, 19, 37), distance(p, 20, 38), distance(p, 21, 39)
    ])
    right_brow_eye = np.mean([
        distance(p, 24, 44), distance(p, 23, 43), distance(p, 22, 42)
    ])
    inner_brow_distance = distance(p, 21, 22)
    mouth_width = distance(p, 48, 54)
    mouth_opening = (distance(p, 62, 66) + distance(p, 63, 65)) / 2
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
        left_eye_width, right_eye_width, left_eye_opening, right_eye_opening,
        left_eye_opening / (left_eye_width + 1e-8),
        right_eye_opening / (right_eye_width + 1e-8),
        left_brow_eye, right_brow_eye, inner_brow_distance,
        mouth_width, mouth_opening, mouth_opening / (mouth_width + 1e-8),
        upper_lip_height, lower_lip_height, mouth_corner_height,
        mouth_center_height, nose_width, nose_length, face_width, jaw_width,
        face_height
    ])
    return np.concatenate([coordinates, geometric])

def locate_image(subject, sequence, stem):
    folder = DATA / "cohn-kanade-images" / subject / sequence
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = folder / (stem + ext)
        if candidate.exists():
            return candidate
    return None

def main():
    if not (DATA / "Emotion").exists():
        raise FileNotFoundError(
            f"Cannot find {DATA / 'Emotion'}. Run this script from your FaceScan project."
        )
    label_files = sorted((DATA / "Emotion").rglob("*_emotion.txt"))
    if not label_files:
        raise FileNotFoundError("No CK+ emotion label files were found.")

    X, y, groups = [], [], []
    skipped = []
    mp_face_mesh = mp.solutions.face_mesh

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5
    ) as detector:
        for index, label_file in enumerate(label_files, 1):
            stem = label_file.stem.replace("_emotion", "")
            subject = label_file.parent.parent.name
            sequence = label_file.parent.name
            try:
                label = int(float(label_file.read_text().strip()))
                if label not in LABELS:
                    continue
                image_path = locate_image(subject, sequence, stem)
                if image_path is None:
                    raise FileNotFoundError(f"Image not found for {stem}")
                image = cv2.imread(str(image_path))
                if image is None:
                    raise ValueError("OpenCV could not read image")
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = detector.process(rgb)
                if not result.multi_face_landmarks:
                    raise ValueError("MediaPipe did not detect a face")
                h, w = image.shape[:2]
                points = mesh_to_68(result.multi_face_landmarks[0], w, h)
                features = extract_features(points)
                if features.shape != (157,):
                    raise ValueError(f"Expected 157 features, got {features.shape}")
                X.append(features)
                y.append(label)
                groups.append(subject)
            except Exception as exc:
                skipped.append(f"{stem}: {exc}")
            if index % 50 == 0:
                print(f"Processed {index}/{len(label_files)} label files...")

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    groups = np.asarray(groups)

    print("\n========== MEDIAPIPE DATASET ==========")
    print("Emotion label files:", len(label_files))
    print("Valid MediaPipe samples:", len(y))
    print("Features per sample:", X.shape[1] if len(X) else 0)
    print("Unique subjects:", len(np.unique(groups)))
    print("Skipped:", len(skipped))
    for label, name in EMOTIONS.items():
        print(f"{label} - {name}: {int(np.sum(y == label))}")

    if len(y) < 100 or len(np.unique(y)) != 7:
        raise RuntimeError(
            "Too few valid samples or one or more emotion classes are missing. "
            "Review the skipped-file list before training."
        )

    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    pipeline = make_pipeline(StandardScaler(), SVC(class_weight="balanced"))
    grid = {
        "svc__kernel": ["rbf"],
        "svc__C": [1, 10, 100, 300],
        "svc__gamma": ["scale", 0.0005, 0.001, 0.005, 0.01]
    }
    search = GridSearchCV(
        pipeline, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True
    )
    search.fit(X, y, groups=groups)

    # Report subject-independent out-of-fold predictions using the selected
    # hyperparameters. Each subject appears in only one test fold.
    predictions = np.full(len(y), -1, dtype=int)
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), 1):
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise RuntimeError("Subject leakage detected")
        fold_model = make_pipeline(
            StandardScaler(),
            SVC(
                kernel=search.best_params_["svc__kernel"],
                C=search.best_params_["svc__C"],
                gamma=search.best_params_["svc__gamma"],
                class_weight="balanced"
            )
        )
        fold_model.fit(X[train_idx], y[train_idx])
        pred = fold_model.predict(X[test_idx])
        predictions[test_idx] = pred
        fold_rows.append({
            "fold": fold,
            "accuracy": float(accuracy_score(y[test_idx], pred)),
            "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0))
        })

    accuracy = float(accuracy_score(y, predictions))
    macro_f1 = float(f1_score(y, predictions, average="macro", zero_division=0))
    report = classification_report(
        y, predictions, labels=LABELS,
        target_names=[EMOTIONS[k] for k in LABELS],
        zero_division=0
    )
    precision, recall, class_f1, support = precision_recall_fscore_support(
        y, predictions, labels=LABELS, zero_division=0
    )
    per_class = [
        {"emotion": EMOTIONS[k], "precision": float(precision[i]),
         "recall": float(recall[i]), "f1": float(class_f1[i]),
         "support": int(support[i])}
        for i, k in enumerate(LABELS)
    ]
    confusion = confusion_matrix(y, predictions, labels=LABELS).tolist()

    bundle = {
        "model": search.best_estimator_,
        "emotion_labels": EMOTIONS,
        "feature_method": "mediapipe_facemesh_mapped_68_157_features",
        "feature_count": 157,
        "landmark_count": 68,
        "mesh_68_indices": MESH_68,
        "best_params": search.best_params_,
        "grouped_search_macro_f1": float(search.best_score_),
        "grouped_oof_accuracy": accuracy,
        "grouped_oof_macro_f1": macro_f1
    }
    model_path = OUT / "facescan_mediapipe_svm.joblib"
    joblib.dump(bundle, model_path)

    summary = {
        "label_files": len(label_files),
        "valid_samples": len(y),
        "feature_count": int(X.shape[1]),
        "subjects": int(len(np.unique(groups))),
        "class_counts": {EMOTIONS[k]: int(np.sum(y == k)) for k in LABELS},
        "skipped_count": len(skipped),
        "skipped_examples": skipped[:50],
        "best_params": search.best_params_,
        "grouped_search_macro_f1": float(search.best_score_),
        "grouped_oof_accuracy": accuracy,
        "grouped_oof_macro_f1": macro_f1,
        "fold_scores": fold_rows,
        "classification_report": report,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "emotion_order": [EMOTIONS[k] for k in LABELS]
    }
    (OUT / "training_summary.json").write_text(json.dumps(summary, indent=2))
    text_summary = [
        "FACESCAN MEDIAPIPE CK+ TRAINING",
        f"Label files: {len(label_files)}",
        f"Valid samples: {len(y)}",
        f"Subjects: {len(np.unique(groups))}",
        f"Skipped files: {len(skipped)}",
        f"Best parameters: {search.best_params_}",
        f"Grouped search macro F1: {search.best_score_:.4f}",
        f"Grouped out-of-fold accuracy: {accuracy:.4f}",
        f"Grouped out-of-fold macro F1: {macro_f1:.4f}",
        "",
        "CLASSIFICATION REPORT",
        report,
        "",
        "NOTE: This result is not directly comparable to the old 85.63% result,",
        "because the landmark detector and feature source have changed."
    ]
    (OUT / "training_summary.txt").write_text("\n".join(text_summary))
    np.savez(OUT / "grouped_oof_predictions.npz", y_true=y, y_pred=predictions, subjects=groups)

    print("\n========== TRAINING COMPLETE ==========")
    print("Best parameters:", search.best_params_)
    print(f"Grouped search macro F1: {search.best_score_:.4f}")
    print(f"Grouped OOF accuracy: {accuracy:.4f}")
    print(f"Grouped OOF macro F1: {macro_f1:.4f}")
    print("Model:", model_path)
    print("Summary:", OUT / "training_summary.txt")
    if skipped:
        print("\nFirst skipped samples:")
        for item in skipped[:15]:
            print(" -", item)

if __name__ == "__main__":
    main()
