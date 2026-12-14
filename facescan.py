"""
FaceScan complete image-processing demo.
Install in the facescan environment: pip install flask opencv-contrib-python mediapipe==0.10.21 numpy scikit-learn joblib
Run: python facescan_complete.py
Open: http://127.0.0.1:5000

Expression labels are geometry-based educational estimates, not validated
emotion measurements. The usage counter counts image analyses, not LLM tokens.
"""
from flask import Flask, request, jsonify, render_template_string, Response
from pathlib import Path
from datetime import datetime
import base64, json
import cv2
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix

app = Flask(__name__)
# Embedded FaceScan snow-leopard logo (the app is now a single self-contained file).
_LOGO_B64 = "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"

@app.route("/facescan-logo.webp")
def facescan_logo():
    return Response(base64.b64decode(_LOGO_B64), mimetype="image/webp",
                    headers={"Cache-Control": "public, max-age=86400"})
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
USAGE_FILE = Path(__file__).with_name("facescan_usage.json")
LIMIT = 100

# Keep inference feature extraction identical to CK+ training.
from training.train_mediapipe_ckplus import MESH_68, mesh_to_68, extract_features

MODEL_FILE = Path(__file__).parent / "ckplus_results" / "mediapipe_model" / "facescan_mediapipe_svm.joblib"
classifier_bundle = None
classifier_error = None
try:
    classifier_bundle = joblib.load(MODEL_FILE)
    if classifier_bundle.get("feature_count") != 157:
        raise ValueError("The loaded model does not use the expected 157 features.")
except Exception as error:
    classifier_error = str(error)
# Experimental AU12 intensity model
AU_MODEL_FILE = (
    Path(__file__).parent
    / "ckplus_results"
    / "au_intensity_mediapipe"
    / "au_intensity_models_mediapipe.joblib"
)

au12_model = None
au12_error = None

try:
    au_bundle = joblib.load(AU_MODEL_FILE)
    au12_model = au_bundle["models"][12]

    if au12_model["feature_start"] != 136 or au12_model["feature_end"] != 157:
        raise ValueError("Unexpected AU12 feature configuration.")

except Exception as error:
    au12_error = str(error)
face_mesh = None
face_mesh_error = None
try:
    import mediapipe as mp
    # FaceScan uses the Solutions Face Mesh API from MediaPipe 0.10.x.
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        raise RuntimeError(
            "This MediaPipe installation does not expose mp.solutions.face_mesh. "
            "Install mediapipe==0.10.21 in the same Python environment used to run FaceScan."
        )
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=5, refine_landmarks=False,
        min_detection_confidence=0.5
    )
except Exception as error:
    face_mesh = None
    face_mesh_error = f"{type(error).__name__}: {error}"
    if classifier_error is None:
        classifier_error = f"MediaPipe initialization failed: {face_mesh_error}"

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def get_usage():
    try:
        data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        return {"total": max(0, int(data.get("total", 0))),
                "recent": data.get("recent", [])[:10]}
    except Exception:
        return {"total": 0, "recent": []}


def save_usage(data):
    USAGE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                          encoding="utf-8")


def encode_image(image):
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("Could not encode processed image")
    return base64.b64encode(buffer).decode("utf-8")


def fit_preview(image, max_side=900):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (int(w*scale), int(h*scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    equalized = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0)
    mean_filtered = cv2.blur(equalized, (5, 5))
    median_filtered = cv2.medianBlur(equalized, 5)
    return {
        "original": encode_image(image),
        "grayscale": encode_image(gray),
        "equalized": encode_image(equalized),
        "blurred": encode_image(blurred),
        "mean": encode_image(mean_filtered),
        "median": encode_image(median_filtered)
    }, blurred


def spatial_enhancement(gray):
    # Unsharp-mask enhancement.
    soft = cv2.GaussianBlur(gray, (0, 0), 1.2)
    sharpened = cv2.addWeighted(gray, 1.6, soft, -0.6, 0)

    # Sobel edge detection in horizontal, vertical, and combined directions.
    sobel_x_raw = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y_raw = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_x = cv2.convertScaleAbs(sobel_x_raw)
    sobel_y = cv2.convertScaleAbs(sobel_y_raw)
    sobel_magnitude = cv2.magnitude(sobel_x_raw, sobel_y_raw)
    sobel_combined = cv2.normalize(
        sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Canny and Laplacian edge maps.
    edges = cv2.Canny(gray, 70, 150)
    laplacian_raw = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    laplacian_edges = cv2.convertScaleAbs(laplacian_raw)

    # Sharpen by subtracting the signed Laplacian response.
    laplacian_sharpened = np.clip(
        gray.astype(np.float32) - laplacian_raw, 0, 255
    ).astype(np.uint8)

    return {
        "sharpened": encode_image(sharpened),
        "edges": encode_image(edges),
        "sobel_x": encode_image(sobel_x),
        "sobel_y": encode_image(sobel_y),
        "sobel_combined": encode_image(sobel_combined),
        "laplacian_edges": encode_image(laplacian_edges),
        "laplacian_sharpened": encode_image(laplacian_sharpened)
    }


def frequency_analysis(gray):
    src = gray.astype(np.float32)
    rows, cols = src.shape
    dft = cv2.dft(src, flags=cv2.DFT_COMPLEX_OUTPUT)
    shifted = np.fft.fftshift(dft, axes=(0, 1))
    mag = cv2.magnitude(shifted[:, :, 0], shifted[:, :, 1])
    mag = cv2.normalize(20*np.log(mag+1), None, 0, 255,
                        cv2.NORM_MINMAX).astype(np.uint8)

    cy, cx = rows//2, cols//2
    radius = max(8, min(rows, cols)//8)
    yy, xx = np.ogrid[:rows, :cols]
    mask = (np.sqrt((yy-cy)**2 + (xx-cx)**2) <= radius).astype(np.float32)
    low_shift = shifted * mask[:, :, None]
    high_shift = shifted * (1-mask[:, :, None])

    low = cv2.idft(np.fft.ifftshift(low_shift, axes=(0, 1)))
    high = cv2.idft(np.fft.ifftshift(high_shift, axes=(0, 1)))
    low = cv2.magnitude(low[:, :, 0], low[:, :, 1])
    high = cv2.magnitude(high[:, :, 0], high[:, :, 1])
    low = cv2.normalize(low, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    high = cv2.normalize(high, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return {"spectrum": encode_image(mag), "lowpass": encode_image(low),
            "highpass": encode_image(high)}


def align_face(image, points, box):
    left = np.mean(np.array([points[i] for i in [33, 133, 159, 145]],
                            dtype=np.float32), axis=0)
    right = np.mean(np.array([points[i] for i in [362, 263, 386, 374]],
                             dtype=np.float32), axis=0)
    dx, dy = right[0]-left[0], right[1]-left[1]
    angle = np.degrees(np.arctan2(dy, dx))
    center = tuple(((left+right)/2).tolist())
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
    x, y, fw, fh = box
    crop = rotated[max(0,y):min(h,y+fh), max(0,x):min(w,x+fw)]
    return crop if crop.size else rotated


def expression_estimate(points, box):
    x, y, w, h = box
    mouth_open = np.linalg.norm(np.array(points[13])-np.array(points[14])) / max(1,h)
    mouth_width = np.linalg.norm(np.array(points[61])-np.array(points[291])) / max(1,w)
    curve = ((points[61][1]+points[291][1])/2 -
             (points[13][1]+points[14][1])/2) / max(1,h)
    if mouth_open > 0.045:
        label, intensity = "Surprise-like", min(100, int(mouth_open*1000))
    elif curve < -0.008 and mouth_width > 0.28:
        label = "Happy-like"
        intensity = min(100, int(max(0, mouth_width-0.28)*300))
    else:
        label, intensity = "Neutral-like", min(25, int(mouth_open*300))
    score = min(90, max(50, 55+intensity//4))
    measurements = {
        "Mouth opening ratio": round(float(mouth_open), 3),
        "Mouth width ratio": round(float(mouth_width), 3),
        "Mouth curve ratio": round(float(curve), 3)
    }
    return label, intensity, score, measurements


def model_breakdown(model, features, label_map):
    """Return relative class scores from SVM margins, never probabilities."""
    ids = list(getattr(model, "classes_", []))
    if not ids:
        return []
    margins = np.asarray(model.decision_function(features.reshape(1, -1))).reshape(-1)
    if len(margins) != len(ids):
        return []
    # Softmax is used only to make a readable relative-score display.
    # These are NOT calibrated probabilities or confidence estimates.
    margins = margins - np.max(margins)
    weights = np.exp(np.clip(margins, -30, 30))
    scores = weights / max(float(weights.sum()), 1e-12) * 100
    return sorted([
        {"emotion": label_map.get(int(class_id), str(class_id)),
         "score": round(float(score), 1)}
        for class_id, score in zip(ids, scores)
    ], key=lambda row: row["score"], reverse=True)


def geometric_measurements(points):
    """Readable ratios from the same mapped 68-point landmark layout."""
    p = np.asarray(points, dtype=float)
    def d(a, b): return float(np.linalg.norm(p[a] - p[b]))
    eye_span = max(d(36, 45), 1e-8)
    mouth_width = d(48, 54)
    return {
        "Eye spacing (px)": round(eye_span, 1),
        "Mouth width (px)": round(mouth_width, 1),
        "Mouth opening (px)": round((d(62, 66) + d(63, 65)) / 2, 1),
        "Mouth opening / width": round(((d(62, 66) + d(63, 65)) / 2) / max(mouth_width, 1e-8), 3),
        "Left eye opening (px)": round((d(37, 41) + d(38, 40)) / 2, 1),
        "Right eye opening (px)": round((d(43, 47) + d(44, 46)) / 2, 1),
        "Eyebrow spacing (px)": round(d(21, 22), 1),
    }


def analyze_image(image):
    """Detect faces and classify the largest face with the trained CK+ SVM."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    haar_faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(50, 50))
    annotated = image.copy()
    aligned = None
    label = "Unavailable"
    measurements = {}
    breakdown = []
    au12_intensity = None
    count = len(haar_faces)
    note = ""

    if face_mesh is None:
        note = (
            "MediaPipe Face Mesh could not start: "
            f"{face_mesh_error or 'unknown import/initialization error'}. "
            "Activate the facescan environment and install mediapipe==0.10.21."
        )
        if au12_model is None:
            note += f" AU12 model could not load: {au12_error or 'unknown model error'}."
    else:
        result = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        detected = result.multi_face_landmarks or []
        count = len(detected)

        if not detected:
            note = "No face landmarks were detected. Use a clear, front-facing photo."
        else:
            ih, iw = image.shape[:2]
            face_results = []
            for face in detected:
                # Full mesh is retained for drawing and face alignment.
                points = [(int(v.x * iw), int(v.y * ih)) for v in face.landmark]
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                x0, x1 = max(0, min(xs)), min(iw - 1, max(xs))
                y0, y1 = max(0, min(ys)), min(ih - 1, max(ys))
                box = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
                area = box[2] * box[3]

                # This exact 68-point mapping and feature function are shared
                # with train_mediapipe_ckplus.py.
                points_68 = mesh_to_68(face, iw, ih)
                features = extract_features(points_68)

                # AU12 is a smile-related facial action unit, not overall
                # emotional intensity. The model was trained on CK+ FACS labels.
                au12_intensity = None
                if au12_model is not None:
                    try:
                        feature_start = int(au12_model["feature_start"])
                        feature_end = int(au12_model["feature_end"])
                        au12_input = features.reshape(1, -1)[:, feature_start:feature_end]
                        prediction_value = au12_model["model"].predict(au12_input)[0]
                        au12_intensity = float(np.clip(prediction_value, 0.0, 5.0))
                    except Exception as error:
                        app.logger.warning("AU12 prediction failed: %s", error)

                breakdown = []
                if classifier_bundle is None:
                    prediction = "Model unavailable"
                else:
                    model = classifier_bundle["model"]
                    class_id = int(model.predict(features.reshape(1, -1))[0])
                    prediction = classifier_bundle["emotion_labels"].get(class_id, str(class_id))
                    breakdown = model_breakdown(model, features, classifier_bundle["emotion_labels"])
                geom = geometric_measurements(points_68)
                face_results.append((area, prediction, points, box, breakdown, geom,
                                     au12_intensity))

            # Draw all detected faces; report the prediction for the largest.
            for _, prediction, points, box, _, _, _ in face_results:
                x, y, w, h = box
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (220, 130, 35), 2)
                for point in points[::5]:
                    cv2.circle(annotated, point, 2, (40, 190, 255), -1)
                cv2.putText(annotated, prediction, (x, max(25, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 130, 35), 2)

            largest = max(face_results, key=lambda item: item[0])
            label = largest[1]
            breakdown = largest[4]
            measurements = largest[5]
            au12_intensity = largest[6]
            aligned = align_face(image, largest[2], largest[3])
            if classifier_bundle is None:
                note = f"Classifier model could not be loaded: {classifier_error or 'unknown error'}"
            else:
                note = (
                    "Emotion prediction using a trained CK+ SVM model. "
                    "Results are estimates for demonstration purposes."
                )
            if au12_model is None:
                note += f" AU12 model unavailable: {au12_error or 'unknown error'}."
            else:
                note += " AU12 estimates smile-related muscle activation (0–5), not overall emotion intensity."

    return {
        "annotated": encode_image(annotated),
        "aligned": encode_image(aligned) if aligned is not None else None,
        "faces": int(count),
        "emotion": label,
        "intensity": round(au12_intensity, 1) if au12_intensity is not None else None,
        "intensity_label": "AU12 intensity (0–5)",
        "display_score": None,
        "measurements": measurements,
        "breakdown": breakdown,
        "note": note
    }


PAGE = r"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>FaceScan - 图像处理实验室</title>
<style>
:root{--bg:#f3f6fb;--card:#fff;--ink:#172b4d;--muted:#718096;--line:#e4eaf3;--soft:#edf4ff;--blue:#2878e5}
body.dark{--bg:#0d1728;--card:#14233a;--ink:#edf4ff;--muted:#9aabc2;--line:#263954;--soft:#1b3558}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px Arial,sans-serif}
html{scroll-behavior:smooth;scroll-padding-top:90px}header{min-height:68px;background:var(--card);border-bottom:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;padding:12px 4%;position:sticky;top:0}
.brand{font-size:22px;font-weight:850;color:var(--blue)}.brand-button{border:0;background:transparent;padding:8px 0;font-size:23px}.brand-button:hover{background:var(--soft)}button,select{font:inherit;border:1px solid var(--line);border-radius:10px;padding:10px 13px;background:var(--card);color:var(--ink);cursor:pointer}
.wrap{max-width:1450px;margin:26px auto;padding:0 22px;display:grid;grid-template-columns:175px minmax(0,1fr) 240px;gap:18px}
.card,.side{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:19px;margin-bottom:16px;box-shadow:0 8px 25px #18365d0a}
.side{height:max-content;color:var(--muted);font-weight:bold;position:sticky;top:88px;align-self:start}.side-heading{font-size:12px;letter-spacing:.08em;color:var(--muted);padding:4px 12px 9px}.project-heading{margin-top:20px;border-top:1px solid var(--line);padding-top:18px}.nav{display:block;width:100%;text-align:left;padding:13px 14px;margin:5px 0;border:1px solid transparent;border-radius:10px;background:transparent;color:var(--muted);font-weight:700;cursor:pointer;transition:background .18s,border-color .18s,color .18s,transform .18s}.nav:hover{background:var(--soft);border-color:#b9d2f3;color:var(--blue);transform:translateX(2px)}.nav.active{background:var(--soft);border-color:#b9d2f3;color:var(--blue);box-shadow:inset 3px 0 0 var(--blue)}.nav:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #78adf5;outline-offset:2px}
.hero{background:linear-gradient(115deg,#102746,#174b89 68%,#2878e5);color:white;border-radius:18px;padding:25px;margin-bottom:17px}
.hero h1{margin:8px 0}.hero p{color:#d9e8ff;line-height:1.5;margin:0}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:17px}.stat{background:var(--card);border:1px solid var(--line);border-radius:13px;padding:14px}.stat small{color:var(--muted)}.stat strong{display:block;font-size:24px;margin-top:7px}
h2{font-size:17px;margin:0 0 7px}.muted,.note{color:var(--muted);font-size:13px;line-height:1.5}
.drop{margin-top:14px;border:2px dashed #a9c2e6;border-radius:16px;background:var(--soft);padding:28px 20px;text-align:center}.file-picker{display:inline-flex;align-items:center;gap:9px;background:var(--card);border:1px solid #b9cce5;border-radius:10px;padding:11px 16px;color:var(--ink);font-weight:700;cursor:pointer;box-shadow:0 2px 8px #18365d0d;transition:.18s}.file-picker:hover{border-color:var(--blue);color:var(--blue);transform:translateY(-1px)}.file-picker input{position:absolute;width:1px;height:1px;opacity:0;pointer-events:none}.file-name{display:inline-block;margin:10px 0 0 8px;color:var(--muted);font-size:13px;max-width:100%;overflow-wrap:anywhere}.primary{background:var(--blue);color:white;border:0;margin-top:12px;font-weight:800;padding:12px 20px;box-shadow:0 5px 14px #2878e544}.primary:hover{background:#1764c9;transform:translateY(-1px)}button:hover{border-color:var(--blue)}button:active{transform:translateY(1px)}
.status{min-height:20px;color:var(--muted);font-size:13px;margin-top:9px}
.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:13px}
.tile{min-width:0;background:var(--bg);border:1px solid var(--line);border-radius:11px;padding:9px}.tile b{font-size:13px;display:block;margin-bottom:7px}.tile img{width:100%;height:205px;object-fit:contain;background:#101827;border-radius:8px}.tile small{display:block;color:var(--muted);margin-top:6px}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:13px}.metric{padding:12px;background:var(--bg);border:1px solid var(--line);border-radius:10px}.metric small{color:var(--muted)}.metric b{display:block;margin-top:6px;font-size:18px;overflow-wrap:anywhere}
.bar{height:8px;background:var(--line);border-radius:20px;overflow:hidden;margin:9px 0}.bar span{display:block;height:100%;background:linear-gradient(90deg,#2878e5,#58a2ff);width:0}
.row{display:flex;justify-content:space-between;gap:8px;font-size:12px}.history div{padding:8px 0;border-bottom:1px solid var(--line);font-size:12px;color:var(--muted)}
@media(max-width:1050px){.wrap{grid-template-columns:150px minmax(0,1fr)}.right{grid-column:2}}
@media(max-width:700px){.wrap{display:block;padding:0 12px}.left{display:none}.gallery{grid-template-columns:1fr}.right{margin-top:15px}.tile img{height:230px}}

/* FaceScan product-style analysis workspace */
.feature-card{position:relative;padding:25px 26px 26px;border-radius:20px;margin-bottom:20px;overflow:hidden;scroll-margin-top:92px;transition:border-color .2s,box-shadow .2s}
.feature-card:hover{border-color:#c8d8ee;box-shadow:0 14px 36px #18365d12}
.feature-card h2{font-size:20px;letter-spacing:-.025em;margin:0 0 8px;line-height:1.35}
.feature-card>.muted{font-size:14px;max-width:760px;margin:0;line-height:1.65}
.section-kicker{display:flex;align-items:center;gap:8px;margin-bottom:10px;color:var(--blue);font-size:10px;font-weight:800;letter-spacing:.14em;text-transform:uppercase}
.section-kicker:before{content:"";width:19px;height:2px;border-radius:4px;background:var(--blue)}
.feature-card .gallery{margin-top:20px;gap:15px}
.empty-gallery{display:block}
.empty-state{min-height:150px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:24px 18px;border:1px dashed #c9d7e9;border-radius:15px;background:linear-gradient(145deg,var(--soft),var(--card));}
.empty-icon{width:42px;height:42px;display:grid;place-items:center;border-radius:13px;background:var(--card);border:1px solid var(--line);color:var(--blue);font-size:22px;margin-bottom:12px;box-shadow:0 5px 16px #18365d0c}
.empty-state b{font-size:14px;color:var(--ink);font-weight:750}
.empty-state p{margin:6px 0 0;color:var(--muted);font-size:12px;line-height:1.6;max-width:380px}
.tile{padding:11px;border-radius:14px;background:var(--card);box-shadow:0 4px 14px #18365d08}
.tile b{font-size:12px;font-weight:750;color:var(--ink);padding:2px 2px 4px}
.tile img{height:220px;border-radius:10px}
.metrics{gap:12px;margin:20px 0 15px}
.metric{padding:16px;border-radius:14px;background:linear-gradient(145deg,var(--soft),var(--card));}
.metric small{font-size:11px;font-weight:700;letter-spacing:.02em}
.metric b{font-size:21px;margin-top:9px}
#details{padding:12px 14px;border-radius:12px;background:var(--soft);border:1px solid var(--line);margin:14px 0;font-size:12px}
#measurements{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:12px 0}
#measurements>div{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:12px;overflow-wrap:anywhere}
#expression-section .row{align-items:center;font-size:13px;margin-top:14px}
#expression-section .bar{height:10px}
#expression-section .gallery{margin-top:14px}
@media(max-width:700px){
 .feature-card{padding:20px 17px;border-radius:16px}
 .feature-card h2{font-size:18px}
 .metrics{grid-template-columns:1fr;gap:8px}
 .metric{display:flex;align-items:center;justify-content:space-between;gap:10px}
 .metric b{margin:0}
 #measurements{grid-template-columns:1fr}
 .tile img{height:230px}
}

/* Compact FaceScan language selector */
.header-actions{display:flex;align-items:center;gap:10px}
.language-picker{position:relative;z-index:1001}
.language-trigger{display:flex;align-items:center;gap:9px;min-width:142px;justify-content:space-between;padding:9px 12px;border:1px solid var(--line);border-radius:12px;background:var(--card);color:var(--ink);font-size:13px;font-weight:700;box-shadow:0 3px 12px #18365d0a;transition:border-color .18s,box-shadow .18s,transform .18s}
.language-trigger:hover,.language-trigger[aria-expanded="true"]{border-color:var(--blue);box-shadow:0 5px 16px #286ac21a}
.language-globe{color:var(--blue);font-size:18px;line-height:1}
.language-chevron{color:var(--muted);font-size:16px;transition:transform .18s}
.language-trigger[aria-expanded="true"] .language-chevron{transform:rotate(180deg)}
.language-menu{position:absolute;right:0;top:calc(100% + 9px);width:218px;padding:7px;background:var(--card);border:1px solid var(--line);border-radius:15px;box-shadow:0 16px 40px #10274624;opacity:0;visibility:hidden;transform:translateY(-6px) scale(.98);transform-origin:top right;transition:opacity .16s,transform .16s,visibility .16s}
.language-picker.open .language-menu{opacity:1;visibility:visible;transform:translateY(0) scale(1)}
.language-option{width:100%;display:grid;grid-template-columns:1fr auto;grid-template-rows:auto auto;gap:3px 8px;padding:10px 11px;text-align:left;border:0;border-radius:10px;background:transparent;color:var(--ink);font-size:13px}
.language-option:hover{background:var(--soft);border:0}
.language-option.selected{background:color-mix(in srgb,var(--blue) 10%,var(--card));color:var(--blue)}
.language-name{font-weight:750}
.language-native{grid-column:1;color:var(--muted);font-size:11px;font-weight:400}
.language-check{grid-column:2;grid-row:1 / span 2;align-self:center;color:var(--blue);font-size:16px;opacity:0}
.language-option.selected .language-check{opacity:1}
.theme-toggle{width:40px;height:40px;padding:0;display:grid;place-items:center;border-radius:12px}
@media(max-width:520px){.language-trigger{min-width:118px;padding:8px 10px}.language-menu{width:195px}.brand-button{font-size:20px}}


.brand-button{display:inline-flex;align-items:center;gap:11px}
.brand-button .brand-logo{width:42px;height:42px;object-fit:cover;border-radius:12px;box-shadow:0 3px 12px #10274622}
.brand-button span{letter-spacing:-.035em}
@media(max-width:520px){.brand-button .brand-logo{width:36px;height:36px}}


/* Refined sidebar navigation */
.wrap{grid-template-columns:220px minmax(0,1fr) 240px;gap:20px}
.side.left{padding:18px 14px;min-width:0}
.side-heading{padding:5px 12px 12px;font-size:11px;letter-spacing:.12em}
.side .nav{display:flex;align-items:center;min-height:48px;width:100%;margin:5px 0;padding:12px 13px;gap:0;border:1px solid transparent;border-radius:12px;text-align:left;white-space:normal;line-height:1.35;font-size:14px;font-weight:680;color:var(--muted);background:transparent;box-shadow:none;transform:none}
.side .nav span{display:block;min-width:0}
.side .nav:hover{background:var(--soft);border-color:#d6e4f6;color:var(--blue);transform:translateX(2px)}
.side .nav.active{background:#edf4ff;border-color:#c8dcf7;color:#2878d7;box-shadow:inset 3px 0 0 #2878d7}
body.dark .side .nav.active{background:#172d4b;border-color:#294b76;color:#8dbbff}
.side .project-heading{display:block;margin:17px 0 7px;padding:17px 12px 8px;border:0;border-top:1px solid var(--line);border-radius:0;color:var(--muted);font-size:11px;letter-spacing:.12em;cursor:default}
.side .project-heading:hover{background:transparent;border-color:var(--line);color:var(--muted);transform:none}
.side .nav:focus-visible{outline:2px solid #78adf5;outline-offset:2px}
#home-section,#expression-section,#preprocess-section,#usage-section{scroll-margin-top:94px}
@media(max-width:1050px){.wrap{grid-template-columns:195px minmax(0,1fr)}.right{grid-column:2}}
@media(max-width:700px){.wrap{grid-template-columns:1fr}.side.left{position:relative;top:auto;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px}.side-heading,.project-heading{grid-column:1/-1}.side .nav{margin:0}.right{grid-column:1}}


/* Dropdown layering fix: keep the language menu above page columns and cards */
header{position:sticky;top:0;z-index:3000;overflow:visible}
.header-actions{position:relative;z-index:3001;overflow:visible}
.language-picker{position:relative;z-index:3002;isolation:isolate}
.language-menu{z-index:3003;max-height:min(70vh,340px);overflow-y:auto;overscroll-behavior:contain}
.language-picker.open{z-index:3004}
.wrap,.side,main,.right{overflow:visible}

</style><link rel="icon" type="image/webp" href="/facescan-logo.webp"></head><body>
<header><button class="brand brand-button" aria-label="FaceScan home" onclick="window.scrollTo({top:0,behavior:'smooth'})"><img class="brand-logo" src="/facescan-logo.webp" alt="FaceScan snow leopard FS logo"><span>FaceScan</span></button><div class="header-actions">
<div class="language-picker" id="languagePicker">
<button class="language-trigger" id="languageTrigger" type="button" aria-haspopup="listbox" aria-expanded="false" onclick="toggleLanguageMenu()">
<span class="language-globe">◎</span><span id="languageCurrent">中文</span><span class="language-chevron">⌄</span>
</button>
<div class="language-menu" id="languageMenu" role="listbox" aria-label="Select language">
<button class="language-option selected" type="button" role="option" aria-selected="true" data-lang="zh" onclick="chooseLanguage('zh')"><span class="language-name">中文</span><span class="language-native">简体中文</span><span class="language-check">✓</span></button>
<button class="language-option" type="button" role="option" aria-selected="false" data-lang="en" onclick="chooseLanguage('en')"><span class="language-name">English</span><span class="language-native">English</span><span class="language-check">✓</span></button>
<button class="language-option" type="button" role="option" aria-selected="false" data-lang="ru" onclick="chooseLanguage('ru')"><span class="language-name">Русский</span><span class="language-native">Русский</span><span class="language-check">✓</span></button>
</div>
</div>
<button class="theme-toggle" aria-label="Toggle dark mode" onclick="document.body.classList.toggle('dark');this.textContent=document.body.classList.contains('dark')?'☀':'☾'">☾</button>
</div></header>
<div class="wrap">
<aside class="side left" aria-label="Main navigation">
<div class="side-heading" data-i18n="menu">菜单</div>
<button class="nav active" data-target="usage-section" onclick="navigateTo('usage-section',this)"> <span data-i18n="usage">使用概览</span></button>
<button class="nav" data-target="preprocess-section" onclick="navigateTo('preprocess-section',this)"> <span data-i18n="processing">图像处理</span></button>
<button class="nav" data-target="expression-section" onclick="navigateTo('expression-section',this)"> <span data-i18n="lab">表情分析</span></button>
<button class="nav" data-target="evaluation-section" data-i18n="evaluationNav" onclick="navigateTo('evaluation-section',this)">模型评估</button>

</aside>
<main>
<section class="hero" id="home-section"><h1 data-i18n="title">FaceScan</h1><p data-i18n="subtitle">探索数字图像处理与面部表情估计。</p></section>
<section class="stats"><div class="stat"><small data-i18n="totalAnalyses">分析总数</small><strong id="total">0</strong></div><div class="stat"><small data-i18n="creditsRemaining">剩余额度</small><strong id="remaining">100</strong></div><div class="stat"><small data-i18n="demoLimit">体验上限</small><strong>100</strong></div></section>
<section class="card" id="upload-section"><h2 data-i18n="uploadTitle">上传图像</h2><p class="muted" data-i18n="uploadHint">选择 JPG 或 PNG 图片。所有处理均在本地运行。</p>
<div class="drop" id="drop"><div style="font-size:32px;color:var(--blue)">⇧</div><h3 data-i18n="dropTitle">将图片拖放到此处</h3><p class="muted" data-i18n="fileTypes">JPG / PNG · 最大 12 MB</p><label class="file-picker">▧ <span data-i18n="chooseFile">选择图片</span><input id="file" type="file" accept="image/png,image/jpeg"></label><span class="file-name" id="fileName" data-i18n="noFile">尚未选择文件</span><br><button class="primary" onclick="analyze()" data-i18n="processImage">处理图像 →</button></div><div class="status" id="status"></div></section>
<section class="card feature-card" id="preprocess-section"><div class="section-kicker">01 / 05</div><h2 data-i18n="preprocessTitle">1. 图像预处理</h2><p class="muted" data-i18n="preprocessHint">原始图像、灰度转换、直方图均衡化和高斯模糊。</p><div class="gallery empty-gallery" id="previews"><div class="empty-state"><span class="empty-icon">▧</span><b data-i18n="emptyUploadTitle">等待上传图像</b><p data-i18n="emptyUploadText">上传图片后，这里将显示预处理结果。</p></div></div><h3 data-i18n="filterCompareTitle">滤波方法对比</h3><p class="muted" data-i18n="filterCompareHint">并排比较原始图像、高斯、均值和中值滤波。</p><div class="gallery empty-gallery" id="filterComparisonGallery"><div class="empty-state" data-i18n="emptyCompareText">处理图像后显示滤波对比。</div></div></section>
<section class="card feature-card" id="alignment-section"><div class="section-kicker">02 / 05</div><h2 data-i18n="alignmentTitle">2. 人脸对齐</h2><p class="muted" data-i18n="alignmentHint">使用眼部关键点旋转人脸，使双眼大致保持水平。</p><div class="gallery empty-gallery" id="alignmentGallery"><div class="empty-state"><span class="empty-icon">◎</span><b data-i18n="emptyAlignTitle">等待人脸检测</b><p data-i18n="emptyAlignText">检测到人脸关键点后，将在此显示对齐结果。</p></div></div></section>
<section class="card feature-card" id="spatial-section"><div class="section-kicker">03 / 05</div><h2 data-i18n="spatialTitle">3. 空间域图像增强</h2><p class="muted" data-i18n="spatialHint">锐化、Canny、Sobel 和 Laplacian 边缘检测。</p><div class="gallery empty-gallery" id="spatialGallery"><div class="empty-state"><span class="empty-icon">✳</span><b data-i18n="emptySpatialTitle">空间增强预览</b><p data-i18n="emptyProcessText">处理图像后，这里将显示锐化和边缘检测结果。</p></div></div><h3 data-i18n="edgeCompareTitle">边缘检测方法对比</h3><p class="muted" data-i18n="edgeCompareHint">并排比较 Sobel X、Sobel Y、Sobel 合成和 Canny。</p><div class="gallery empty-gallery" id="edgeComparisonGallery"><div class="empty-state" data-i18n="emptyCompareText">处理图像后显示边缘检测对比。</div></div></section>
<section class="card feature-card" id="frequency-section"><div class="section-kicker">04 / 05</div><h2 data-i18n="frequencyTitle">4. 频域分析</h2><p class="muted" data-i18n="frequencyHint">傅里叶频谱、低通滤波图像和高通滤波图像。</p><div class="gallery empty-gallery" id="frequencyGallery"><div class="empty-state"><span class="empty-icon">〰</span><b data-i18n="emptyFrequencyTitle">频域分析预览</b><p data-i18n="emptyFrequencyText">处理图像后，这里将显示傅里叶频谱及滤波结果。</p></div></div></section>
<section class="card feature-card" id="expression-section"><div class="section-kicker">05 / 05</div><h2 data-i18n="expressionTitle">5. 表情分析与评估</h2><p class="muted" data-i18n="expressionHint">使用训练好的 CK+ SVM 对面部关键点进行分类；结果并非经过验证的情绪测量。</p>
<div class="metrics"><div class="metric"><small data-i18n="facesDetected">检测到的人脸</small><b id="faces">—</b></div><div class="metric"><small data-i18n="expressionEstimate">表情估计</small><b id="emotion">—</b></div><div class="metric"><small data-i18n="intensity">强度</small><b id="intensity">—</b></div></div>
<p class="muted" id="details"></p><div class="row"><b data-i18n="heuristicScore">分类器输出（非置信度）</b><b id="score">—</b></div><div class="bar"><span id="scorebar"></span></div>
<h2 style="margin-top:16px" data-i18n="emotionChartTitle">Seven-emotion score chart</h2><p class="muted" data-i18n="emotionChartHint">Relative display scores derived from SVM decision margins — not probabilities or confidence.</p><div id="breakdown" class="note">—</div><h2 style="margin-top:16px" data-i18n="measurementsTitle">几何测量值</h2><div id="measurements" class="note">—</div><button id="pdfReportButton" type="button" onclick="downloadPdfReport()" disabled data-i18n="pdfReport">Download PDF analysis report</button><div class="gallery empty-gallery" id="annotatedGallery"><div class="empty-state"><span class="empty-icon">⌁</span><b data-i18n="emptyExpressionTitle">等待分析结果</b><p data-i18n="emptyExpressionText">上传并处理图像后，将显示面部关键点和估计结果。</p></div></div></section>
<section class="card feature-card" id="evaluation-section"><div class="section-kicker" data-i18n="evaluationKicker">模型 / 评估</div><h2 data-i18n="evaluationTitle">CK+ 模型评估</h2><div id="evaluationContent" class="note">如果 training_summary.json 可用，评估数据将在此显示。</div></section>
</main>
<aside class="right"><section class="card" id="usage-section"><div class="row"><h2 data-i18n="usageMeter">使用量统计</h2><b id="localLabel" data-i18n="local" style="color:var(--blue)">本地</b></div><p class="muted" data-i18n="usageHint">每完成一次图像分析，将使用 1 次体验额度。</p><div class="row"><span data-i18n="analysesUsed">已使用次数</span><b id="used">0 / 100</b></div><div class="bar"><span id="usagebar"></span></div></section>
<section class="card"><h2 data-i18n="recentActivity">最近活动</h2><div id="history" class="history"><p class="note" data-i18n="noAnalyses">暂无分析记录。</p></div></section>
</aside>
</div>
<script>
const T={
zh:{filterCompareTitle:"滤波方法对比",filterCompareHint:"并排比较原始图像、高斯、均值和中值滤波。",edgeCompareTitle:"边缘检测方法对比",edgeCompareHint:"并排比较 Sobel X、Sobel Y、Sobel 合成和 Canny。",emptyCompareText:"处理图像后显示对比结果。",sobelCombined:"Sobel 合成梯度",laplacianEdges:"Laplacian 边缘",laplacianSharpened:"Laplacian 锐化",emptyUploadTitle:"等待上传图像",emptyUploadText:"上传图片后，这里将显示预处理结果。",emptyAlignTitle:"等待人脸检测",emptyAlignText:"检测到人脸关键点后，将在此显示对齐结果。",emptySpatialTitle:"空间增强预览",emptyProcessText:"处理图像后，这里将显示锐化和边缘检测结果。",emptyFrequencyTitle:"频域分析预览",emptyFrequencyText:"处理图像后，这里将显示傅里叶频谱及滤波结果。",emptyExpressionTitle:"等待分析结果",emptyExpressionText:"上传并处理图像后，将显示面部关键点和估计结果。",menu:"菜单",lab:"表情分析",processing:"图像处理",usage:"使用概览",project:"项目",projectHome:"项目主页",title:"FaceScan",subtitle:"探索数字图像处理与面部表情估计。",totalAnalyses:"分析总数",creditsRemaining:"剩余额度",demoLimit:"体验上限",uploadTitle:"上传图像",uploadHint:"选择 JPG 或 PNG 图片。所有处理均在本地运行。",dropTitle:"将图片拖放到此处",fileTypes:"JPG / PNG · 最大 12 MB",chooseFile:"选择图片",noFile:"尚未选择文件",processImage:"处理图像 →",preprocessTitle:"1. 图像预处理",preprocessHint:"原始图像、灰度转换、直方图均衡化，以及高斯、均值和中值平滑滤波。",alignmentTitle:"2. 人脸对齐",alignmentHint:"使用眼部关键点旋转人脸，使双眼大致保持水平。",spatialTitle:"3. 空间域图像增强",spatialHint:"锐化、Canny 边缘检测，以及 Sobel 水平和垂直方向边缘检测。",frequencyTitle:"4. 频域分析",frequencyHint:"傅里叶频谱、低通滤波图像和高通滤波图像。",expressionTitle:"5. 表情分析与评估",expressionHint:"使用训练好的 CK+ SVM 对面部关键点进行分类；结果并非经过验证的情绪测量。",facesDetected:"检测到的人脸",expressionEstimate:"表情估计",intensity:"AU12 强度 (0–5)",heuristicScore:"分类器输出（非置信度）",measurementsTitle:"几何测量值",usageMeter:"使用量统计",local:"本地",usageHint:"每完成一次图像分析，将使用 1 次体验额度。",analysesUsed:"已使用次数",recentActivity:"最近活动",noAnalyses:"暂无分析记录。",aboutTitle:"关于本演示",aboutText:"表情标签基于面部几何特征估算，并非经过验证的情绪测量结果。",chooseFirst:"请先选择一张图片。",maxSize:"文件大小不能超过 12 MB。",working:"正在处理图像…",complete:"处理完成。",noAligned:"未检测到可对齐的人脸。请安装 MediaPipe 并使用清晰的正面照片。",noLandmarks:"未获取到面部关键点测量值。",original:"原始图像",grayscale:"灰度图像",equalized:"直方图均衡化",blurred:"高斯模糊",aligned:"对齐后的人脸",sharpened:"锐化图像",edges:"边缘检测",spectrum:"傅里叶幅度频谱",lowpass:"低通滤波",highpass:"高通滤波",annotated:"人脸关键点与估计","Surprise-like":"惊讶倾向","Happy-like":"开心倾向","Neutral-like":"中性倾向",evaluationNav:"模型评估",evaluationKicker:"模型 / 评估",evaluationTitle:"CK+ 模型评估",groupedAccuracy:"分组交叉验证准确率",groupedMacroF1:"分组交叉验证宏平均 F1",subjects:"受试者数量",samples:"样本数",features:"特征数",perClass:"各类别表现",emotion:"表情类别",precision:"精确率",recall:"召回率",f1:"F1 分数",support:"样本数",confusionMatrix:"混淆矩阵",matrixHint:"行 = 真实类别；列 = 预测类别。类别顺序：",evalUnavailable:"请运行 CK+ 训练脚本以生成评估指标。",evalError:"无法加载评估指标。",noEval:"评估数据不可用。",Anger:"愤怒",Contempt:"轻蔑",Disgust:"厌恶",Fear:"恐惧",Happiness:"开心",Sadness:"悲伤",Surprise:"惊讶","emotionChartTitle":"七种表情的相对评分","emotionChartHint":"根据 SVM 决策分数计算的相对显示值，并非概率或置信度。","relativeScore":"相对评分","heatmapHint":"颜色越深，样本数量越多。对角线表示正确分类。","actualPredicted":"真实类别 / 预测类别","actualClass":"真实类别","predictedClass":"预测类别","noScores":"暂无表情评分。","pdfReport":"下载 PDF 分析报告","reportTitle":"FaceScan 分析报告","reportDate":"生成日期","reportSummary":"分析摘要","reportPrediction":"表情预测","reportFaces":"检测到的人脸","reportBreakdown":"七种表情评分","reportMeasurements":"面部几何测量","reportImages":"图像结果","reportOriginal":"原始图像","reportAnnotated":"人脸标注图像","reportAligned":"对齐后的人脸","reportNoMeasurements":"没有可用的测量数据。","reportNoScores":"没有可用的表情评分。","reportDisclaimer":"本报告仅用于演示。模型输出是基于 CK+ 训练数据的估计，不代表经过验证的情绪测量。",mean:"均值滤波",median:"中值滤波",sobelX:"Sobel 水平方向",sobelY:"Sobel 垂直方向"},
en:{filterCompareTitle:"Filter comparison",filterCompareHint:"Compare Original, Gaussian, Mean, and Median side by side.",edgeCompareTitle:"Edge detector comparison",edgeCompareHint:"Compare Sobel X, Sobel Y, combined Sobel, and Canny side by side.",emptyCompareText:"Comparison results will appear after image processing.",sobelCombined:"Sobel combined magnitude",laplacianEdges:"Laplacian edges",laplacianSharpened:"Laplacian sharpened",emptyUploadTitle:"Waiting for an image",emptyUploadText:"Preprocessing results will appear here after you upload an image.",emptyAlignTitle:"Waiting for face detection",emptyAlignText:"Alignment appears here when facial landmarks are detected.",emptySpatialTitle:"Spatial enhancement preview",emptyProcessText:"Sharpening and edge-detection results will appear here after processing.",emptyFrequencyTitle:"Frequency analysis preview",emptyFrequencyText:"The Fourier spectrum and filtered images will appear here after processing.",emptyExpressionTitle:"Waiting for analysis",emptyExpressionText:"Facial landmarks and expression estimates will appear here after image analysis.",menu:"MENU",lab:"Expression lab",processing:"Image processing",usage:"Usage overview",project:"PROJECT",projectHome:"Project home",title:"FaceScan",subtitle:"Explore digital image processing and facial-expression estimates.",totalAnalyses:"Total analyses",creditsRemaining:"Credits remaining",demoLimit:"Demo limit",uploadTitle:"Upload image",uploadHint:"Choose a JPG or PNG image. Processing runs locally.",dropTitle:"Drop your image here",fileTypes:"JPG / PNG · max 12 MB",chooseFile:"Choose image",noFile:"No file selected",processImage:"Process image →",preprocessTitle:"1. Image preprocessing",preprocessHint:"Original image, grayscale conversion, histogram equalization, and Gaussian, mean, and median smoothing filters.",alignmentTitle:"2. Face alignment",alignmentHint:"Eye landmarks rotate the face so the eyes are approximately horizontal.",spatialTitle:"3. Spatial-domain enhancement",spatialHint:"Sharpening, Canny edge detection, and horizontal and vertical Sobel edge detection.",frequencyTitle:"4. Frequency-domain analysis",frequencyHint:"Fourier spectrum, low-pass filtered image, and high-pass filtered image.",expressionTitle:"5. Expression analysis and evaluation",expressionHint:"Predictions from a CK+ SVM using facial landmarks; not validated emotion measurements.",facesDetected:"Faces detected",expressionEstimate:"Expression estimate",intensity:"AU12 intensity (0–5)",heuristicScore:"Classifier output (not confidence)",measurementsTitle:"Geometric measurements",usageMeter:"Usage meter",local:"LOCAL",usageHint:"Each completed image analysis uses one demo credit.",analysesUsed:"Analyses used",recentActivity:"Recent activity",noAnalyses:"No analyses yet.",aboutTitle:"About this demo",aboutText:"Expression labels are geometry-based estimates, not validated emotion measurements.",chooseFirst:"Please choose an image first.",maxSize:"Maximum file size: 12 MB.",working:"Processing image…",complete:"Processing complete.",noAligned:"No aligned face. Install MediaPipe and use a clear, front-facing photo.",noLandmarks:"No landmark measurements available.",original:"Original image",grayscale:"Grayscale",equalized:"Histogram equalization",blurred:"Gaussian blur",aligned:"Aligned face",sharpened:"Sharpened image",edges:"Edge detection",spectrum:"Fourier magnitude spectrum",lowpass:"Low-pass filtered",highpass:"High-pass filtered",annotated:"Face landmarks and estimate","Surprise-like":"Surprise-like","Happy-like":"Happy-like","Neutral-like":"Neutral-like",evaluationNav:"Model evaluation",evaluationKicker:"MODEL / EVALUATION",evaluationTitle:"CK+ model evaluation",groupedAccuracy:"Grouped OOF accuracy",groupedMacroF1:"Grouped OOF macro F1",subjects:"Subjects",samples:"Samples",features:"Features",perClass:"Per-class performance",emotion:"Emotion",precision:"Precision",recall:"Recall",f1:"F1",support:"Samples",confusionMatrix:"Confusion matrix",matrixHint:"Rows = actual class; columns = predicted class. Class order: ",evalUnavailable:"Run the CK+ training script to generate evaluation metrics.",evalError:"Could not load evaluation metrics.",noEval:"Evaluation data is unavailable.",Anger:"Anger",Contempt:"Contempt",Disgust:"Disgust",Fear:"Fear",Happiness:"Happiness",Sadness:"Sadness",Surprise:"Surprise","emotionChartTitle":"Seven-emotion score chart","emotionChartHint":"Relative display scores derived from SVM decision margins — not probabilities or confidence.","relativeScore":"Relative score","heatmapHint":"Darker cells indicate more samples. The diagonal shows correct classifications.","actualPredicted":"Actual / predicted","actualClass":"Actual","predictedClass":"Predicted","noScores":"No emotion scores available.","pdfReport":"Download PDF analysis report","reportTitle":"FaceScan Analysis Report","reportDate":"Generated","reportSummary":"Analysis summary","reportPrediction":"Predicted expression","reportFaces":"Faces detected","reportBreakdown":"Seven-emotion scores","reportMeasurements":"Facial geometry measurements","reportImages":"Image results","reportOriginal":"Original image","reportAnnotated":"Annotated face image","reportAligned":"Aligned face","reportNoMeasurements":"No measurements available.","reportNoScores":"No emotion scores available.","reportDisclaimer":"For demonstration purposes only. The model output is an estimate based on CK+ training data and is not a validated measurement of emotion.",mean:"Mean filter",median:"Median filter",sobelX:"Sobel horizontal (Gx)",sobelY:"Sobel vertical (Gy)"},
ru:{filterCompareTitle:"Сравнение фильтров",filterCompareHint:"Сравнение исходного изображения, фильтров Гаусса, среднего и медианного.",edgeCompareTitle:"Сравнение детекторов границ",edgeCompareHint:"Сравнение Sobel X, Sobel Y, объединённого Sobel и Canny.",emptyCompareText:"Результаты сравнения появятся после обработки.",sobelCombined:"Объединённый градиент Sobel",laplacianEdges:"Границы Laplacian",laplacianSharpened:"Резкость Laplacian",emptyUploadTitle:"Ожидание изображения",emptyUploadText:"Результаты предварительной обработки появятся здесь после загрузки изображения.",emptyAlignTitle:"Ожидание обнаружения лица",emptyAlignText:"Результат выравнивания появится после обнаружения лицевых ориентиров.",emptySpatialTitle:"Предпросмотр пространственного улучшения",emptyProcessText:"Результаты повышения резкости и обнаружения границ появятся после обработки.",emptyFrequencyTitle:"Предпросмотр частотного анализа",emptyFrequencyText:"Спектр Фурье и отфильтрованные изображения появятся после обработки.",emptyExpressionTitle:"Ожидание анализа",emptyExpressionText:"Ориентиры лица и оценка мимики появятся после анализа изображения.",menu:"МЕНЮ",lab:"Анализ мимики",processing:"Обработка изображений",usage:"Обзор использования",project:"ПРОЕКТ",projectHome:"Главная проекта",title:"FaceScan",subtitle:"Изучайте цифровую обработку изображений и оценку мимики.",totalAnalyses:"Всего анализов",creditsRemaining:"Осталось попыток",demoLimit:"Лимит демо",uploadTitle:"Загрузить изображение",uploadHint:"Выберите изображение JPG или PNG. Обработка выполняется локально.",dropTitle:"Перетащите изображение сюда",fileTypes:"JPG / PNG · максимум 12 МБ",chooseFile:"Выбрать изображение",noFile:"Файл не выбран",processImage:"Обработать изображение →",preprocessTitle:"1. Предварительная обработка",preprocessHint:"Исходное изображение, оттенки серого, выравнивание гистограммы, а также сглаживание фильтрами Гаусса, среднего и медианного.",alignmentTitle:"2. Выравнивание лица",alignmentHint:"Ключевые точки глаз используются для поворота лица и выравнивания глаз по горизонтали.",spatialTitle:"3. Улучшение в пространственной области",spatialHint:"Повышение резкости, обнаружение границ Canny и Sobel по горизонтали и вертикали.",frequencyTitle:"4. Частотный анализ",frequencyHint:"Спектр Фурье, низкочастотная и высокочастотная фильтрация.",expressionTitle:"5. Анализ и оценка мимики",expressionHint:"Классификация CK+ SVM по лицевым ориентирам; это не проверенное измерение эмоций.",facesDetected:"Обнаружено лиц",expressionEstimate:"Оценка выражения",intensity:"Интенсивность AU12 (0–5)",heuristicScore:"Вывод классификатора (не вероятность)",measurementsTitle:"Геометрические измерения",usageMeter:"Счётчик использования",local:"ЛОКАЛЬНО",usageHint:"Каждый завершённый анализ изображения расходует одну демо-попытку.",analysesUsed:"Использовано анализов",recentActivity:"Последние действия",noAnalyses:"Анализов пока нет.",aboutTitle:"Об этом демо",aboutText:"Метки мимики основаны на геометрических оценках и не являются проверенными измерениями эмоций.",chooseFirst:"Сначала выберите изображение.",maxSize:"Максимальный размер файла: 12 МБ.",working:"Обработка изображения…",complete:"Обработка завершена.",noAligned:"Лицо для выравнивания не найдено. Установите MediaPipe и используйте чёткое фото анфас.",noLandmarks:"Измерения лицевых ориентиров недоступны.",original:"Исходное изображение",grayscale:"Оттенки серого",equalized:"Выравнивание гистограммы",blurred:"Размытие Гаусса",aligned:"Выровненное лицо",sharpened:"Повышение резкости",edges:"Обнаружение границ",spectrum:"Амплитудный спектр Фурье",lowpass:"Низкочастотный фильтр",highpass:"Высокочастотный фильтр",annotated:"Ориентиры лица и оценка","Surprise-like":"Похоже на удивление","Happy-like":"Похоже на радость","Neutral-like":"Нейтральное выражение",evaluationNav:"Оценка модели",evaluationKicker:"МОДЕЛЬ / ОЦЕНКА",evaluationTitle:"Оценка модели CK+",groupedAccuracy:"Точность групповой кросс-валидации",groupedMacroF1:"Макро F1 групповой кросс-валидации",subjects:"Участники",samples:"Образцы",features:"Признаки",perClass:"Результаты по классам",emotion:"Эмоция",precision:"Точность (Precision)",recall:"Полнота (Recall)",f1:"F1",support:"Образцы",confusionMatrix:"Матрица ошибок",matrixHint:"Строки = реальные классы; столбцы = предсказанные классы. Порядок классов: ",evalUnavailable:"Запустите скрипт обучения CK+, чтобы создать метрики оценки.",evalError:"Не удалось загрузить метрики оценки.",noEval:"Данные оценки недоступны.",Anger:"Гнев",Contempt:"Презрение",Disgust:"Отвращение",Fear:"Страх",Happiness:"Счастье",Sadness:"Грусть",Surprise:"Удивление","emotionChartTitle":"Диаграмма оценок семи эмоций","emotionChartHint":"Относительные значения на основе оценок SVM, а не вероятности или уверенность.","relativeScore":"Относительная оценка","heatmapHint":"Чем темнее ячейка, тем больше образцов. Диагональ показывает верные классификации.","actualPredicted":"Факт / прогноз","actualClass":"Фактический класс","predictedClass":"Предсказанный класс","noScores":"Оценки эмоций недоступны.","pdfReport":"Скачать PDF-отчёт анализа","reportTitle":"Отчёт FaceScan","reportDate":"Дата создания","reportSummary":"Итоги анализа","reportPrediction":"Предсказанное выражение","reportFaces":"Обнаружено лиц","reportBreakdown":"Оценки семи эмоций","reportMeasurements":"Геометрические измерения лица","reportImages":"Результаты обработки","reportOriginal":"Исходное изображение","reportAnnotated":"Изображение с разметкой лица","reportAligned":"Выровненное лицо","reportNoMeasurements":"Данные измерений недоступны.","reportNoScores":"Оценки эмоций недоступны.","reportDisclaimer":"Только для демонстрации. Результат модели является оценкой на основе обучающих данных CK+ и не представляет собой проверенное измерение эмоций.",mean:"Усредняющий фильтр",median:"Медианный фильтр",sobelX:"Sobel по горизонтали (Gx)",sobelY:"Sobel по вертикали (Gy)",sobelCombined:"Общий градиент Sobel",laplacianEdges:"Границы Laplacian",laplacianSharpened:"Повышение резкости Laplacian"}
};
let currentLang="zh";
function tr(k){return T[currentLang][k]||T.en[k]||k;}
function setLang(v){currentLang=v;document.documentElement.lang=v;document.querySelectorAll("[data-i18n]").forEach(e=>{let k=e.dataset.i18n;if(T[v]&&T[v][k])e.textContent=T[v][k];});document.querySelectorAll("[data-i18n-alt]").forEach(e=>{let k=e.dataset.i18nAlt;if(T[v]&&T[v][k])e.alt=T[v][k];});document.querySelectorAll(".language-option").forEach(e=>{let active=e.dataset.lang===v;e.classList.toggle("selected",active);e.setAttribute("aria-selected",active?"true":"false");});const names={zh:"中文",en:"English",ru:"Русский"};document.getElementById("languageCurrent").textContent=names[v]||"中文";if(lastUsage)updateUsage(lastUsage);if(typeof loadEvaluation==="function")loadEvaluation();}
function toggleLanguageMenu(){const p=document.getElementById("languagePicker"),b=document.getElementById("languageTrigger"),open=!p.classList.contains("open");p.classList.toggle("open",open);b.setAttribute("aria-expanded",open?"true":"false");}
function closeLanguageMenu(){const p=document.getElementById("languagePicker"),b=document.getElementById("languageTrigger");p.classList.remove("open");b.setAttribute("aria-expanded","false");}
function chooseLanguage(v){setLang(v);closeLanguageMenu();}
document.addEventListener("click",e=>{if(!e.target.closest("#languagePicker"))closeLanguageMenu();});
document.addEventListener("keydown",e=>{if(e.key==="Escape")closeLanguageMenu();});
function navigateTo(id,button){const el=document.getElementById(id);if(!el)return;const header=document.querySelector("header");const offset=(header?header.getBoundingClientRect().height:0)+18;const top=window.scrollY+el.getBoundingClientRect().top-offset;window.scrollTo({top:Math.max(0,top),behavior:"smooth"});document.querySelectorAll(".side .nav[data-target]").forEach(n=>{const active=n.dataset.target===id;n.classList.toggle("active",active);if(active)n.setAttribute("aria-current","location");else n.removeAttribute("aria-current");});}
const keys={original:"original",grayscale:"grayscale",equalized:"equalized",blurred:"blurred",mean:"mean",median:"median",aligned:"aligned",sharpened:"sharpened",edges:"edges",sobel_x:"sobelX",sobel_y:"sobelY",sobel_combined:"sobelCombined",laplacian_edges:"laplacianEdges",laplacian_sharpened:"laplacianSharpened",spectrum:"spectrum",lowpass:"lowpass",highpass:"highpass",annotated:"annotated"};
function tile(k,b){const key=keys[k];return `<div class="tile"><b data-i18n="${key}">${tr(key)}</b><img data-i18n-alt="${key}" alt="${tr(key)}" src="data:image/jpeg;base64,${b}"></div>`;}
let lastUsage=null;function updateUsage(d){lastUsage=d;document.getElementById("total").textContent=d.total;document.getElementById("remaining").textContent=Math.max(0,100-d.total);document.getElementById("used").textContent=Math.min(100,d.total)+" / 100";document.getElementById("usagebar").style.width=Math.min(100,d.total)+"%";document.getElementById("history").innerHTML=d.recent.length?d.recent.map(x=>`<div>${x.time} · ${tr(x.label)}</div>`).join(""):`<p class="note">${tr("noAnalyses")}</p>`;}
async function refresh(){let r=await fetch("/usage");updateUsage(await r.json());}
let lastAnalysisData=null;
function downloadPdfReport(){if(!lastAnalysisData){alert(tr("noScores"));return;}const d=lastAnalysisData,a=d.analysis||{},p=d.processed||{},rows=a.breakdown||[],measurements=Object.entries(a.measurements||{});const esc=v=>String(v??"—").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));const image=(label,src)=>src?`<figure><figcaption>${esc(label)}</figcaption><img src="${src}" alt="${esc(label)}"></figure>`:"";const scoreRows=rows.length?rows.map(x=>`<div class="score"><b>${esc(tr(x.emotion))}</b><div class="track"><span style="width:${Math.max(0,Math.min(100,Number(x.score)||0))}%"></span></div><b>${Number(x.score).toFixed(1)}%</b></div>`).join(""):`<p>${esc(tr("reportNoScores"))}</p>`;const measureRows=measurements.length?measurements.map(([k,v])=>`<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join(""):`<tr><td colspan="2">${esc(tr("reportNoMeasurements"))}</td></tr>`;const report=`<!doctype html><html lang="${currentLang}"><head><meta charset="utf-8"><title>${esc(tr("reportTitle"))}</title><style>body{font:14px Arial,sans-serif;color:#172b4d;margin:32px;line-height:1.5}h1{color:#2878e5;margin-bottom:4px}h2{font-size:18px;border-bottom:1px solid #dce5f1;padding-bottom:7px;margin-top:26px}.muted{color:#64748b}.summary{display:grid;grid-template-columns:1fr 1fr;gap:12px}.box{border:1px solid #dce5f1;border-radius:10px;padding:13px}.score{display:grid;grid-template-columns:140px 1fr 55px;gap:10px;align-items:center;margin:10px 0}.track{height:12px;background:#edf2f8;border-radius:20px;overflow:hidden}.track span{display:block;height:100%;background:#2878e5;border-radius:20px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:8px;border-bottom:1px solid #e5eaf1}figure{display:inline-block;width:47%;margin:1%;vertical-align:top}figure img{width:100%;height:auto;border:1px solid #dce5f1;border-radius:8px}figcaption{font-weight:bold;margin:6px 0}.disclaimer{font-size:11px;color:#64748b;margin-top:28px}@media print{body{margin:16mm}h2{break-after:avoid}figure{break-inside:avoid}button{display:none}}</style></head><body><h1>${esc(tr("reportTitle"))}</h1><p class="muted">${esc(tr("reportDate"))}: ${new Date().toLocaleString()}</p><h2>${esc(tr("reportSummary"))}</h2><div class="summary"><div class="box"><b>${esc(tr("reportPrediction"))}</b><br>${esc(tr(a.emotion))}</div><div class="box"><b>${esc(tr("reportFaces"))}</b><br>${esc(a.faces)}</div><div class="box"><b>${esc(tr("intensity"))}</b><br>${a.intensity==null?"—":esc(Number(a.intensity).toFixed(1)+" / 5")}</div></div><h2>${esc(tr("reportBreakdown"))}</h2>${scoreRows}<h2>${esc(tr("reportMeasurements"))}</h2><table>${measureRows}</table><h2>${esc(tr("reportImages"))}</h2>${image(tr("reportOriginal"),p.original)}${image(tr("blurred"),p.blurred)}${image(tr("mean"),p.mean)}${image(tr("median"),p.median)}${image(tr("sobelX"),d.spatial?.sobel_x)}${image(tr("sobelY"),d.spatial?.sobel_y)}${image(tr("sobelCombined"),d.spatial?.sobel_combined)}${image(tr("edges"),d.spatial?.edges)}${image(tr("laplacianEdges"),d.spatial?.laplacian_edges)}${image(tr("laplacianSharpened"),d.spatial?.laplacian_sharpened)}${image(tr("reportAnnotated"),a.annotated)}${image(tr("reportAligned"),a.aligned)}<p class="disclaimer">${esc(tr("reportDisclaimer"))}</p></body></html>`;const w=window.open("","_blank");if(!w){alert("Please allow pop-ups to create the PDF report.");return;}w.document.open();w.document.write(report);w.document.close();w.onload=()=>setTimeout(()=>w.print(),500);}
async function analyze(){const f=document.getElementById("file").files[0],s=document.getElementById("status");if(!f){s.textContent=tr("chooseFirst");return;}if(f.size>12*1024*1024){s.textContent=tr("maxSize");return;}s.textContent=tr("working");const fd=new FormData();fd.append("image",f);try{const r=await fetch("/analyze",{method:"POST",body:fd}),d=await r.json();if(!r.ok)throw Error(d.error||"Processing failed");lastAnalysisData=d;document.getElementById("pdfReportButton").disabled=false;const p=d.processed;document.getElementById("previews").innerHTML=["original","grayscale","equalized","blurred","mean","median"].map(k=>tile(k,p[k])).join("");document.getElementById("filterComparisonGallery").innerHTML=["original","blurred","mean","median"].map(k=>tile(k,p[k])).join("");document.getElementById("alignmentGallery").innerHTML=d.analysis.aligned?tile("aligned",d.analysis.aligned):`<p class="muted">${tr("noAligned")}</p>`;document.getElementById("spatialGallery").innerHTML=tile("sharpened",d.spatial.sharpened)+tile("laplacian_sharpened",d.spatial.laplacian_sharpened)+tile("laplacian_edges",d.spatial.laplacian_edges);document.getElementById("edgeComparisonGallery").innerHTML=["sobel_x","sobel_y","sobel_combined","edges"].map(k=>tile(k,d.spatial[k])).join("");document.getElementById("frequencyGallery").innerHTML=tile("spectrum",d.frequency.spectrum)+tile("lowpass",d.frequency.lowpass)+tile("highpass",d.frequency.highpass);document.getElementById("faces").textContent=d.analysis.faces;document.getElementById("emotion").textContent=tr(d.analysis.emotion);document.getElementById("intensity").textContent=d.analysis.intensity===null||d.analysis.intensity===undefined?"—":Number(d.analysis.intensity).toFixed(1)+" / 5";const rows=d.analysis.breakdown||[];const bestScore=rows.length?Math.max(...rows.map(x=>Number(x.score)||0)):0;document.getElementById("score").textContent=bestScore.toFixed(1)+"%";document.getElementById("scorebar").style.width=Math.max(0,Math.min(100,bestScore))+"%";document.getElementById("details").textContent=d.analysis.note;document.getElementById("breakdown").innerHTML=rows.length?rows.map(x=>`<div style="display:grid;grid-template-columns:minmax(90px,130px) minmax(80px,1fr) 54px;gap:10px;align-items:center;margin:11px 0"><b>${tr(x.emotion)}</b><div class="bar" role="img" aria-label="${tr(x.emotion)} ${x.score.toFixed(1)}%"><span style="display:block;width:${Math.max(0,Math.min(100,x.score))}%;height:100%;border-radius:99px;background:linear-gradient(90deg,#2878e5,#55a5ff)"></span></div><b style="text-align:right">${x.score.toFixed(1)}%</b></div>`).join(""):`<div>${tr("noScores")}</div>`;const m=Object.entries(d.analysis.measurements||{});document.getElementById("measurements").innerHTML=m.length?m.map(([k,v])=>`<div style="padding:5px 0;border-bottom:1px solid var(--line)">${k}: <b>${v}</b></div>`).join(""):`<div>${tr("noLandmarks")}</div>`;document.getElementById("annotatedGallery").innerHTML=tile("annotated",d.analysis.annotated);s.textContent=tr("complete");updateUsage(d.usage);}catch(e){s.textContent=e.message;}}
document.getElementById("file").addEventListener("change",e=>{document.getElementById("fileName").textContent=e.target.files[0]?.name||tr("noFile");});
const dz=document.getElementById("drop");dz.addEventListener("dragover",e=>{e.preventDefault();dz.style.borderColor="var(--blue)";});dz.addEventListener("dragleave",()=>dz.style.borderColor="");dz.addEventListener("drop",e=>{e.preventDefault();dz.style.borderColor="";if(e.dataTransfer.files.length){document.getElementById("file").files=e.dataTransfer.files;document.getElementById("fileName").textContent=e.dataTransfer.files[0].name;}});
const observed=["expression-section","preprocess-section","usage-section"];if("IntersectionObserver"in window){const obs=new IntersectionObserver(entries=>{let v=entries.filter(x=>x.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio)[0];if(v)document.querySelectorAll(".side .nav[data-target]").forEach(n=>n.classList.toggle("active",n.dataset.target===v.target.id));},{rootMargin:"-20% 0px -65% 0px",threshold:[0,.2,.5]});observed.forEach(id=>{let el=document.getElementById(id);if(el)obs.observe(el);});}
async function loadEvaluation(){
 const el=document.getElementById("evaluationContent");
 const t=k=>tr(k);
 try{
  const r=await fetch("/evaluation"); const d=await r.json();
  if(!d.available){el.textContent=t("evalUnavailable");return;}
  const emotionName=name=>t(name)||name;
  el.innerHTML=`<div class="metrics">
   <div class="metric"><small>${t("groupedAccuracy")}</small><b>${(d.accuracy*100).toFixed(2)}%</b></div>
   <div class="metric"><small>${t("groupedMacroF1")}</small><b>${d.macro_f1.toFixed(3)}</b></div>
   <div class="metric"><small>${t("subjects")}</small><b>${d.subjects}</b></div>
  </div><p class="muted">${t("samples")}: ${d.valid_samples} · ${t("features")}: ${d.feature_count}</p>
  <h3>${t("perClass")}</h3><div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse"><thead><tr>
  <th align="left">${t("emotion")}</th><th>${t("precision")}</th><th>${t("recall")}</th><th>${t("f1")}</th><th>${t("support")}</th>
  </tr></thead><tbody>${d.per_class.map(x=>`<tr><td>${emotionName(x.emotion)}</td><td align="center">${x.precision.toFixed(2)}</td><td align="center">${x.recall.toFixed(2)}</td><td align="center">${x.f1.toFixed(2)}</td><td align="center">${x.support}</td></tr>`).join("")}</tbody></table></div>
  <h3>${t("confusionMatrix")}</h3><p class="muted">${t("heatmapHint")}</p>
  <div style="overflow-x:auto"><table aria-label="${t("confusionMatrix")}" style="border-collapse:separate;border-spacing:3px;width:100%;min-width:560px">
  <thead><tr><th style="padding:7px;font-size:11px">${t("actualPredicted")}</th>${d.emotion_order.map(name=>`<th style="padding:7px;font-size:11px;writing-mode:vertical-rl;transform:rotate(180deg);height:105px;vertical-align:bottom">${emotionName(name)}</th>`).join("")}</tr></thead>
  <tbody>${d.confusion_matrix.map((row,i)=>`<tr><th style="padding:7px;text-align:left;font-size:11px;white-space:nowrap">${emotionName(d.emotion_order[i])}</th>${row.map((v,j)=>{const max=Math.max(1,...d.confusion_matrix.flat());const alpha=0.10+0.78*(v/max);const diagonal=i===j;return `<td title="${t("actualClass")}: ${emotionName(d.emotion_order[i])} · ${t("predictedClass")}: ${emotionName(d.emotion_order[j])} · ${v}" style="min-width:42px;padding:12px 7px;text-align:center;border-radius:7px;border:1px solid ${diagonal?"#2878e5":"var(--line)"};background:rgba(40,120,229,${alpha.toFixed(3)});color:${alpha>0.52?"white":"var(--ink)"};font-weight:${diagonal?800:600}">${v}</td>`;}).join("")}</tr>`).join("")}</tbody></table></div>`;
 }catch(e){el.textContent=t("evalError");}
}
setLang("zh");refresh();loadEvaluation();
</script></body></html>"""


@app.get("/health")
def health():
    """Show dependency and model status for local troubleshooting."""
    return jsonify({
        "python": __import__("sys").executable,
        "mediapipe_face_mesh": face_mesh is not None,
        "mediapipe_error": face_mesh_error,
        "emotion_model_loaded": classifier_bundle is not None,
        "emotion_model_path": str(MODEL_FILE),
        "emotion_model_exists": MODEL_FILE.is_file(),
        "emotion_model_error": classifier_error,
        "au12_model_loaded": au12_model is not None,
        "au12_model_path": str(AU_MODEL_FILE),
        "au12_model_exists": AU_MODEL_FILE.is_file(),
        "au12_model_error": au12_error,
    })


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/usage")
def usage():
    data = get_usage()
    return jsonify(total=data["total"], recent=data["recent"])


@app.get("/evaluation")
def evaluation():
    summary_path = Path(__file__).resolve().parent / "ckplus_results" / "mediapipe_model" / "training_summary.json"
    if not summary_path.exists():
        return jsonify(available=False, message="Evaluation file not found. Run train_mediapipe_ckplus.py again to generate it.")
    try:
        summary = json.loads(summary_path.read_text())
        from sklearn.metrics import precision_recall_fscore_support
        # Per-class values are stored by the training script in current versions.
        per_class = summary.get("per_class", [])
        if not per_class:
            return jsonify(available=False, message="This training summary is from an older version. Retrain once to generate per-class evaluation data.")
        return jsonify(available=True, accuracy=summary["grouped_oof_accuracy"],
                       macro_f1=summary["grouped_oof_macro_f1"], subjects=summary["subjects"],
                       valid_samples=summary["valid_samples"], feature_count=summary["feature_count"],
                       per_class=per_class, confusion_matrix=summary.get("confusion_matrix", []),
                       emotion_order=summary.get("emotion_order", []))
    except Exception as exc:
        return jsonify(available=False, message=f"Could not read evaluation data: {exc}")


@app.post("/analyze")
def analyze():
    if "image" not in request.files:
        return jsonify(error="No image uploaded"), 400
    raw = request.files["image"].read()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="Invalid image. Upload a JPG or PNG."), 400
    if image.shape[0] * image.shape[1] > 16_000_000:
        return jsonify(error="Image is too large. Maximum is 16 megapixels."), 400
    try:
        image = fit_preview(image)
        processed, gray = preprocess_image(image)
        spatial = spatial_enhancement(gray)
        frequency = frequency_analysis(gray)
        analysis = analyze_image(image)
        data = get_usage()
        data["total"] += 1
        data["recent"].insert(0, {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "label": analysis["emotion"]
        })
        data["recent"] = data["recent"][:10]
        save_usage(data)
        return jsonify(processed=processed, spatial=spatial,
                       frequency=frequency, analysis=analysis,
                       usage={"total": data["total"], "recent": data["recent"]})
    except Exception as error:
        app.logger.exception("Image processing failed")
        return jsonify(error=f"Image processing error: {error}"), 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="File is too large. Maximum upload size is 12 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)