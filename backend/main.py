import base64
import io
import os
from datetime import datetime
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

IMG_SIZE = 224
CLASS_NAMES = [
    "Cercospora_Leaf_Spot",
    "Common_Rust",
    "Healthy",
    "Turcicum_Leaf_Blight",
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "maizeguard_cnn_best.keras")
tf_model = None
MODEL_MODE = "cv-heuristic"

try:
    if os.path.exists(MODEL_PATH):
        import tensorflow as tf
        tf_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        MODEL_MODE = "keras-cnn"
except Exception as e:
    print(f"Could not load Keras model ({e}); falling back to cv-heuristic mode.")

app = FastAPI(title="MaizeGuard AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SCAN_HISTORY: List[dict] = []


def encode_png_b64(img_rgb: np.ndarray) -> str:
    pil_img = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def segment_leaf_kmeans(img_rgb: np.ndarray, img_size: int = IMG_SIZE):
    resized = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    denoised = cv2.GaussianBlur(resized, (3, 3), 0)
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    ab = lab[:, :, 1:3].reshape((-1, 2)).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(ab, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    label_img = labels.reshape((img_size, img_size))

    scores = []
    cy, cx = img_size // 4, img_size // 4
    for c in (0, 1):
        mask_c = label_img == c
        if mask_c.sum() == 0:
            scores.append(-1e9)
            continue
        mean_a = lab[:, :, 1][mask_c].mean()
        center_frac = mask_c[cy : 3 * cy, cx : 3 * cx].mean()
        scores.append(center_frac * 50.0 - mean_a)

    leaf_cluster = int(np.argmax(scores))
    leaf_mask = (label_img == leaf_cluster).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)

    roi_rgb = cv2.bitwise_and(resized, resized, mask=leaf_mask)
    return resized, leaf_mask, roi_rgb


def estimate_severity_and_risk(roi_rgb: np.ndarray, leaf_mask: np.ndarray, pred_class: str):
    total_leaf_pixels = int(np.count_nonzero(leaf_mask))
    if total_leaf_pixels == 0:
        return 0.0, 0, "Healthy", "LOW (0%)", np.zeros_like(leaf_mask)

    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    healthy_green = cv2.inRange(hsv, np.array([32, 35, 30]), np.array([88, 255, 255]))
    diseased_mask = cv2.bitwise_and(leaf_mask, cv2.bitwise_not(healthy_green))

    if pred_class == "Healthy":
        return 0.0, 0, "Healthy", "LOW (0%)", diseased_mask

    diseased_pixels = int(np.count_nonzero(diseased_mask))
    infected_pct = round((diseased_pixels / total_leaf_pixels) * 100.0, 2)

    if infected_pct == 0:
        grade, band, risk = 0, "Healthy", "LOW (0%)"
    elif infected_pct <= 5:
        grade, band, risk = 1, "Mild", "LOW (1–5%)"
    elif infected_pct <= 10:
        grade, band, risk = 2, "Mild", "LOW (5–10%)"
    elif infected_pct <= 20:
        grade, band, risk = 3, "Moderate", "MEDIUM (10–18%)"
    elif infected_pct <= 35:
        grade, band, risk = 5, "Moderate", "MEDIUM (15–25%)"
    elif infected_pct <= 50:
        grade, band, risk = 7, "Severe", "HIGH (25–40%)"
    elif infected_pct <= 75:
        grade, band, risk = 8, "Severe", "HIGH (35–55%)"
    else:
        grade, band, risk = 9, "Very Severe", "VERY HIGH (>50%)"

    return infected_pct, grade, band, risk, diseased_mask


def recommend_action(pred_class: str, grade: int) -> str:
    if pred_class == "Healthy" or grade == 0:
        return "No disease intervention needed. Continue routine field scouting."
    if pred_class == "Common_Rust":
        return (
            "Monitor rust pustule spread; consider strobilurin/triazole fungicide if severity >= 3 "
            "during vegetative/tasseling stages."
        )
    if pred_class == "Turcicum_Leaf_Blight":
        return (
            "Inspect upper canopy leaves; remove heavily blighted debris post-harvest and consult "
            "agronomist for targeted fungicide if severity >= 3."
        )
    return (
        "Check for gray-to-tan rectangular lesions; rotate crops and apply resistant hybrids or "
        "approved fungicide if threshold is exceeded."
    )


def heuristic_classify(roi_rgb: np.ndarray, leaf_mask: np.ndarray):
    total = max(int(np.count_nonzero(leaf_mask)), 1)
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    healthy_green = cv2.inRange(hsv, np.array([32, 35, 30]), np.array([88, 255, 255]))
    rust_orange = cv2.inRange(hsv, np.array([5, 70, 50]), np.array([22, 255, 255]))
    tlb_tan = cv2.inRange(hsv, np.array([15, 25, 40]), np.array([32, 160, 220]))

    green_ratio = np.count_nonzero(cv2.bitwise_and(leaf_mask, healthy_green)) / total
    rust_ratio = np.count_nonzero(cv2.bitwise_and(leaf_mask, rust_orange)) / total
    tlb_ratio = np.count_nonzero(cv2.bitwise_and(leaf_mask, tlb_tan)) / total

    if green_ratio > 0.88:
        return "Healthy", round(min(98.0, 82.0 + green_ratio * 15.0), 2)
    if rust_ratio >= tlb_ratio and rust_ratio > 0.04:
        return "Common_Rust", round(min(96.0, 74.0 + rust_ratio * 120.0), 2)
    if tlb_ratio > 0.04:
        return "Turcicum_Leaf_Blight", round(min(95.0, 72.0 + tlb_ratio * 110.0), 2)
    return "Cercospora_Leaf_Spot", 76.5


@app.get("/health")
def health():
    return {"status": "ok", "model_mode": MODEL_MODE, "classes": CLASS_NAMES}


@app.get("/history")
def get_history():
    return {"items": SCAN_HISTORY[-20:][::-1]}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    img_rgb = np.array(pil_img)
    orig, mask, roi = segment_leaf_kmeans(img_rgb, IMG_SIZE)

    if tf_model is not None:
        import tensorflow as tf
        inp = np.expand_dims(roi.astype(np.float32) / 255.0, axis=0)
        probs = tf_model.predict(inp, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = round(float(probs[pred_idx]) * 100.0, 2)
    else:
        pred_class, confidence = heuristic_classify(roi, mask)

    infected_pct, grade, band, risk, diseased_mask = estimate_severity_and_risk(
        roi, mask, pred_class
    )

    # Real Grad-CAM when Keras model is loaded; lesion-attention fallback otherwise
    if tf_model is not None:
        conv_layers = [l.name for l in tf_model.layers if isinstance(l, tf.keras.layers.Conv2D)]
        last_conv = conv_layers[-1]
        grad_model = tf.keras.models.Model(
            tf_model.inputs,
            [tf_model.get_layer(last_conv).output, tf_model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(inp)
            class_channel = predictions[:, pred_idx]
        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heat = cv2.resize(heatmap.numpy(), (IMG_SIZE, IMG_SIZE))
    else:
        heat = cv2.GaussianBlur(diseased_mask.astype(np.float32), (21, 21), 0)
        if heat.max() > 0:
            heat = heat / heat.max()
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    gradcam_overlay = cv2.addWeighted(orig, 0.62, heatmap_color, 0.38, 0)

    mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    result = {
        "filename": file.filename,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_mode": MODEL_MODE,
        "predicted_class": pred_class.replace("_", " "),
        "confidence": confidence,
        "infected_area_pct": infected_pct,
        "severity_grade": grade,
        "severity_band": band,
        "yield_loss_risk": risk,
        "recommended_action": recommend_action(pred_class, grade),
        "images": {
            "original": encode_png_b64(orig),
            "mask": encode_png_b64(mask_rgb),
            "roi": encode_png_b64(roi),
            "gradcam": encode_png_b64(gradcam_overlay),
        },
    }
    SCAN_HISTORY.append(
        {
            "filename": result["filename"],
            "timestamp": result["timestamp"],
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "infected_area_pct": result["infected_area_pct"],
            "severity_grade": result["severity_grade"],
            "yield_loss_risk": result["yield_loss_risk"],
        }
    )
    return result
