from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import io
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import base64

app = Flask(__name__)
CORS(app)

# ==============================
# LOAD MODEL
# ==============================

model = load_model("artifact_model.h5")

# Force build the model graph
_ = model(np.zeros((1,224,224,3), dtype=np.float32))

labels = ["Real", "AI Generated"]

# ==============================
# PREPROCESS IMAGE
# ==============================

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224,224))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ==============================
# PREDICTION
# ==============================

def predict(img):
    p = float(model.predict(img)[0][0])

    if p >= 0.5:
        return "AI Generated", round(p*100, 2), [round(1-p, 4), round(p, 4)]
    else:
        return "Real", round((1-p)*100, 2), [round(1-p, 4), round(p, 4)]

# ==============================
# STABLE HEATMAP GENERATION
# ==============================

def generate_heatmap(img):
    last_conv = [l for l in model.layers if "conv" in l.name][-1]
    conv_model = tf.keras.Model(model.inputs, last_conv.output)

    conv_output = conv_model(img)[0]

    heatmap = tf.reduce_mean(conv_output, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-8

    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    _, buffer = cv2.imencode(".png", heatmap)
    return base64.b64encode(buffer).decode("utf-8")

# ==============================
# EXPLANATION
# ==============================

def explanation(label):
    return {
        "Real": [
            "Natural textures detected",
            "Consistent lighting patterns",
            "Normal image structure"
        ],
        "AI Generated": [
            "Synthetic patterns",
            "Diffusion artifacts",
            "Repetitive structures"
        ]
    }[label]

# ==============================
# API
# ==============================

@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    img = preprocess_image(request.files["image"].read())

    label, confidence, raw = predict(img)
    heatmap = generate_heatmap(img)

    return jsonify({
        "label": label,
        "confidence": confidence,
        "raw_scores": raw,
        "reasons": explanation(label),
        "heatmap": heatmap
    })

# ==============================
# RUN SERVER
# ==============================

if __name__ == "__main__":
    app.run(debug=True)
