import os
import io
import base64
import json
import sqlite3
from datetime import datetime
from collections import Counter

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

app = Flask(__name__)
CORS(app)

# ---------------------- CONFIG ----------------------
DB_NAME = "waste_history.db"

if not os.path.exists("static"):
    os.makedirs("static")

# ---------------------- WASTE MAP ----------------------
WASTE_MAP = {
    "bottle": "Plastic", "cup": "Plastic", "fork": "Plastic",
    "knife": "Metal", "spoon": "Metal", "bowl": "Glass",

    "banana": "Organic", "apple": "Organic", "sandwich": "Organic",
    "orange": "Organic", "broccoli": "Organic", "carrot": "Organic",
    "hot dog": "Organic", "pizza": "Organic", "donut": "Organic", "cake": "Organic",

    "cell phone": "E-Waste", "tv": "E-Waste", "laptop": "E-Waste",
    "mouse": "E-Waste", "remote": "E-Waste", "keyboard": "E-Waste",

    "book": "Paper", "paper": "Paper", "scissors": "Metal", "vase": "Glass",

    "plastic bag": "Plastic", "straw": "Plastic", "toothbrush": "Plastic",
    "water bottle": "Plastic", "food container": "Plastic",

    "aluminum can": "Metal", "tin can": "Metal", "steel can": "Metal",

    "glass bottle": "Glass", "jar": "Glass", "mirror": "Glass",

    "fruit peel": "Organic", "vegetable waste": "Organic", "food scraps": "Organic",

    "battery": "Hazardous", "paint": "Hazardous", "medicine": "Hazardous",

    "charger": "E-Waste", "earphones": "E-Waste", "speaker": "E-Waste",

    "diaper": "Mixed Waste", "mask": "Mixed Waste", "shoe": "Mixed Waste"
}

# ---------------------- DB ----------------------
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            detections_json TEXT,
            count INTEGER
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def save_to_db(detections):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO detections (timestamp, detections_json, count) VALUES (?, ?, ?)",
        (timestamp, json.dumps(detections), len(detections))
    )
    conn.commit()
    conn.close()

def get_history_from_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id, timestamp, detections_json, count FROM detections ORDER BY id DESC LIMIT 100")
    rows = c.fetchall()
    conn.close()

    history = []
    for r in rows:
        history.append({
            "id": r[0],
            "timestamp": r[1],
            "detections": json.loads(r[2]),
            "count": r[3]
        })
    return history

# ---------------------- LOAD MODEL ----------------------
try:
    model = YOLO("yolov8n.pt")   # ✅ FIXED
    print("YOLO model loaded")
except Exception as e:
    model = None
    print("Model load failed:", e)

# ---------------------- PROCESS IMAGE ----------------------
def process_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    if model is None:
        return "", []

    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    results = model(img)
    result = results[0]

    detections = []

    for box in result.boxes:
        try:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
        except:
            class_name = "unknown"
            confidence = 0.0

        mapped = WASTE_MAP.get(class_name, "Mixed Waste")

        detections.append({
            "class": mapped,
            "confidence": confidence,
            "original_class": class_name
        })

    # Save image with boxes
    plotted = result.plot()
    filename = f"static/output_{datetime.now().timestamp()}.jpg"
    cv2.imwrite(filename, plotted)

    save_to_db(detections)

    summary = Counter([d["class"] for d in detections])

    return filename, detections, summary

# ---------------------- ROUTES ----------------------

@app.route("/")
def home():
    return jsonify({"status": "running"})

@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    img_bytes = file.read()

    image_path, detections, summary = process_image(img_bytes)

    return jsonify({
        "image_url": image_path,
        "detections": detections,
        "summary": summary
    })

@app.route("/history")
def history():
    return jsonify(get_history_from_db())

@app.route("/export/excel")
def export_excel():
    import pandas as pd

    history = get_history_from_db()
    data = []

    for record in history:
        for det in record["detections"]:
            data.append({
                "ID": record["id"],
                "Timestamp": record["timestamp"],
                "Category": det["class"],
                "Confidence": det["confidence"],
                "Object": det["original_class"]
            })

    df = pd.DataFrame(data)

    output = io.BytesIO()
    df.to_excel(output, index=False)
    output.seek(0)

    return send_file(output, download_name="report.xlsx", as_attachment=True)

# ---------------------- RUN ----------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)