import os
import io
import base64
import json
import sqlite3
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLO
try:
    from PIL import Image
except Exception:
    Image = None

# pandas will be imported only when needed (export to excel)
pd = None

app = Flask(__name__)
# Enable CORS for all routes, allowing credentials
CORS(app, resources={r"/*": {"origins": "*"}})

# Initialize Database
DB_NAME = "waste_history.db"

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

def get_history_from_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id, timestamp, detections_json, count FROM detections ORDER BY id DESC LIMIT 100")
    rows = c.fetchall()
    history = []
    for r in rows:
        history.append({
            "id": r[0],
            "timestamp": r[1],
            "detections": json.loads(r[2]),
            "count": r[3]
        })
    conn.close()
    return history

def save_to_db(detections):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT INTO detections (timestamp, detections_json, count) VALUES (?, ?, ?)", 
              (timestamp, json.dumps(detections), len(detections)))
    conn.commit()
    conn.close()

# Load YOLO model
try:
    model = YOLO('yolo11n.pt')
    print("YOLO11 Model loaded successfully.")
except Exception as e:
    model = None
    print("Failed to load YOLO model:", e)

def process_image_with_yolo(image_bytes):
    # Open image using PIL if available
    if Image is None:
        raise RuntimeError("Pillow (PIL) is required to process images but is not available.")

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # If model and supporting libs are available, run detection
    if model is not None and cv2 is not None and np is not None:
        try:
            img_array = np.array(image)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

            results = model(img_bgr)
            result = results[0]

            img_with_boxes = result.plot()
            img_rgb = cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            detections = []
            for box in result.boxes:
                try:
                    class_id = int(box.cls[0].item())
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0].item())
                except Exception:
                    class_name = "unknown"
                    confidence = 0.0

                # Simple mapping
                waste_map = {
                    "bottle": "Plastic",
                    "cup": "Plastic",
                    "fork": "Plastic",
                    "knife": "Metal",
                    "spoon": "Metal",
                    "bowl": "Glass",
                    "banana": "Organic",
                    "apple": "Organic",
                    "sandwich": "Organic",
                    "orange": "Organic",
                    "broccoli": "Organic",
                    "carrot": "Organic",
                    "hot dog": "Organic",
                    "pizza": "Organic",
                    "donut": "Organic",
                    "cake": "Organic",
                    "cell phone": "E-Waste",
                    "tv": "E-Waste",
                    "laptop": "E-Waste",
                    "mouse": "E-Waste",
                    "remote": "E-Waste",
                    "keyboard": "E-Waste",
                    "book": "Paper",
                    "paper": "Paper",
                    "scissors": "Metal",
                    "vase": "Glass",
                    "newspaper": "Paper",
                    "magazine": "Paper",
                    "cardboard": "Paper",
                    "notebook": "Paper",
                    "envelope": "Paper",
                    "paper bag": "Paper",
                    "tissue": "Paper",
                    "toilet paper": "Paper",
                    "carton": "Paper",
                    "egg carton": "Paper",
                    "plastic bag": "Plastic",
                    "plastic wrap": "Plastic",
                    "straw": "Plastic",
                    "toothbrush": "Plastic",
                    "shampoo bottle": "Plastic",
                    "detergent bottle": "Plastic",
                    "water bottle": "Plastic",
                    "milk jug": "Plastic",
                    "food container": "Plastic",
                    "takeout container": "Plastic",
                    "plastic lid": "Plastic",
                    "plastic plate": "Plastic",
                    "plastic spoon": "Plastic",
                    "plastic fork": "Plastic",
                    "plastic cup": "Plastic",
                    "aluminum can": "Metal",
                    "tin can": "Metal",
                    "steel can": "Metal",
                    "foil": "Metal",
                    "metal lid": "Metal",
                    "soda can": "Metal",
                    "beer can": "Metal",
                    "paint can": "Metal",
                    "nails": "Metal",
                    "screws": "Metal",
                    "wrench": "Metal",
                    "hammer": "Metal",
                    "iron rod": "Metal",
                    "glass bottle": "Glass",
                    "wine bottle": "Glass",
                    "beer bottle": "Glass",
                    "jar": "Glass",
                    "glass cup": "Glass",
                    "glass plate": "Glass",
                    "window glass": "Glass",
                    "mirror": "Glass",
                    "light bulb": "Glass",
                    "fruit peel": "Organic",
                    "vegetable waste": "Organic",
                    "leftover food": "Organic",
                    "rice": "Organic",
                    "bread": "Organic",
                    "egg shell": "Organic",
                    "tea leaves": "Organic",
                    "coffee grounds": "Organic",
                    "flower waste": "Organic",
                    "grass": "Organic",
                    "leaves": "Organic",
                    "food scraps": "Organic",
                    "battery": "Hazardous",
                    "paint": "Hazardous",
                    "pesticide": "Hazardous",
                    "chemical bottle": "Hazardous",
                    "medicine": "Hazardous",
                    "syringe": "Hazardous",
                    "thermometer": "Hazardous",
                    "oil container": "Hazardous",
                    "charger": "E-Waste",
                    "earphones": "E-Waste",
                    "headphones": "E-Waste",
                    "speaker": "E-Waste",
                    "router": "E-Waste",
                    "modem": "E-Waste",
                    "hard disk": "E-Waste",
                    "usb drive": "E-Waste",
                    "circuit board": "E-Waste",
                    "printer": "E-Waste",
                    "scanner": "E-Waste",
                    "diaper": "Mixed Waste",
                    "sanitary pad": "Mixed Waste",
                    "mask": "Mixed Waste",
                    "dirty cloth": "Mixed Waste",
                    "vacuum dust": "Mixed Waste",
                    "thermocol": "Mixed Waste",
                    "rubber": "Mixed Waste",
                    "shoe": "Mixed Waste",
                    "leather": "Mixed Waste",
                    "broken toys": "Mixed Waste",
                    "composite packaging": "Mixed Waste",
                    "chip packet": "Mixed Waste",
                    "multi-layer wrapper": "Mixed Waste"
                }
                mapped_class = waste_map.get(class_name, "Mixed Waste")

                detections.append({
                    "class": mapped_class,
                    "confidence": confidence,
                    "original_class": class_name
                })

            save_to_db(detections)

            buffered = io.BytesIO()
            pil_img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

            return img_str, detections
        except Exception as e:
            # If detection fails, fall back to returning original image
            print("Detection processing failed, falling back:", e)

    # Fallback: return the original image as base64 with no detections
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str, []

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "message": "Waste Classification API is running"}), 200

@app.route("/upload", methods=["POST"])
def upload_file():
    # Accept files sent under several common field names to be more robust
    # Prefer 'image' but fall back to any uploaded file if present.
    if not request.files:
        # Provide a helpful error message showing what was received
        return jsonify({
            "error": "No file part in the request",
            "received_form_keys": list(request.form.keys()),
            "received_files_keys": list(request.files.keys())
        }), 400

    # Determine which file field to use. Common names: image, photo, file
    file_field = None
    for candidate in ("image", "photo", "file"):
        if candidate in request.files:
            file_field = candidate
            break

    # If none of the common names exist, pick the first file present
    if file_field is None:
        # request.files is an ImmutableMultiDict; get first key
        file_field = next(iter(request.files.keys()))

    file = request.files[file_field]
    if not file or file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    try:
        img_bytes = file.read()
        base64_img, detections = process_image_with_yolo(img_bytes)
        return jsonify({
            "message": "Detection successful",
            "image_base64": base64_img,
            "detections": detections
        }), 200
    except Exception as e:
        print("Upload Error:", e)
        return jsonify({"error": str(e)}), 500

@app.route("/webcam", methods=["POST"])
def process_webcam_frame():
    data = request.json
    if not data or 'image' not in data:
        return jsonify({"error": "No image data provided"}), 400
        
    try:
        base64_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        img_bytes = base64.b64decode(base64_data)
        base64_img, detections = process_image_with_yolo(img_bytes)
        return jsonify({
            "image_base64": base64_img,
            "detections": detections
        }), 200
    except Exception as e:
        print("Webcam Error:", e)
        return jsonify({"error": str(e)}), 500

@app.route("/history", methods=["GET"])
def get_history():
    history = get_history_from_db()
    return jsonify({"history": history}), 200

@app.route("/export/excel", methods=["GET"])
def export_excel():
    history = get_history_from_db()
    export_data = []
    for record in history:
        if record['detections']:
            for det in record['detections']:
                export_data.append({
                    "ID": f"EV-{str(record['id']).zfill(4)}",
                    "Timestamp": record['timestamp'],
                    "Detected Category": det['class'],
                    "Confidence": f"{det['confidence']:.2f}",
                    "Raw Object": det.get('original_class', 'N/A')
                })
        else:
            export_data.append({
                "ID": f"EV-{str(record['id']).zfill(4)}",
                "Timestamp": record['timestamp'],
                "Detected Category": "None",
                "Confidence": "N/A",
                "Raw Object": "None"
            })
            
    # Import pandas here to avoid importing it at module load time
    import pandas as pd

    df = pd.DataFrame(export_data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Detections')
    output.seek(0)
    
    return send_file(output, download_name="Ecovision_Detection_History.xlsx", as_attachment=True)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=True)
