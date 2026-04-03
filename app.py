import os
import io
import base64
from datetime import datetime
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
import pandas as pd

app = Flask(__name__)
# Enable CORS for all routes, allowing credentials
CORS(app, resources={r"/*": {"origins": "*"}})

# Dummy history store (In memory for now, in a real app use a DB)
# In production, use a persistent database like PostgreSQL or MongoDB
detection_history = []

# Load YOLOv11 model
# Assuming a standard pre-trained or a specific custom model `yolo11n.pt`. 
# Ultralytics auto-downloads `yolo11n.pt` if it's not present.
try:
    print("Loading YOLO model...")
    model = YOLO("yolo11n.pt") # Using nano version for faster CPU inference
    print("Model loaded successfully.")
except Exception as e:
    print("Error loading model:", e)
    model = None

def process_image_with_yolo(image_bytes):
    # Convert image bytes to opencv format
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_array = np.array(image)
    # OpenCV uses BGR
    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    if model:
        # Run inference
        results = model(img_bgr)
        result = results[0]
        
        # Plot results on image
        img_with_boxes = result.plot()
        
        # Convert back to RGB for PIL
        img_rgb = cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        
        # Extract detected classes
        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]
            confidence = float(box.conf[0].item())
            detections.append({
                "class": class_name,
                "confidence": confidence
            })
            
        # Also store to history
        record = {
            "id": len(detection_history) + 1,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "detections": detections,
            "count": len(detections)
        }
        detection_history.insert(0, record) # Insert at beginning
        
        # Keep only the last 100 records
        if len(detection_history) > 100:
            detection_history.pop()
        
        # Convert to base64
        buffered = io.BytesIO()
        pil_img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return img_str, detections
    else:
        # Fallback if model not loaded
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return img_str, []

@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "message": "Waste Classification API is running"}), 200

@app.route("/upload", methods=["POST"])
def upload_file():
    if 'image' not in request.files:
        return jsonify({"error": "No image part in the request"}), 400
    file = request.files['image']
    if file.filename == '':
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
    # Receive base64 encoded frame from frontend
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
    return jsonify({"history": detection_history}), 200

@app.route("/export/excel", methods=["GET"])
def export_excel():
    # Flatten history for export
    export_data = []
    for record in detection_history:
        if record['detections']:
            for det in record['detections']:
                export_data.append({
                    "ID": record['id'],
                    "Timestamp": record['timestamp'],
                    "Class": det['class'],
                    "Confidence": f"{det['confidence']:.2f}"
                })
        else:
            export_data.append({
                "ID": record['id'],
                "Timestamp": record['timestamp'],
                "Class": "None",
                "Confidence": "N/A"
            })
            
    df = pd.DataFrame(export_data)
    # create an excel file in memory
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Detections')
    output.seek(0)
    
    return send_file(output, download_name="detection_history.xlsx", as_attachment=True)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=True)
