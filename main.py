import torch
from ultralytics import YOLO
import cv2
import os
import tkinter as tk
from tkinter import filedialog
from tracker import EuclideanDistTracker
import easyocr
import time
import warnings
import numpy as np
from collections import Counter

# --- 1. GLOBAL CONFIG & MODELS ---
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

CLASS_COLORS = {
    'CAR': (255, 150, 0), 'MOTORCYCLE': (200, 0, 255), 
    'BUS': (0, 255, 255), 'TRUCK': (0, 0, 255),
    'AUTO': (0, 165, 255), 'VEHICLE': (128, 128, 128)
}

model_v8 = YOLO('yolov8m.pt') 
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
RESULT_FILE = "plate_readings.txt"

# --- 2. THE OCR ENGINE ---

def log_to_file(vehicle_id, v_type, plate_text, entry_time):
    if not plate_text or len(plate_text) < 3: return
    exit_time = time.strftime('%H:%M:%S')
    with open(RESULT_FILE, "a", encoding="utf-8") as f:
        f.write(f"ID: {vehicle_id} | Type: {v_type} | Plate: {plate_text} | Entry: {entry_time} | Exit: {exit_time}\n")
        f.flush()

def read_plate_text(image_crop):
    if image_crop is None or image_crop.size == 0: return ""
    try:
        gray = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0) 
        height, width = gray.shape
        scaling_factor = 2.5 if height > 50 else 4.0
        resized = cv2.resize(gray, None, fx=scaling_factor, fy=scaling_factor, interpolation=cv2.INTER_CUBIC)
        blurred = cv2.GaussianBlur(resized, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        ocr_res = reader.readtext(thresh, paragraph=False, detail=1)
        
        text_out = ""
        for (bbox, text, prob) in ocr_res:
            if prob > 0.10: 
                clean = "".join(c for c in text.upper() if c.isalnum())
                text_out += clean
        return text_out
    except:
        return ""

# --- 3. THE VIDEO ENGINE ---

def run_video_mode(path):
    cap = cv2.VideoCapture(path)
    tracker = EuclideanDistTracker()
    video_buffer = {} 
    VEHICLE_CLASSES = [2, 3, 5, 7]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        h_orig, w_orig = frame.shape[:2]
        
        results = model_v8.predict(frame, conf=0.20, imgsz=1088, classes=VEHICLE_CLASSES, augment=True, verbose=False)[0]
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = results.names[int(box.cls[0])].upper()
            w_b, h_b = x2-x1, y2-y1
            if label == "CAR" and (w_b / h_b) < 1.15: label = "AUTO"
            detections.append([x1, y1, w_b, h_b, label])
        
        boxes_ids = tracker.update([d[:4] for d in detections])
        current_ids = [b[4] for b in boxes_ids]

        for vid in list(video_buffer.keys()):
            if vid not in current_ids:
                d = video_buffer[vid]
                log_to_file(vid, d['type'], d['plate'], d['entry_time'])
                del video_buffer[vid]

        for i, (x, y, w, h, obj_id) in enumerate(boxes_ids):
            raw_label = detections[i][4] if i < len(detections) else "VEHICLE"
            if obj_id not in video_buffer:
                video_buffer[obj_id] = {'plate': '', 'type': '', 'votes': [], 'entry_time': time.strftime('%H:%M:%S'), 'scan_count': 0}
            
            video_buffer[obj_id]['votes'].append(raw_label)
            stable_type = Counter(video_buffer[obj_id]['votes']).most_common(1)[0][0]
            video_buffer[obj_id]['type'] = stable_type

            # OCR Scanning
            p_y1, p_y2 = y + int(h * 0.4), y + h
            crop = frame[max(0, p_y1):min(h_orig, p_y2), max(0, x):min(w_orig, x+w)]
            scanned = read_plate_text(crop)
            if len(scanned) >= 3 and len(scanned) > len(video_buffer[obj_id]['plate']):
                video_buffer[obj_id]['plate'] = scanned

            # --- ENHANCED UI RENDERING ---
            color = CLASS_COLORS.get(stable_type, (0, 255, 0))
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Prepare Label Text
            status = "SCANNING..." if video_buffer[obj_id]['plate'] == "" else f"READ: {video_buffer[obj_id]['plate']}"
            label_text = f"ID:{obj_id} {stable_type} | {status}"
            
            # Calculate text size for background box
            (t_w, t_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Draw Background Rectangle (Filled)
            # We place it slightly above the bounding box
            cv2.rectangle(frame, (x, y - t_h - 15), (x + t_w + 10, y), color, -1)
            
            # Draw Text on top of the background
            cv2.putText(frame, label_text, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.imshow("Ultra-Scan ANPR Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    for vid, data in video_buffer.items():
        log_to_file(vid, data['type'], data['plate'], data['entry_time'])
    cap.release(); cv2.destroyAllWindows()

# --- 4. IMAGE MODE ---

def run_image_mode(path):
    img = cv2.imread(path)
    if img is None: return
    results = model_v8.predict(img, conf=0.15, imgsz=1088, augment=True, classes=[2,3,5,7])[0]
    
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        v_type = results.names[int(box.cls[0])].upper()
        if v_type == "CAR" and ((x2-x1)/(y2-y1)) < 1.15: v_type = "AUTO"
        
        p_text = read_plate_text(img[y1+int((y2-y1)*0.4):y2, x1:x2])
        log_to_file("IMAGE", v_type, p_text, time.strftime('%H:%M:%S'))
        
        color = CLASS_COLORS.get(v_type, (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Label with Background for Image Mode
        label_text = f"{v_type}: {p_text}"
        (t_w, t_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(img, (x1, y1 - t_h - 20), (x1 + t_w + 10, y1), color, -1)
        cv2.putText(img, label_text, (x1 + 5, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Static Analysis", img)
    cv2.waitKey(0); cv2.destroyAllWindows()

if __name__ == "__main__":
    # Launcher logic remains the same...
    while True:
        print("\n--- TRAFFIC LOGGING SYSTEM ---")
        print("1. Image\n2. Video\n3. Exit")
        c = input("Selection >> ")
        root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
        if c == '1':
            p = filedialog.askopenfilename()
            if p: run_image_mode(p)
        elif c == '2':
            p = filedialog.askopenfilename()
            if p: run_video_mode(p)
        elif c == '3': break
        root.destroy()