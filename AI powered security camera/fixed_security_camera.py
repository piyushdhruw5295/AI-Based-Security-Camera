#!/usr/bin/env python3
"""
AI Powered Security Camera (Laptop Optimized - V3 Zero Latency)
- Attendance for known faces (Excel)
- Unknown face: photo alert (Telegram with full head padding)
- Objects/Animals (non-person): photo alert (per label, 1/min)
- Motion-only (no faces/objects): text alert (30s)

FIXES:
- Added Multi-threaded CameraStream to eliminate OpenCV buffer lag
- Forced YOLOv5 to size=320 for lightning-fast CPU inference
"""

import os
import cv2
import time
import torch
import telepot
import openpyxl
import datetime
import numpy as np
import face_recognition
import threading
from pathlib import Path
from queue import Queue
from flask import Flask, render_template_string, Response

############################################
# ============ MULTI-THREADING ============
############################################
class CameraStream:
    """Runs the webcam in a background thread to prevent OpenCV buffer lag"""
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.ret, self.frame = self.cap.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if ret:
                self.ret = ret
                self.frame = frame

    def read(self):
        # Always return the absolute newest frame
        return self.ret, self.frame.copy()

    def stop(self):
        self.stopped = True
        self.cap.release()

############################################
# ============ CONFIGURATION ==============
############################################
# Paths
known_faces_dir = "known_faces"
unknown_faces_dir = "unknown_faces"
attendance_file = "attendance.xlsx"

# Telegram
TELEGRAM_TOKEN = "8777167833:AAHo1hgA0rRFggfbN0h8h055YnB7gV8asj0"   # <-- REPLACE THIS
CHAT_IDS = ["1139830475"]        # <-- REPLACE THIS

# Cooldowns (seconds)
cooldown_unknown = 30
cooldown_motion  = 30
cooldown_object  = 60  

# Detection thresholds
conf_thres = 0.5
iou_thres  = 0.45
min_motion_area = 600

camera_index = 0  

# Performance settings
PROCESS_EVERY_N_FRAMES = 3  
FACE_SCALE_FACTOR = 0.25    

WEB_PORT = 10000

############################################
# ============ FLASK SETUP ================
############################################
app = Flask(__name__)
current_frame = None
frame_lock = threading.Lock()

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Security Camera - Zero Latency Feed</title>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: Arial; text-align: center; background: #222; color: #fff; }
        h1 { color: #0f0; }
        img { max-width: 90%; height: auto; border: 2px solid #0f0; }
        .status { color: #0f0; font-size: 18px; margin: 10px 0; }
    </style>
</head>
<body>
    <h1>🎥 AI Security Camera - Live Feed</h1>
    <p class="status">Streaming from Laptop (Zero Latency Mode)</p>
    <img src="/video_feed" width="800">
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            with frame_lock:
                if current_frame is None:
                    time.sleep(0.03)
                    continue
                stream_frame = cv2.resize(current_frame, (800, 450))
                ret, buffer = cv2.imencode('.jpg', stream_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                frame_data = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n'
                   b'Content-Length: ' + f'{len(frame_data)}'.encode() + b'\r\n\r\n'
                   + frame_data + b'\r\n')
            time.sleep(0.033) 
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

############################################
# ============ PREP FOLDERS ===============
############################################
try:
    os.makedirs(unknown_faces_dir, exist_ok=True)
    os.makedirs("object_alerts", exist_ok=True)
except Exception as e:
    print(f"[ERROR] Could not create directories: {e}")
    exit(1)

############################################
# ========== TELEGRAM SETUP ===============
############################################
telegram_queue = Queue()
telegram_enabled = False

try:
    bot = telepot.Bot(TELEGRAM_TOKEN)
    bot.getMe()
    telegram_enabled = True
    print("[INFO] Telegram bot connected successfully")
except Exception as e:
    print(f"[WARN] Telegram not configured properly: {e}")

def telegram_worker():
    while True:
        try:
            item = telegram_queue.get()
            if item is None:
                break
            
            msg_type, data = item
            for chat_id in CHAT_IDS:
                try:
                    if msg_type == "text":
                        bot.sendMessage(chat_id, data)
                    elif msg_type == "photo":
                        msg, photo_path = data
                        bot.sendMessage(chat_id, msg)
                        if os.path.exists(photo_path):
                            with open(photo_path, "rb") as photo:
                                bot.sendPhoto(chat_id, photo=photo)
                except Exception as e:
                    pass
            telegram_queue.task_done()
        except Exception as e:
            pass

if telegram_enabled:
    telegram_thread = threading.Thread(target=telegram_worker, daemon=True)
    telegram_thread.start()

def send_telegram_alert(msg_type, data):
    if telegram_enabled:
        telegram_queue.put((msg_type, data))

############################################
# ======== LOAD KNOWN FACES DB ============
############################################
known_face_encodings = []
known_face_names = []

print("[INFO] Loading known faces...")
if os.path.exists(known_faces_dir):
    for filename in os.listdir(known_faces_dir):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.join(known_faces_dir, filename)
            try:
                image = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(image)
                if len(encs) > 0:
                    known_face_encodings.append(encs[0])
                    known_face_names.append(os.path.splitext(filename)[0])
            except Exception as e:
                pass
else:
    os.makedirs(known_faces_dir, exist_ok=True)

############################################
# ============ EXCEL SETUP ================
############################################
def init_excel():
    try:
        if not os.path.exists(attendance_file):
            wb = openpyxl.Workbook()
            sh = wb.active
            sh.title = "Attendance"
            sh.append(["Name", "Date", "Time"])
            wb.save(attendance_file)
    except Exception as e:
        pass

def mark_attendance(name):
    try:
        wb = openpyxl.load_workbook(attendance_file)
        sh = wb["Attendance"] if "Attendance" in wb.sheetnames else wb.active
        
        now = datetime.datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        
        for row in sh.iter_rows(min_row=2, values_only=True):
            if row[0] == name and row[1] == date_str:
                wb.close()
                return False
        
        sh.append([name, date_str, time_str])
        wb.save(attendance_file)
        wb.close()
        return True
    except Exception as e:
        return False

init_excel()

############################################
# ======== YOLOV5 LOADING =================
############################################
print("[INFO] Loading YOLOv5 model...")
model = None

try:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
    model.to(device)
    model.conf = conf_thres
    model.iou = iou_thres
    print("[INFO] YOLOv5n model loaded successfully")
except Exception as e:
    print("[WARN] Object detection will be DISABLED")

############################################
# ============ THREADED VIDEO CAPTURE ======
############################################
print(f"[INFO] Attempting to open camera (index: {camera_index})...")

try:
    cam = CameraStream(camera_index).start()
    time.sleep(1.0) # Let the camera warm up
except Exception as e:
    print(f"[ERROR] Could not start threaded camera: {e}")
    exit(1)

ok, prev_frame = cam.read()
if not ok:
    print("[ERROR] Failed to read initial frame")
    exit(1)

prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

############################################
# ============ STATE / COOLDOWNS ==========
############################################
last_unknown_time = None
last_motion_time = None
last_object_times = {}
frame_count = 0
fps_start_time = time.time()
fps = 0

############################################
# ============== MAIN LOOP ================
############################################
print("[INFO] Starting security camera system...")
print(f"[INFO] Web stream available at: http://localhost:{WEB_PORT}")
print("[INFO] Press 'q' in the video window to quit")

def run_flask():
    try:
        app.run(host='0.0.0.0', port=WEB_PORT, debug=False, use_reloader=False, threaded=True)
    except Exception as e:
        pass

flask_thread = threading.Thread(target=run_flask, daemon=True)
flask_thread.start()

try:
    while True:
        ok, frame = cam.read()
        if not ok:
            time.sleep(0.01)
            continue
        
        frame_count += 1
        now = datetime.datetime.now()
        
        if frame_count % 30 == 0:
            fps = 30 / (time.time() - fps_start_time)
            fps_start_time = time.time()
        
        face_found = False
        object_found = False
        
        if frame_count % PROCESS_EVERY_N_FRAMES == 0:
            
            # ---------- Face Recognition ----------
            try:
                small = cv2.resize(frame, (0, 0), fx=FACE_SCALE_FACTOR, fy=FACE_SCALE_FACTOR)
                rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                
                face_locs = face_recognition.face_locations(rgb_small, model="hog")
                face_encs = face_recognition.face_encodings(rgb_small, face_locs)
                face_found = len(face_locs) > 0
                
                for (top, right, bottom, left), enc in zip(face_locs, face_encs):
                    name = "Unknown"
                    
                    if len(known_face_encodings) > 0:
                        matches = face_recognition.compare_faces(known_face_encodings, enc, tolerance=0.6)
                        dists = face_recognition.face_distance(known_face_encodings, enc)
                        
                        if len(dists) > 0:
                            best_idx = np.argmin(dists)
                            if matches[best_idx]:
                                name = known_face_names[best_idx]
                    
                    scale = int(1 / FACE_SCALE_FACTOR)
                    top, right, bottom, left = [v * scale for v in (top, right, bottom, left)]
                    
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
                    cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                    cv2.putText(frame, name, (left + 6, bottom - 6),
                                cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)
                    
                    if name == "Unknown":
                        if (last_unknown_time is None or 
                            (now - last_unknown_time).total_seconds() > cooldown_unknown):
                            
                            img_h, img_w, _ = frame.shape
                            box_h = bottom - top
                            box_w = right - left
                            pad_y = int(box_h * 0.35)
                            pad_x = int(box_w * 0.35)

                            crop_top = max(0, top - pad_y)
                            crop_bottom = min(img_h, bottom + pad_y)
                            crop_left = max(0, left - pad_x)
                            crop_right = min(img_w, right + pad_x)
                            
                            crop = frame[crop_top:crop_bottom, crop_left:crop_right]
                            fname = os.path.join(unknown_faces_dir, 
                                                 f"unknown_{now.strftime('%Y%m%d_%H%M%S')}.jpg")
                            
                            if crop.size > 0:
                                cv2.imwrite(fname, crop)
                                send_telegram_alert("photo", ("🚨 Unknown person detected!", fname))
                            
                            last_unknown_time = now
                    else:
                        if mark_attendance(name):
                            send_telegram_alert("text", f"✅ {name} - Attendance marked")
            
            except Exception as e:
                pass
            
            # ---------- YOLOv5 Object Detection ----------
            if model is not None:
                try:
                    # FIX: Explicitly set size=320 so CPU runs faster, rather than default 640
                    results = model(frame, size=320)
                    detections = results.pandas().xyxy[0]
                    
                    for _, det in detections.iterrows():
                        label = det['name']
                        conf = det['confidence']
                        x1, y1, x2, y2 = int(det['xmin']), int(det['ymin']), int(det['xmax']), int(det['ymax'])
                        
                        color = (255, 165, 0)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                        
                        if label.lower() != "person":
                            object_found = True
                            last_ts = last_object_times.get(label)
                            
                            if (last_ts is None or (now - last_ts).total_seconds() > cooldown_object):
                                crop = frame.copy()
                                out_path = os.path.join("object_alerts", f"{label}_{now.strftime('%Y%m%d_%H%M%S')}.jpg")
                                
                                if crop.size > 0:
                                    cv2.imwrite(out_path, crop)
                                    animals = {"dog", "cat", "cow", "horse", "sheep", "bird", "elephant", "bear", "zebra", "giraffe"}
                                    emoji = "🐾" if label.lower() in animals else "📦"
                                    msg = f"{emoji} {label.capitalize()} detected!"
                                    
                                    send_telegram_alert("photo", (msg, out_path))
                                
                                last_object_times[label] = now
                
                except Exception as e:
                    pass
            
            # ---------- Motion Detection ----------
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (21, 21), 0)
                diff = cv2.absdiff(prev_gray, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                thresh = cv2.dilate(thresh, None, iterations=2)
                contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                motion_detected = any(cv2.contourArea(c) > min_motion_area for c in contours)
                
                if motion_detected and not face_found and not object_found:
                    if (last_motion_time is None or (now - last_motion_time).total_seconds() > cooldown_motion):
                        send_telegram_alert("text", "⚠️ Motion detected (no person/object identified)")
                        last_motion_time = now
                
                prev_gray = gray
            
            except Exception as e:
                pass
        
        # ---------- Display Frame ----------
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        status_text = "ACTIVE" if face_found or object_found else "MONITORING"
        status_color = (0, 255, 0) if face_found or object_found else (255, 255, 0)
        cv2.putText(frame, status_text, (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
        
        with frame_lock:
            current_frame = frame.copy()

        cv2.imshow("Security Camera Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n[INFO] Interrupted by user")
except Exception as e:
    print(f"[ERROR] Unexpected error: {e}")

finally:
    print("[INFO] Cleaning up...")
    if telegram_enabled:
        telegram_queue.put(None)
        telegram_thread.join(timeout=2)
    
    cam.stop()
    cv2.destroyAllWindows()
    print("[INFO] Security camera system stopped")