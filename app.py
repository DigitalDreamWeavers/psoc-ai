from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import json
import numpy as np
from ultralytics import YOLO
import time

app = FastAPI()

# Configuration for performance
FRAME_SKIP = 2  # Process every 2nd frame
TARGET_WIDTH = 640  # Resize to this width
JPEG_QUALITY = 70  # JPEG compression quality (0-100)
TARGET_FPS = 15  # Limit output FPS

def get_vehicle_color(frame, bbox):
    """Extract dominant color from vehicle region"""
    try:
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        # Ensure coordinates are within frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return "unknown"
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Calculate mean hue, saturation, value
        mean_h = np.mean(hsv[:, :, 0])
        mean_s = np.mean(hsv[:, :, 1])
        mean_v = np.mean(hsv[:, :, 2])
        
        # Color classification based on HSV
        if mean_s < 50:  # Low saturation = grayscale
            if mean_v < 85:
                return "black"
            elif mean_v < 170:
                return "gray"
            else:
                return "white"
        else:
            if mean_h < 10 or mean_h > 170:
                return "red"
            elif 10 <= mean_h < 25:
                return "orange"
            elif 25 <= mean_h < 35:
                return "yellow"
            elif 35 <= mean_h < 80:
                return "green"
            elif 80 <= mean_h < 100:
                return "cyan"
            elif 100 <= mean_h < 125:
                return "blue"
            elif 125 <= mean_h < 155:
                return "purple"
            else:
                return "pink"
    except:
        return "unknown"

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("yolov8n.pt")

def video_stream():
    cap = cv2.VideoCapture("highway.mp4")  # or 0 for webcam
    frame_count = 0
    last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
            continue

        frame_count += 1
        
        # Skip frames for faster processing
        if frame_count % FRAME_SKIP != 0:
            continue
        
        # Resize frame for faster inference
        height, width = frame.shape[:2]
        scale = TARGET_WIDTH / width
        new_height = int(height * scale)
        frame = cv2.resize(frame, (TARGET_WIDTH, new_height), interpolation=cv2.INTER_LINEAR)

        results = model.track(frame, persist=True, conf=0.5)
        frame = results[0].plot(conf=True)

        # Encode with lower quality for faster transmission
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

        # FPS limiting
        elapsed = time.time() - last_time
        frame_time = 1.0 / TARGET_FPS
        if elapsed < frame_time:
            time.sleep(frame_time - elapsed)
        last_time = time.time()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )

@app.get("/video")
def video():
    return StreamingResponse(
        video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/channel1")
def channel1():
    return StreamingResponse(
        video_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/stream")
async def stream():
    def event_generator():
        cap = cv2.VideoCapture("highway.mp4")
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame_count += 1

            # --- FRAME SKIP ---
            if frame_count % FRAME_SKIP != 0:
                continue

            # --- RESIZE (IMPORTANT FOR YOLO TRACKING) ---
            h, w = frame.shape[:2]
            scale = TARGET_WIDTH / w
            frame = cv2.resize(
                frame,
                (TARGET_WIDTH, int(h * scale)),
                interpolation=cv2.INTER_LINEAR
            )

            # --- YOLO TRACK ---
            results = model.track(
                frame,
                persist=True,
                conf=0.5,
                classes=[2, 3, 5, 7],  # car, motorcycle, bus, truck
                verbose=False
            )

            detections = []

            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    if box.id is None:
                        continue

                    vehicle_id = int(box.id.item())
                    vehicle_type = results[0].names[int(box.cls.item())]
                    bbox = box.xyxy[0].tolist()
                    color = get_vehicle_color(frame, bbox)

                    detections.append({
                        "id": vehicle_id,
                        "type": vehicle_type,
                        "color": color,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S")
                    })

            # --- ALWAYS SEND EVENT (even empty) ---
            yield f"data: {json.dumps(detections)}\n\n"

            time.sleep(1 / TARGET_FPS)

        cap.release()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive"
        }
    )