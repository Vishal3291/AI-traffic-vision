""" AI Traffic Vision: vehicle detection, tracking and calibrated speed estimation. Run: python main.py --source 0 python main.py --source traffic.mp4 For real speed (km/h), configure the four road-plane calibration points below. The points must correspond, in the same order, to the four corners of a known rectangular road area. See README.md. """

import argparse
import math
import time
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

--------------------------- USER SETTINGS ---------------------------

MODEL_PATH = "yolo11n.pt"  # Downloads automatically on first run if available.
CONFIDENCE = 0.35
IMAGE_SIZE = 960
SHOW_CLASSES = {"car", "motorcycle", "bus", "truck"}

Replace these example placeholders with points from YOUR camera frame.

Order: top-left, top-right, bottom-right, bottom-left of a measured road area.

Example image points are deliberately unset: speed is disabled until calibrated.

IMAGE_ROAD_POINTS = None  # e.g. [(250, 300), (900, 300), (1150, 850), (100, 850)]

Real-world dimensions of that same rectangle, in metres:

ROAD_WIDTH_METRES = 12.0
ROAD_LENGTH_METRES = 30.0

--------------------------------------------------------------------

def build_homography():
if IMAGE_ROAD_POINTS is None:
return None
if len(IMAGE_ROAD_POINTS) != 4:
raise ValueError("IMAGE_ROAD_POINTS must contain exactly four (x, y) points.")
src = np.array(IMAGE_ROAD_POINTS, dtype=np.float32)
dst = np.array([
[0, 0],
[ROAD_WIDTH_METRES, 0],
[ROAD_WIDTH_METRES, ROAD_LENGTH_METRES],
[0, ROAD_LENGTH_METRES],
], dtype=np.float32)
matrix = cv2.getPerspectiveTransform(src, dst)
return matrix

def bottom_center(xyxy):
x1, y1, x2, y2 = map(float, xyxy)
return ((x1 + x2) / 2.0, y2)

def transform_point(point, homography):
p = np.array([[[point[0], point[1]]]], dtype=np.float32)
q = cv2.perspectiveTransform(p, homography)[0][0]
return float(q[0]), float(q[1])

def parse_source(value):
try:
return int(value)
except ValueError:
return value

def main():
parser = argparse.ArgumentParser(description="YOLO vehicle detection and speed estimation")
parser.add_argument("--source", default="0", help="Webcam index (0) or video file path")
parser.add_argument("--output", default="", help="Optional output video path, e.g. result.mp4")
parser.add_argument("--model", default=MODEL_PATH, help="Ultralytics YOLO model path")
args = parser.parse_args()

model = YOLO(args.model)  
homography = build_homography()  

cap = cv2.VideoCapture(parse_source(args.source))  
if not cap.isOpened():  
    raise SystemExit(f"Could not open video source: {args.source}")  

fps = cap.get(cv2.CAP_PROP_FPS)  
if not fps or fps <= 1 or math.isnan(fps):  
    fps = 30.0  

writer = None  
histories = defaultdict(lambda: deque(maxlen=30))  
speed_cache = {}  
total_seen = set()  
frame_number = 0  
previous_time = time.perf_counter()  

print("Press Q to quit. Press S to save a snapshot.")  
if homography is None:  
    print("NOTE: speed disabled. Set IMAGE_ROAD_POINTS and road dimensions in main.py.")  

while True:  
    ok, frame = cap.read()  
    if not ok:  
        break  

    frame_number += 1  
    height, width = frame.shape[:2]  

    if args.output and writer is None:  
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))  

    results = model.track(  
        frame,  
        persist=True,  
        tracker="bytetrack.yaml",  
        conf=CONFIDENCE,  
        imgsz=IMAGE_SIZE,  
        verbose=False  
    )  

    vehicle_count = 0  
    result = results[0]  
    names = result.names  

    if result.boxes is not None and result.boxes.id is not None:  
        boxes = result.boxes  
        xyxy_list = boxes.xyxy.cpu().numpy()  
        ids = boxes.id.int().cpu().tolist()  
        cls_ids = boxes.cls.int().cpu().tolist()  
        confs = boxes.conf.cpu().tolist()  

        for xyxy, track_id, cls_id, conf in zip(xyxy_list, ids, cls_ids, confs):  
            class_name = names[int(cls_id)]  
            if class_name not in SHOW_CLASSES:  
                continue  

            vehicle_count += 1  
            total_seen.add(track_id)  
            x1, y1, x2, y2 = map(int, xyxy)  
            anchor = bottom_center(xyxy)  
            now = frame_number / fps  

            speed_kmh = None  
            if homography is not None:  
                world_point = transform_point(anchor, homography)  
                history = histories[track_id]  
                history.append((now, world_point))  

                # Use a longer baseline to reduce frame-to-frame noise.  
                if len(history) >= 5:  
                    t0, p0 = history[0]  
                    t1, p1 = history[-1]  
                    dt = t1 - t0  
                    if dt > 0.15:  
                        distance = math.dist(p0, p1)  
                        raw_speed = (distance / dt) * 3.6  
                        # Ignore implausible jumps caused by tracking errors.  
                        if 0 <= raw_speed <= 180:  
                            old = speed_cache.get(track_id, raw_speed)  
                            speed_cache[track_id] = 0.7 * old + 0.3 * raw_speed  
                speed_kmh = speed_cache.get(track_id)  

            label = f"{class_name.title()} ID:{track_id}"  
            if speed_kmh is not None:  
                label += f" ({speed_kmh:.0f} km/h)"  
            elif homography is None:  
                label += " (speed: calibrate)"  

            color = (40, 230, 40)  
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)  
            cv2.circle(frame, (int(anchor[0]), int(anchor[1])), 4, (0, 255, 255), -1)  
            cv2.putText(frame, label, (x1, max(25, y1 - 8)),  
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)  

    # HUD overlay  
    cv2.rectangle(frame, (10, 10), (330, 95), (15, 15, 15), -1)  
    cv2.putText(frame, "AI TRAFFIC VISION", (22, 38),  
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)  
    cv2.putText(frame, f"Vehicles in frame: {vehicle_count}", (22, 64),  
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)  
    cv2.putText(frame, f"Unique tracks: {len(total_seen)}", (22, 85),  
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1)  

    current = time.perf_counter()  
    processing_fps = 1.0 / max(current - previous_time, 1e-6)  
    previous_time = current  
    cv2.putText(frame, f"Processing FPS: {processing_fps:.1f}",  
                (width - 220, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,  
                (0, 255, 255), 2)  

    cv2.imshow("AI Traffic Vision - Press Q to quit", frame)  
    if writer is not None:  
        writer.write(frame)  

    key = cv2.waitKey(1) & 0xFF  
    if key == ord("q"):  
        break  
    elif key == ord("s"):  
        filename = f"traffic_snapshot_{frame_number}.jpg"  
        cv2.imwrite(filename, frame)  
        print(f"Saved {filename}")  

cap.release()  
if writer is not None:  
    writer.release()  
cv2.destroyAllWindows()

if name == "main":
main()