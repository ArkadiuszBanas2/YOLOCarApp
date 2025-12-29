# -*- coding: utf-8 -*-
import cv2
import subprocess
from ultralytics import YOLO

# Link do YouTube
youtube_url = "https://www.youtube.com/watch?v=_q-M1eBbAC4"

# Pobranie bezpoœredniego strumienia wideo
command = [
    "yt-dlp",
    "-f", "best[ext=mp4]",
    "-g",
    youtube_url
]

video_url = subprocess.check_output(command).decode().strip()

# YOLO
model = YOLO("yolov8m.pt")

cap = cv2.VideoCapture(video_url)

vehicle_classes = ["car", "bus", "truck", "motorcycle"]

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    counters = {cls: 0 for cls in vehicle_classes}

    results = model(frame, conf=0.3, iou=0.5)

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]

            if cls_name in vehicle_classes:
                counters[cls_name] += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, cls_name, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Liczniki u góry
    y = 30
    for k, v in counters.items():
        cv2.putText(frame, f"{k}: {v}", (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        y += 30

    cv2.imshow("YOLO Vehicle Detection - YouTube Stream", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
