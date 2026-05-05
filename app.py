from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from ultralytics import YOLO

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
OUTPUT_FOLDER = "static/outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER

# 🔥 Load model ONCE
model = YOLO("yolov8n.pt")

def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)

    ret, prev_frame = cap.read()
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    width = int(cap.get(3))
    height = int(cap.get(4))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    out = cv2.VideoWriter(output_path,
                          cv2.VideoWriter_fourcc(*"mp4v"),
                          fps,
                          (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Motion detection
        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # Tracking
        results = model.track(frame, persist=True)[0]

        if results.boxes is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            ids = results.boxes.id.cpu().numpy() if results.boxes.id is not None else []
            classes = results.boxes.cls.cpu().numpy()

            for box, track_id, cls in zip(boxes, ids, classes):
                x1, y1, x2, y2 = map(int, box)
                label = model.names[int(cls)]

                if label in ["person", "car"]:
                    motion_area = thresh[y1:y2, x1:x2]

                    if np.sum(motion_area) > 5000:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,0,255), 2)
                        cv2.putText(frame, f"ID {int(track_id)} {label} MOVING",
                                    (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, (0,0,255), 2)

        prev_gray = gray
        out.write(frame)

    cap.release()
    out.release()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]

        if file:
            input_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            output_path = os.path.join(app.config["OUTPUT_FOLDER"], "output.mp4")

            file.save(input_path)

            process_video(input_path, output_path)

            return render_template("index.html",
                                   input_video=input_path,
                                   output_video=output_path)

    return render_template("index.html")

if __name__ == "__main__":
    app.run()