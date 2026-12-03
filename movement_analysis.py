
import cv2
import torch
import numpy as np
import csv
import math
import supervision as sv
from pathlib import Path
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)
from trackers import ByteTrackTracker


# ---------------------------------------
# 1. Configuration
# ---------------------------------------

VIDEO_PATH = Path("videos/entrance/entrance.mp4")

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

TEXT_PROMPT = (
    "person. car. backpack. bicycle. motorcycle. "
    "bus. truck. handbag. suitcase."
)

CONFIDENCE_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25

FRAME_STEP = 5
TEST_SECONDS = 10

device = "cpu"

# CSV output
OUTPUT_DIR = Path("metadata")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "movement_data.csv"

camera_name = VIDEO_PATH.parent.name

print("Running on:", device)


# ---------------------------------------
# 2. Load Grounding DINO
# ---------------------------------------

print("\nLoading Grounding DINO...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForZeroShotObjectDetection.from_pretrained(
    MODEL_ID
).to(device)

model.eval()

print("Grounding DINO loaded successfully!")


# ---------------------------------------
# 3. Open CCTV video
# ---------------------------------------

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

max_frames = int(fps * TEST_SECONDS)


# ---------------------------------------
# 4. Initialize ByteTrack
# ---------------------------------------

print("\nInitializing ByteTrack...")

tracker = ByteTrackTracker(
    track_activation_threshold=0.60,
    high_conf_det_threshold=0.45,
    minimum_consecutive_frames=2,
    minimum_iou_threshold=0.10,
    frame_rate=fps
)

print("ByteTrack initialized successfully!")


# ---------------------------------------
# 5. Object class mapping
# ---------------------------------------

class_mapping = {
    "person": 0,
    "car": 1,
    "backpack": 2,
    "bicycle": 3,
    "motorcycle": 4,
    "bus": 5,
    "truck": 6,
    "handbag": 7,
    "suitcase": 8
}
class_names = {
    value: key
    for key, value in class_mapping.items()
}


# ---------------------------------------
# 6. Store previous positions
# ---------------------------------------

previous_positions = {}

frame_index = 0
processed_frames = 0
record_count = 0


# ---------------------------------------
# 7. Movement analysis
# ---------------------------------------

print("\nStarting movement analysis...")

try:

    with open(
        OUTPUT_CSV,
        mode="w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        csv_writer = csv.writer(csv_file)

        csv_writer.writerow([
            "camera_name",
            "video_name",
            "timestamp",
            "track_id",
            "object_class",
            "center_x",
            "center_y",
            "displacement_pixels",
            "speed_pixels_per_second"
        ])

        while frame_index < max_frames:

            success, frame = cap.read()

            if not success:
                break

            if frame_index % FRAME_STEP == 0:

                timestamp = frame_index / fps

                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(rgb_frame)

                # Grounding DINO detection
                inputs = processor(
                    images=image,
                    text=TEXT_PROMPT,
                    return_tensors="pt"
                )

                inputs = {
                    key: value.to(device)
                    if isinstance(value, torch.Tensor)
                    else value
                    for key, value in inputs.items()
                }

                with torch.inference_mode():
                    outputs = model(**inputs)

                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    threshold=CONFIDENCE_THRESHOLD,
                    text_threshold=TEXT_THRESHOLD,
                    target_sizes=[(height, width)]
                )[0]

                boxes = results["boxes"].cpu().numpy()
                scores = results["scores"].cpu().numpy()
                labels = results["text_labels"]

                class_ids_list = []

                for label in labels:
                    label = label.strip().lower()

                    # Handle labels not already present in class_mapping
                    if label not in class_mapping:
                        new_id = max(class_mapping.values()) + 1
                        class_mapping[label] = new_id
                        class_names[new_id] = label

                        print(f"New object label detected: {label}")

                    class_ids_list.append(class_mapping[label])

                class_ids = np.array(class_ids_list, dtype=int)

                detections = sv.Detections(
                    xyxy=boxes.astype(np.float32).reshape(-1, 4),
                    confidence=scores.astype(np.float32),
                    class_id=class_ids
                )

                # ByteTrack
                tracked = tracker.update(
                    detections,
                    timestamp=timestamp
                )

                tracked_ids = tracked.tracker_id

                print(
                    f"Time: {timestamp:.2f}s | "
                    f"Detections: {len(detections)}"
                )

                if tracked_ids is not None:

                    for box, confidence, class_id, track_id in zip(
                        tracked.xyxy,
                        tracked.confidence,
                        tracked.class_id,
                        tracked_ids
                    ):

                        track_id = int(track_id)

                        # Ignore untracked detections
                        if track_id < 0:
                            continue

                        x1, y1, x2, y2 = box

                        # Calculate bounding-box centre
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2

                        object_class = class_names.get(
                            int(class_id),
                            "object"
                        )

                        # Default values for first observation
                        displacement = 0.0
                        speed = 0.0

                        # Compare with previous position
                        if track_id in previous_positions:

                            previous_time, prev_x, prev_y = (
                                previous_positions[track_id]
                            )

                            time_difference = timestamp - previous_time

                            if time_difference > 0:

                                displacement = math.hypot(
                                    center_x - prev_x,
                                    center_y - prev_y
                                )

                                speed = (
                                    displacement / time_difference
                                )

                        # Update previous position
                        previous_positions[track_id] = (
                            timestamp,
                            center_x,
                            center_y
                        )

                        # Save movement data
                        csv_writer.writerow([
                            camera_name,
                            VIDEO_PATH.name,
                            round(timestamp, 2),
                            track_id,
                            object_class,
                            round(center_x, 2),
                            round(center_y, 2),
                            round(displacement, 2),
                            round(speed, 2)
                        ])

                        record_count += 1

                        print(
                            f"{object_class} ID:{track_id} | "
                            f"Position: ({center_x:.1f}, "
                            f"{center_y:.1f}) | "
                            f"Movement: {displacement:.1f}px"
                        )

                processed_frames += 1

            frame_index += 1

finally:

    cap.release()


# ---------------------------------------
# 8. Completion
# ---------------------------------------

print("\n========== MOVEMENT ANALYSIS COMPLETED ==========")

print("Frames processed:", processed_frames)

print("Movement records:", record_count)

print("CSV saved at:", OUTPUT_CSV)
