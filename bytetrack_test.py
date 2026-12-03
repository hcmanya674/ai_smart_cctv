
import cv2
import torch
import numpy as np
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

OUTPUT_DIR = Path("tracking_output")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "entrance_bytetrack_test.mp4"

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
# 4. Open CCTV video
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

output_fps = max(1.0, fps / FRAME_STEP)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT_PATH),
    fourcc,
    output_fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# ---------------------------------------
# 3. Initialize ByteTrack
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
# 6. Process consecutive video frames
# ---------------------------------------

frame_index = 0
processed_frames = 0

print("\nStarting object detection and tracking...")

try:

    while frame_index < max_frames:

        success, frame = cap.read()

        if not success:
            break

        # Sample frames at regular intervals
        if frame_index % FRAME_STEP == 0:

            timestamp = frame_index / fps

            # Convert OpenCV BGR to RGB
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

            # Convert detections into Supervision format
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

            # ByteTrack assigns tracking IDs
            tracked = tracker.update(
                detections,
                timestamp=timestamp
            )

            tracked_ids = tracked.tracker_id

            print(
                f"\nTime: {timestamp:.2f}s | "
                f"Detections: {len(detections)} | "
                f"Tracked: {len(tracked)}"
            )

            # Draw tracked objects
            if tracked_ids is not None:

                for box, confidence, class_id, track_id in zip(
                    tracked.xyxy,
                    tracked.confidence,
                    tracked.class_id,
                    tracked_ids
                ):

                    x1, y1, x2, y2 = map(int, box)

                    class_name = class_names.get(
                        int(class_id),
                        "object"
                    )

                    label = (
                        f"{class_name} "
                        f"ID:{int(track_id)} "
                        f"{confidence:.2f}"
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        2
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        2
                    )

                    print("Tracked:", label)

            processed_frames += 1

            writer.write(frame)

        frame_index += 1

finally:

    cap.release()
    writer.release()


# ---------------------------------------
# 7. Completion
# ---------------------------------------

print("\n========== TRACKING COMPLETED ==========")

print("Frames processed:", processed_frames)

print("Output video:", OUTPUT_PATH)

print("\nOpen the output video to inspect tracking IDs.")
