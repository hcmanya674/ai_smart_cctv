
import torch
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.patches import Rectangle

from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection
)

# ---------------------------------------
# 1. Configuration
# ---------------------------------------

MODEL_ID = "IDEA-Research/grounding-dino-tiny"

IMAGE_PATH = (
    "extracted_frames/entrance/entrance/"
    "frame_000025.00.jpg"
)

device = "cpu"

print("Running Grounding DINO on:", device)

# ---------------------------------------
# 2. Load model and processor
# ---------------------------------------

print("\nLoading Grounding DINO Tiny...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForZeroShotObjectDetection.from_pretrained(
    MODEL_ID
).to(device)

model.eval()

print("Grounding DINO loaded successfully!")

# ---------------------------------------
# 3. Load CCTV image
# ---------------------------------------

image = Image.open(IMAGE_PATH).convert("RGB")

print("\nImage loaded:", IMAGE_PATH)

# ---------------------------------------
# 4. Define objects to detect
# ---------------------------------------

TEXT_PROMPT = (
    "person. car. backpack. bicycle. motorcycle. "
    "bus. truck. handbag. suitcase."
)

inputs = processor(
    images=image,
    text=text_prompt,
    return_tensors="pt"
)

inputs = {
    key: value.to(device) if isinstance(value, torch.Tensor)
    else value
    for key, value in inputs.items()
}

# ---------------------------------------
# 5. Perform object detection
# ---------------------------------------

print("\nDetecting objects...")

with torch.inference_mode():
    outputs = model(**inputs)

# ---------------------------------------
# 6. Process detection results
# ---------------------------------------

results = processor.post_process_grounded_object_detection(
    outputs,
    inputs["input_ids"],
    threshold=0.35,
    text_threshold=0.25,
    target_sizes=[(image.height, image.width)]
)[0]

# ---------------------------------------
# 7. Display detection information
# ---------------------------------------

print("\n========== DETECTION RESULTS ==========")

fig, ax = plt.subplots(figsize=(12, 8))

ax.imshow(image)
ax.axis("off")

boxes = results["boxes"]
scores = results["scores"]
labels = results["text_labels"]

if len(boxes) == 0:

    print("No objects detected.")

else:

    for box, score, label in zip(boxes, scores, labels):

        x1, y1, x2, y2 = box.tolist()

        confidence = score.item()

        print(
            f"Object: {label} | "
            f"Score: {confidence:.3f} | "
            f"Box: {[round(x, 1) for x in box.tolist()]}"
        )

        # Draw bounding box
        rectangle = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor="red",
            facecolor="none"
        )

        ax.add_patch(rectangle)

        ax.text(
            x1,
            max(0, y1 - 8),
            f"{label}: {confidence:.2f}",
            color="white",
            fontsize=10,
            bbox=dict(facecolor="red", alpha=0.8)
        )

ax.set_title("Grounding DINO - CCTV Object Detection")

plt.tight_layout()
plt.show()

print("\nGrounding DINO detection completed!")
