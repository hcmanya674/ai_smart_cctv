
import csv
import json
import numpy as np
from pathlib import Path
import textwrap
import torch
import open_clip
from PIL import Image
import matplotlib.pyplot as plt
from transformers import AutoProcessor, AutoModelForCausalLM, AutoModelForZeroShotObjectDetection
from matplotlib.patches import Rectangle
# ---------------------------------------
# 1. Project paths
# ---------------------------------------

METADATA_FILE = Path("metadata/frames.csv")
CACHE_FILE = Path("metadata/clip_embeddings.pt")

# ---------------------------------------
# Florence-2 image captioning
# ---------------------------------------

def generate_caption(image_path, processor, model):

    image = Image.open(image_path).convert("RGB")

    prompt = "<MORE_DETAILED_CAPTION>"

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=128,
            num_beams=3
        )

    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False
    )[0]

    result = processor.post_process_generation(
        generated_text,
        task=prompt,
        image_size=(image.width, image.height)
    )

    return result[prompt]
def detect_objects(image_path, processor, model):

    image = Image.open(image_path).convert("RGB")

    TEXT_PROMPT = (
      "person. car. backpack. bicycle. motorcycle. "
     "bus. truck. handbag. suitcase."
     )

    inputs = processor(
        images=image,
        text=TEXT_PROMPT,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device) if isinstance(value, torch.Tensor)
        else value
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=0.35,
        text_threshold=0.25,
        target_sizes=[(image.height, image.width)]
    )[0]

    return image, results
# ---------------------------------------
# 2. Select CPU or GPU
# ---------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Running on:", device)


# ---------------------------------------
# 3. Load CLIP model
# ---------------------------------------

print("\nLoading CLIP model...")

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device)
model.eval()

print("CLIP model loaded successfully!")


# ---------------------------------------
# 4. Read CCTV frame metadata
# ---------------------------------------

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        "metadata/frames.csv not found. Run extract_frames.py first."
    )

frames = []

with METADATA_FILE.open(
    "r", newline="", encoding="utf-8"
) as csv_file:

    reader = csv.DictReader(csv_file)

    for row in reader:

        frame_path = Path(row["frame_path"])

        if frame_path.exists():
            frames.append({
                "camera_name": row["camera_name"],
                "video_path": row["video_path"],
                "timestamp": float(row["timestamp_seconds"]),
                "frame_path": frame_path
            })

if not frames:
    raise RuntimeError("No valid extracted frames found.")

print(f"\nFound {len(frames)} CCTV frames.")


# ---------------------------------------
# 5. Generate or load saved embeddings
# ---------------------------------------


# Create a signature to check whether frames have changed
frame_signature = [
    (
        str(frame["frame_path"]),
        frame["frame_path"].stat().st_mtime_ns,
        frame["frame_path"].stat().st_size
    )
    for frame in frames
]

image_features = None

# Check whether saved embeddings are available
if CACHE_FILE.exists():

    print("\nChecking saved CLIP embeddings...")

    try:
        cached_data = torch.load(
            CACHE_FILE,
            map_location="cpu",
            weights_only=True
        )

        if cached_data["signature"] == frame_signature:

            image_features = cached_data["features"].to(device)

            print("Saved embeddings found!")
            print("Loading embeddings instead of processing images again.")

        else:
            print("CCTV frames have changed. Regenerating embeddings.")

    except Exception as error:
        print("Could not load cache:", error)
        print("Regenerating embeddings...")


# Generate embeddings if no valid cache exists
if image_features is None:

    image_features_list = []

    print("\nGenerating image embeddings...")

    with torch.no_grad():

        for index, frame in enumerate(frames, start=1):

            try:
                image = Image.open(
                    frame["frame_path"]
                ).convert("RGB")

                image_input = preprocess(image).unsqueeze(0).to(device)

                features = model.encode_image(image_input)

                features = features / features.norm(
                    dim=-1, keepdim=True
                )

                image_features_list.append(features)

                print(
                    f"Processed {index}/{len(frames)}: "
                    f"{frame['frame_path'].name}"
                )

            except Exception as error:
                print("Could not process:", frame["frame_path"])
                print("Reason:", error)

    if not image_features_list:
        raise RuntimeError("No CCTV frames could be processed.")

    image_features = torch.cat(
        image_features_list,
        dim=0
    )

    # Save embeddings on CPU to reuse in future runs
    torch.save(
        {
            "signature": frame_signature,
            "features": image_features.cpu()
        },
        CACHE_FILE
    )

    print("\nCLIP embeddings saved successfully!")

print(f"Total searchable frames: {len(frames)}")

# ---------------------------------------
# 6. Accept natural-language query
# ---------------------------------------

query = input(
    "\nEnter what you want to search in CCTV footage: "
).strip()

if not query:
    raise ValueError("Search query cannot be empty.")


# ---------------------------------------
# 7. Generate text embedding
# ---------------------------------------

text_tokens = tokenizer([query]).to(device)

with torch.no_grad():

    text_features = model.encode_text(text_tokens)

    text_features = text_features / text_features.norm(
        dim=-1, keepdim=True
    )


# ---------------------------------------
# 8. Calculate similarity
# ---------------------------------------

similarity_scores = (
    image_features @ text_features.T
).squeeze(1)

scores = similarity_scores.cpu().tolist()


# ---------------------------------------
# 9. Rank matching CCTV frames
# ---------------------------------------

results = sorted(
    zip(frames, scores),
    key=lambda item: item[1],
    reverse=True
)



# ---------------------------------------
# 10. Display top 5 matching CCTV images
# ---------------------------------------

TOP_K = 5

top_results = results[:TOP_K]

# ---------------------------------------
# Load Florence-2
# ---------------------------------------

print("\nLoading Florence-2 for caption generation...")

FLORENCE_MODEL = "microsoft/Florence-2-base"

florence_processor = AutoProcessor.from_pretrained(
    FLORENCE_MODEL,
    trust_remote_code=True
)

florence_model = AutoModelForCausalLM.from_pretrained(
    FLORENCE_MODEL,
    trust_remote_code=True
).to(device)

florence_model.eval()

print("Florence-2 loaded successfully!")
# ---------------------------------------
# Load Grounding DINO
# ---------------------------------------

print("\nLoading Grounding DINO Tiny...")

GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"

grounding_processor = AutoProcessor.from_pretrained(
    GROUNDING_MODEL
)

grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
    GROUNDING_MODEL
).to(device)

grounding_model.eval()

print("Grounding DINO loaded successfully!")
# ---------------------------------------
# Generate captions for top results
# ---------------------------------------

captions = []

for rank, (frame, score) in enumerate(top_results, start=1):

    print(f"\nGenerating caption for match {rank}...")

    caption = generate_caption(
        frame["frame_path"],
        florence_processor,
        florence_model
    )

    captions.append(caption)

    print("Florence-2:", caption)

# ---------------------------------------
# Run Grounding DINO on top 5 frames
# ---------------------------------------

detections = []

for rank, (frame, score) in enumerate(top_results, start=1):

    print(f"\nDetecting objects in match {rank}...")

    image, detection_results = detect_objects(
        frame["frame_path"],
        grounding_processor,
        grounding_model
    )

    detections.append((image, detection_results))

    boxes = detection_results["boxes"]
    scores = detection_results["scores"]
    labels = detection_results["text_labels"]

    if len(boxes) == 0:
        print("No objects detected.")

    else:
        for label, confidence in zip(labels, scores):

            print(
                f"Detected: {label} | "
                f"Score: {confidence.item():.3f}"
            )

print("\nGrounding DINO detection completed!")
# ---------------------------------------
# 11. Display compact CCTV search results
# ---------------------------------------

print("\n========== TOP CCTV SEARCH RESULTS ==========")

if top_results:

    fig = plt.figure(
    figsize=(15, 3.5 * len(top_results))
)

    grid = fig.add_gridspec(
        nrows=len(top_results),
        ncols=2,
        width_ratios=[1, 1.8],
        hspace=0.35,
        wspace=0.15
    )

    for index, ((frame, score), caption) in enumerate(
        zip(top_results, captions)
    ):

                # CCTV image with Grounding DINO bounding boxes

        ax_image = fig.add_subplot(grid[index, 0])

        image, detection_results = detections[index]

        ax_image.imshow(image)
        ax_image.axis("off")

        boxes = detection_results["boxes"]
        scores = detection_results["scores"]
        labels = detection_results["text_labels"]

        for box, confidence, label in zip(boxes, scores, labels):

            x1, y1, x2, y2 = box.tolist()

            confidence = confidence.item()

            rectangle = Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor="red",
                facecolor="none"
            )

            ax_image.add_patch(rectangle)

            ax_image.text(
                x1,
                max(0, y1 - 8),
                f"{label}: {confidence:.2f}",
                color="white",
                fontsize=8,
                bbox=dict(facecolor="red", alpha=0.8)
            )

        # Result information
        ax_text = fig.add_subplot(grid[index, 1])
        ax_text.axis("off")

        timestamp = frame["timestamp"]

        minutes = int(timestamp // 60)
        seconds = timestamp % 60

        short_caption = textwrap.shorten(
            caption,
            width=160,
            placeholder="..."
        )

        wrapped_caption = textwrap.fill(
            short_caption,
            width=95
        )
                # Get unique detected object labels
        detection_results = detections[index][1]

        detected_labels = list(dict.fromkeys(
            detection_results["text_labels"]
        ))

        detected_summary = (
            ", ".join(detected_labels)
            if detected_labels
            else "No objects detected"
        )
        information = (
            f"RANK {index + 1}\n\n"
            f"Camera: {frame['camera_name']}\n"
            f"Timestamp: {minutes:02d}:{seconds:05.2f}\n"
            f"CLIP Similarity: {score:.4f}\n"
            f"Detected Objects: {detected_summary}\n\n"
            f"Description: {wrapped_caption}"
        )

        ax_text.text(
            0.02,
            0.95,
            information,
            transform=ax_text.transAxes,
            fontsize=10,
            verticalalignment="top",
            linespacing=1.5
        )

        # Terminal output
        print(f"\nMatch {index + 1}")
        print(f"Camera: {frame['camera_name']}")
        print(f"Video: {frame['video_path']}")
        print(f"Timestamp: {timestamp:.2f} seconds")
        print(f"Similarity: {score:.4f}")
        print(f"Description: {short_caption}")
        print(f"Detected Objects: {detected_summary}")
    fig.suptitle(
        f"CCTV Search Results: {query}",
        fontsize=16,
        y=0.99
    )

    fig.subplots_adjust(
        top=0.94,
        bottom=0.04,
        left=0.04,
        right=0.98
    )

    plt.show()

else:
    print("No matching frames found.")

print("\nCCTV visual search completed!")
