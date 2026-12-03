
from pathlib import Path

import torch
import open_clip
from PIL import Image

# -----------------------------------
# 1. Select the image
# -----------------------------------

IMAGE_PATH = Path("test_images/sample.jpg")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

# -----------------------------------
# 2. Select CPU or GPU
# -----------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Running on:", device)

# -----------------------------------
# 3. Load the CLIP model
# -----------------------------------

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device)
model.eval()

print("CLIP model loaded successfully!")

# -----------------------------------
# 4. Load and preprocess the image
# -----------------------------------

image = Image.open(IMAGE_PATH).convert("RGB")

image_input = preprocess(image).unsqueeze(0).to(device)

# -----------------------------------
# 5. Give text descriptions
# -----------------------------------

descriptions = [
    "A person walking near a building",
    "A car parked in a parking area",
    "A person sitting at a desk",
    "A group of people standing together",
    "A person entering a building",
    "An empty road with no people"
]

text_tokens = tokenizer(descriptions).to(device)

# -----------------------------------
# 6. Generate image and text features
# -----------------------------------

with torch.no_grad():
    image_features = model.encode_image(image_input)
    text_features = model.encode_text(text_tokens)

# -----------------------------------
# 7. Normalize the features
# -----------------------------------

image_features /= image_features.norm(
    dim=-1, keepdim=True
)

text_features /= text_features.norm(
    dim=-1, keepdim=True
)

# -----------------------------------
# 8. Calculate similarity
# -----------------------------------

similarity = (image_features @ text_features.T)[0]

# -----------------------------------
# 9. Display ranked results
# -----------------------------------

scores = similarity.cpu().tolist()

results = sorted(
    zip(descriptions, scores),
    key=lambda item: item[1],
    reverse=True
)

print("\nImage search results:")
print("------------------------------")

for description, score in results:
    print(f"{description}: {score:.4f}")
