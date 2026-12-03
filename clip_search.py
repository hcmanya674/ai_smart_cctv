
from pathlib import Path

import torch
import open_clip
from PIL import Image

# 1. Image folder
IMAGE_FOLDER = Path("test_images")

# 2. Select device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", device)

# 3. Load CLIP model
print("Loading CLIP model...")

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79K"
)

tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device)
model.eval()

print("Model loaded successfully!")

# 4. Read all image files
supported_formats = {".jpg", ".jpeg", ".png"}

image_paths = sorted(
    path for path in IMAGE_FOLDER.iterdir()
    if path.is_file() and path.suffix.lower() in supported_formats
)

if not image_paths:
    raise FileNotFoundError("No images found in test_images folder.")

# 5. Generate image embeddings
image_features = []
valid_image_paths = []

print("\nProcessing images...")

with torch.no_grad():
    for image_path in image_paths:

        try:
            image = Image.open(image_path).convert("RGB")
            image_input = preprocess(image).unsqueeze(0).to(device)

            features = model.encode_image(image_input)

            features = features / features.norm(
                dim=-1, keepdim=True
            )

            image_features.append(features)
            valid_image_paths.append(image_path)

            print("Processed:", image_path.name)

        except Exception as error:
            print("Could not process:", image_path.name)
            print("Reason:", error)

if not image_features:
    raise RuntimeError("No valid images could be processed.")

# Combine all image embeddings
image_features = torch.cat(image_features, dim=0)

# 6. Take search query from user
query = input("\nEnter your search query: ")

# 7. Convert query into text embedding
text_tokens = tokenizer([query]).to(device)

with torch.no_grad():
    text_features = model.encode_text(text_tokens)

    text_features = text_features / text_features.norm(
        dim=-1, keepdim=True
    )

# 8. Calculate similarity
similarity_scores = (
    image_features @ text_features.T
).squeeze(1)

# 9. Sort images by similarity
scores = similarity_scores.cpu().tolist()

results = sorted(
    zip(valid_image_paths, scores),
    key=lambda item: item[1],
    reverse=True
)

# 10. Display results
print("\nSEARCH RESULTS")
print("-----------------------------")

for image_path, score in results:
    print(f"Image: {image_path.name}")
    print(f"Similarity: {score:.4f}")
    print("-----------------------------")
