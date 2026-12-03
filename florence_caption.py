
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

# --------------------------------
# 1. Configuration
# --------------------------------

MODEL_ID = "microsoft/Florence-2-base"

IMAGE_PATH = "test_images/person.jpg"

device = "cpu"

print("Running Florence-2 on:", device)

# --------------------------------
# 2. Load model and processor
# --------------------------------

print("\nLoading Florence-2 model...")

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
).to(device)

model.eval()

print("Florence-2 loaded successfully!")

# --------------------------------
# 3. Load CCTV image
# --------------------------------

image = Image.open(IMAGE_PATH).convert("RGB")

print("\nImage loaded:", IMAGE_PATH)

# --------------------------------
# 4. Generate image caption
# --------------------------------

prompt = "<MORE_DETAILED_CAPTION>"

inputs = processor(
    text=prompt,
    images=image,
    return_tensors="pt"
)

inputs = {
    key: value.to(device) if isinstance(value, torch.Tensor) else value
    for key, value in inputs.items()
}

print("\nGenerating image description...")

with torch.inference_mode():
    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=128,
        num_beams=3
    )

# --------------------------------
# 5. Decode result
# --------------------------------

generated_text = processor.batch_decode(
    generated_ids,
    skip_special_tokens=False
)[0]

result = processor.post_process_generation(
    generated_text,
    task=prompt,
    image_size=(image.width, image.height)
)

print("\n========== FLORENCE-2 RESULT ==========")
print(result)
print("\nFlorence-2 captioning completed!")
