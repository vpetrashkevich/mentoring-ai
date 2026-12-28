"""Download the CLIP model from the HuggingFace Hub and save it to a local folder.

Used at image build time:
    MODEL_ID   - model id on the Hub (for example, openai/clip-vit-base-patch32)
    MODEL_PATH - where to save it (at runtime common/clip_encoder.py loads the model from here)
"""

import os

from transformers import CLIPModel, CLIPProcessor

model_id = os.environ["MODEL_ID"]
model_path = os.environ["MODEL_PATH"]

print(f"Downloading {model_id} -> {model_path}")
CLIPModel.from_pretrained(model_id).save_pretrained(model_path)
CLIPProcessor.from_pretrained(model_id).save_pretrained(model_path)
print("Model saved successfully")
