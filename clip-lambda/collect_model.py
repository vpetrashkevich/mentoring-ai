"""Скачивает модель CLIP с HuggingFace Hub и сохраняет её в локальную папку.

Используется на этапе сборки образа:
    MODEL_ID   — id модели на Hub (например, openai/clip-vit-base-patch32)
    MODEL_PATH — куда сохранить (в рантайме app.py грузит модель отсюда)
"""

import os

from transformers import CLIPModel, CLIPProcessor

model_id = os.environ["MODEL_ID"]
model_path = os.environ["MODEL_PATH"]

print(f"Downloading {model_id} -> {model_path}")
CLIPModel.from_pretrained(model_id).save_pretrained(model_path)
CLIPProcessor.from_pretrained(model_id).save_pretrained(model_path)
print("Model saved successfully")
