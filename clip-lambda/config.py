"""Конфигурация из переменных окружения.

Здесь значения только читаются. Обязательность проверяет каждый handler сам,
через require(), потому что поиску и индексатору нужны разные переменные.
"""

import os

MODEL_PATH = os.environ.get("MODEL_PATH", "openai/clip-vit-base-patch32")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
MODEL_ID = os.environ.get("MODEL_ID", MODEL_PATH)

# Бакет с картинками
BUCKET_NAME = os.environ.get("BUCKET_NAME", "")
S3_PREFIX = os.environ.get("S3_PREFIX", "")

# Поиск
TOP_K = int(os.environ.get("TOP_K", "5"))

# S3 Vectors (понадобятся на шагах 3–4)
VECTOR_REGION = os.environ.get("VECTOR_REGION") or os.environ.get("AWS_REGION")
VECTOR_BUCKET = os.environ.get("VECTOR_BUCKET", "")
VECTOR_INDEX = os.environ.get("VECTOR_INDEX", "")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))

CONFIDENCE_MIN = float(os.environ.get("CONFIDENCE_MIN", "0.27"))
FALLBACK_MODEL_ID = os.environ.get("FALLBACK_MODEL_ID", "")   # empty = fallback off (base amazon.nova-lite-v1:0)
FALLBACK_CANDIDATES = int(os.environ.get("FALLBACK_CANDIDATES", "6"))
BEDROCK_REGION = os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION")

MAX_VECTORS_PER_CALL = 500
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")



def require(*names: str) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")