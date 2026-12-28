"""Configuration from environment variables.

Values are only read here. Each handler checks which ones are mandatory with
require(), because search and the indexer need different variables.
"""

import os

MODEL_PATH = os.environ.get("MODEL_PATH", "openai/clip-vit-base-patch32")
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
MODEL_ID = os.environ.get("MODEL_ID", MODEL_PATH)

# Bucket with the images
BUCKET_NAME = os.environ.get("BUCKET_NAME", "")
S3_PREFIX = os.environ.get("S3_PREFIX", "")

# Search
TOP_K = int(os.environ.get("TOP_K", "5"))

# S3 Vectors
VECTOR_REGION = os.environ.get("VECTOR_REGION") or os.environ.get("AWS_REGION")
VECTOR_BUCKET = os.environ.get("VECTOR_BUCKET", "")
VECTOR_INDEX = os.environ.get("VECTOR_INDEX", "")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))

CONFIDENCE_MIN = float(os.environ.get("CONFIDENCE_MIN", "0.27"))
FALLBACK_MODEL_ID = os.environ.get("FALLBACK_MODEL_ID", "")   # empty = fallback off (base amazon.nova-lite-v1:0)
FALLBACK_CANDIDATES = int(os.environ.get("FALLBACK_CANDIDATES", "10"))   # photos taken from the index per search; Bedrock sees all of them
BEDROCK_REGION = os.environ.get("BEDROCK_REGION") or os.environ.get("AWS_REGION")
PLACES_REGION = os.environ.get("PLACES_REGION") or os.environ.get("AWS_REGION")   # Amazon Location Service (geo-places)
DATASET_PLACES = os.environ.get("DATASET_PLACES", "")   # s3://bucket/key of the table built by geo/enrich_index.py; empty = not used

QUEUE_URL = os.environ.get("QUEUE_URL", "")   # index queue; only the ECS worker reads it

MAX_VECTORS_PER_CALL = 500
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")



def require(*names: str) -> None:
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")