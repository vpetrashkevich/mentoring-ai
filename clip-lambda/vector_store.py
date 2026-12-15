"""Работа с индексом S3 Vectors."""

import boto3
from botocore.config import Config

import config


_client = boto3.client(
    "s3vectors",
    region_name=config.VECTOR_REGION,
    config=Config(retries={"mode": "standard", "max_attempts": 10}),
)
_index = {"vectorBucketName": config.VECTOR_BUCKET, "indexName": config.VECTOR_INDEX}


def put_vectors(records: list[dict]) -> None:
    """Записывает векторы, нарезая по 500. Существующие ключи перезаписываются."""
    for start in range(0, len(records), config.MAX_VECTORS_PER_CALL):
        _client.put_vectors(**_index, vectors=records[start : start + config.MAX_VECTORS_PER_CALL])


def existing_keys() -> set[str]:
    """Ключи всех векторов, уже записанных в индекс."""
    keys = set()
    for page in _client.get_paginator("list_vectors").paginate(**_index):
        keys.update(vector["key"] for vector in page.get("vectors", []))
    return keys


def query(vector: list[float], top_k: int = 5) -> list[dict]:
    response = _client.query_vectors(
        **_index,
        queryVector={"float32": vector},
        topK=top_k,
        returnDistance=True,
    )
    return [{"image": v["key"], "similarity": 1 - v["distance"]} for v in response["vectors"]]


def delete_vectors(keys: list[str]) -> None:
    for start in range(0, len(keys), config.MAX_VECTORS_PER_CALL):
        _client.delete_vectors(**_index, keys=keys[start : start + config.MAX_VECTORS_PER_CALL])
