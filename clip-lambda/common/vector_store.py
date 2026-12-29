"""Writing to and managing the S3 Vectors index (the search reads it with common/vector_query.py)."""

from common import aws, config

_client = aws.client("s3vectors", config.VECTOR_REGION, max_attempts=10)
_index = {"vectorBucketName": config.VECTOR_BUCKET, "indexName": config.VECTOR_INDEX}


def put_vectors(records: list[dict]) -> None:
    """Write vectors in chunks of 500. Existing keys are overwritten."""
    for start in range(0, len(records), config.MAX_VECTORS_PER_CALL):
        _client.put_vectors(**_index, vectors=records[start : start + config.MAX_VECTORS_PER_CALL])


def existing_keys() -> set[str]:
    """Keys of all vectors already written to the index."""
    keys, options = set(), {}
    while True:   # by hand, not with a paginator: a paginator would keep the client from before a credentials retry
        page = _client.list_vectors(**_index, **options)
        keys.update(vector["key"] for vector in page.get("vectors", []))
        if not page.get("nextToken"):
            return keys
        options = {"nextToken": page["nextToken"]}


def get_records(keys: list[str]) -> list[dict]:
    """Full records (vector + metadata) for the keys, in the shape put_vectors takes."""
    response = _client.get_vectors(**_index, keys=keys, returnData=True, returnMetadata=True)
    return [{"key": v["key"], "data": v["data"], "metadata": v.get("metadata", {})} for v in response["vectors"]]


def get_geo(keys: list[str]) -> dict[str, dict]:
    """Places already stored for these keys, so indexing a photo again does not erase them."""
    found = {}
    for start in range(0, len(keys), 100):
        response = _client.get_vectors(**_index, keys=keys[start : start + 100], returnMetadata=True)
        for vector in response["vectors"]:
            metadata = vector.get("metadata", {})
            if "lat" in metadata:
                found[vector["key"]] = {k: metadata[k] for k in config.PLACE_FIELDS if k in metadata}
    return found


def delete_vectors(keys: list[str]) -> None:
    for start in range(0, len(keys), config.MAX_VECTORS_PER_CALL):
        _client.delete_vectors(**_index, keys=keys[start : start + config.MAX_VECTORS_PER_CALL])
