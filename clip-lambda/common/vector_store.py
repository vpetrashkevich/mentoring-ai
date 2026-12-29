"""Working with the S3 Vectors index."""

from common import aws, config
from common.area import Area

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


def _eq(field: str, value: str) -> dict:
    return {field: {"$eq": value}}


def _box(box: tuple[float, float, float, float]) -> dict:
    west, south, east, north = box
    return {"$and": [{"lat": {"$gte": south}}, {"lat": {"$lte": north}}, {"lon": {"$gte": west}}, {"lon": {"$lte": east}}]}


def area_filter(area: Area) -> dict:
    """The S3 Vectors filter on the stored place fields (country, region, locality, lat, lon) for an area."""
    if area.alternatives:
        filters = [area_filter(a) for a in area.alternatives]
        return filters[0] if len(filters) == 1 else {"$or": filters}
    clauses = []
    if area.country:
        clauses.append(_eq("country", area.country) if isinstance(area.country, str) else {"country": {"$in": list(area.country)}})
    if area.region:
        clauses.append(_eq("region", area.region))
    if area.locality:
        clauses.append(_eq("locality", area.locality))
    if area.box:
        clauses.append(_box(area.box))
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def query(vector: list[float], top_k: int = 5, area: Area | None = None) -> list[dict]:
    """Nearest photos, inside the area if there is one."""
    options = {"filter": area_filter(area)} if area else {}
    response = _client.query_vectors(
        **_index,
        queryVector={"float32": vector},
        topK=top_k,
        returnDistance=True,
        returnMetadata=True,
        **options,
    )
    return [_result(v) for v in response["vectors"]]


def _result(vector: dict) -> dict:
    metadata = vector.get("metadata", {})
    result = {"image": vector["key"], "similarity": 1 - vector["distance"], "place": metadata.get("place", "")}
    if metadata.get("country"):
        result["country"] = metadata["country"]
    if "lat" in metadata and "lon" in metadata:   # rounded to 3 decimals (about 100 m): the URL is public
        result["lat"], result["lon"] = round(metadata["lat"], 3), round(metadata["lon"], 3)
    return result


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
                found[vector["key"]] = {k: metadata[k] for k in ("lat", "lon", "country", "region", "locality", "place") if k in metadata}
    return found


def delete_vectors(keys: list[str]) -> None:
    for start in range(0, len(keys), config.MAX_VECTORS_PER_CALL):
        _client.delete_vectors(**_index, keys=keys[start : start + config.MAX_VECTORS_PER_CALL])
