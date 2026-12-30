"""Reading the S3 Vectors index: the nearest photos, inside an area if there is one. The search uses only this module."""

from common import aws, config
from common.area import Area

_client = aws.client("s3vectors", config.VECTOR_REGION, max_attempts=10)
_index = {"vectorBucketName": config.VECTOR_BUCKET, "indexName": config.VECTOR_INDEX}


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
    if "lat" in metadata and "lon" in metadata:   # exact here; search/app.py rounds them before they leave the service
        result["lat"], result["lon"] = metadata["lat"], metadata["lon"]
    return result
