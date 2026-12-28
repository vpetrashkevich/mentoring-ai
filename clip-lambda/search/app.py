"""AWS Lambda: image search by a text query (CLIP + S3 Vectors).

GET serves the page, POST {"query": "..."} returns the TOP_K images.
The index sample (FALLBACK_CANDIDATES photos, inside the place named in the query) is checked photo by photo
against CONFIDENCE_MIN; only if no photo reaches it, Bedrock looks at the whole sample (fallback.py).
"""

import json
import logging
from pathlib import Path
from typing import Any, NamedTuple

from common import aws, clip_encoder, config, vector_store
from search import fallback
from search import query as place_query  # "query" is the argument name in search()

logger = logging.getLogger()
config.setup_logging(config.LOG_LEVEL)

# --- Cold start: check the configuration and load the model once ---
config.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")
clip_encoder.warm_up_text()

PAGE = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
_s3 = aws.client("s3", signature_version="s3v4")


def lambda_handler(event: dict, context: Any) -> dict:
    if event.get("requestContext", {}).get("http", {}).get("method") == "GET":
        return {"statusCode": 200, "headers": {"Content-Type": "text/html; charset=utf-8"}, "body": PAGE}

    try:
        query = parse_query(event)
    except ValueError as exc:
        return response(400, {"error": str(exc)})

    try:
        found = search(query)
    except Exception:
        logger.exception("Failed to process query %r", query)
        return response(500, {"error": "Internal server error"})

    for result in found.results:
        result["url"] = presign(result["image"])
    logger.info("query=%r source=%s area=%r results=%s", query, found.source, found.area, [r["image"] for r in found.results])
    return response(200, {"query": query, "results": found.results, "source": found.source, "area": found.area,
                          "approximate": found.approximate, "low_confidence": not found.confident})


def parse_query(event: dict) -> str:
    """Extract the query from the event: body as a string (Function URL / API Gateway), a dict, or a direct call."""
    body = event.get("body", event) or {}
    if isinstance(body, str):
        body = json.loads(body)  # JSONDecodeError is a subclass of ValueError

    query = str(body.get("query", "")).strip()
    if not query:
        raise ValueError("Field 'query' is required")
    if len(query) > 200:
        raise ValueError("Query is too long")
    return query


class SearchResult(NamedTuple):
    results: list[dict]
    source: str         # "index" | "bedrock"
    confident: bool     # whether the index was confident
    area: str           # the area the search was limited to ("" if none)
    approximate: bool   # whether that area is only approximate


def search(query: str) -> SearchResult:
    """Find the photos for a query: first inside the place it names (if any), then ranked by what it asks for."""
    use_fallback = bool(config.FALLBACK_MODEL_ID)
    top_k = max(config.TOP_K, config.FALLBACK_CANDIDATES) if use_fallback else config.TOP_K
    results, area, approximate, bare, located = [], "", False, False, False
    subject = query   # what the photos are compared with: by the threshold and by Bedrock
    place = place_query.locate(query)
    if place:   # "castle in Japan": where first. Look for "castle" among the photos located in Japan, exact areas first
        what, candidate_areas, bare = place
        vector = clip_encoder.embed_text(what)
        for candidate in candidate_areas:
            located = True
            results = vector_store.query(vector, top_k, candidate["filter"])
            if results:
                area, approximate, subject = candidate["title"], candidate["approximate"], what
                break
        if located and not results:   # a real place with no photo in the index: nothing to show, not a search everywhere
            return SearchResult([], "index", False, "", False)
    if not located:   # no place in the query (or it is not one the geocoder knows): rank everything by the whole query
        bare = False
        results = vector_store.query(clip_encoder.embed_text(query), top_k)

    # Every photo of the sample (already inside the area, if there is one) must reach the similarity threshold itself.
    sample = results
    # A query that is only a place name ("Vietnam") has no "what": every photo inside the area is a match.
    matches = sample if bare else [r for r in sample if r["similarity"] >= config.CONFIDENCE_MIN]
    confident = bool(matches)
    results, source = (matches if use_fallback else sample), "index"
    if not confident and use_fallback and sample:   # nothing matched at all: Bedrock looks at the whole sample
        try:
            by_key = {r["image"]: r for r in sample}
            results = [by_key[key] for key in fallback.verify(subject, sample)]
            source = "bedrock"
        except Exception:
            logger.exception("Bedrock fallback failed, returning the index results")
            results = sample
    return SearchResult(results[: config.TOP_K], source, confident, area, approximate)


def presign(key: str) -> str:
    return _s3.generate_presigned_url(
        "get_object", Params={"Bucket": config.BUCKET_NAME, "Key": key}, ExpiresIn=900)


def response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }
