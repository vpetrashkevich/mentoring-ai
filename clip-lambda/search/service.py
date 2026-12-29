"""The search policy, without HTTP: where first, then what.

"castle in Japan": look for "castle" among the photos located in Japan (the first area that has photos wins), then keep
the photos that reach CONFIDENCE_MIN; if none does, Bedrock looks at the whole sample (fallback.py).
"""

import io
import logging
from typing import NamedTuple

from common import clip_encoder, config, image_store, vector_query
from search import fallback
from search import query as place_query  # "query" is the argument name in search()

logger = logging.getLogger(__name__)


class SearchResult(NamedTuple):
    results: list[dict]
    source: str         # "index" | "bedrock"
    confident: bool     # whether the index was confident
    area: str           # the area the search was limited to ("" if none)
    approximate: bool   # whether that area is only approximate


def load_jpeg(key: str) -> bytes:
    """The photo as Bedrock gets it: at most 1024 px, JPEG quality 85, no EXIF (so no GPS leaves the account)."""
    image = image_store.load_image(config.BUCKET_NAME, key).pixels
    image.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def search_in_areas(vector: list[float], candidate_areas, top_k: int, index) -> tuple[list[dict], str, bool, bool]:
    """(results, area title, approximate, located): the photos of the first area that has any. located is False when
    there was no area at all (the place is unknown); True with no results means a real place without photos."""
    located = False
    for candidate in candidate_areas:
        located = True
        results = index.query(vector, top_k, candidate)
        if results:
            return results, candidate.title, candidate.approximate, True
    return [], "", False, located


def apply_threshold(sample: list[dict], bare: bool) -> list[dict]:
    """Every photo of the sample (already inside the area, if there is one) must reach CONFIDENCE_MIN itself.
    A query that is only a place name ("Vietnam") has no "what": every photo inside the area is a match."""
    return sample if bare else [r for r in sample if r["similarity"] >= config.CONFIDENCE_MIN]


def verify_with_bedrock(subject: str, sample: list[dict], judge) -> tuple[list[dict], str]:
    """Bedrock picks the matching photos of the sample; if it fails, the index sample is returned as it is."""
    try:
        by_key = {r["image"]: r for r in sample}
        return [by_key[key] for key in judge.verify(subject, sample, load_jpeg)], "bedrock"
    except Exception:
        logger.exception("Bedrock fallback failed, returning the index results")
        return sample, "index"


def search(query: str, *, index=vector_query, encoder=clip_encoder, judge=fallback, locate=place_query.locate) -> SearchResult:
    """Find the photos for a query: first inside the place it names (if any), then ranked by what it asks for.
    The parts it works with are parameters (index: query(); encoder: embed_text(); judge: verify(); locate) so tests can pass fakes."""
    use_fallback = bool(config.FALLBACK_MODEL_ID)
    top_k = max(config.TOP_K, config.FALLBACK_CANDIDATES) if use_fallback else config.TOP_K
    area, approximate, bare, located = "", False, False, False
    subject = query   # what the photos are compared with: by the threshold and by Bedrock
    place = locate(query)
    if place:   # "castle in Japan": where first. Look for "castle" among the photos located in Japan, exact areas first
        what, candidate_areas, bare = place
        results, area, approximate, located = search_in_areas(encoder.embed_text(what), candidate_areas, top_k, index)
        if located and not results:   # a real place with no photo in the index: nothing to show, not a search everywhere
            return SearchResult([], "index", False, "", False)
        if located:
            subject = what
    if not located:   # no place in the query (or it is not one the geocoder knows): rank everything by the whole query
        bare = False
        results = index.query(encoder.embed_text(query), top_k)

    sample = results
    matches = apply_threshold(sample, bare)
    confident = bool(matches)
    results, source = (matches if use_fallback else sample), "index"
    if not confident and use_fallback and sample:   # nothing matched at all: Bedrock looks at the whole sample
        results, source = verify_with_bedrock(subject, sample, judge)
    return SearchResult(results[: config.TOP_K], source, confident, area, approximate)
