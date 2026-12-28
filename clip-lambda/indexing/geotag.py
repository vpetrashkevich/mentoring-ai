"""Where a photo was taken, worked out while indexing. Sources, most trusted first:
1. GPS written into the photo's EXIF by the camera -> reverse geocoded into a place name (Location Service).
2. The Google Landmarks v2 dataset: the photo's file name is the dataset id, and the table built by
   geo/enrich_index.py says which landmark it shows and where that is (Wikidata coordinates, else the geocoder).
3. A landmark name in the S3 object metadata (upload with: aws s3 cp x.jpg s3://bucket/ --metadata landmark="Nagoya Castle")
   -> searched as a point of interest (Location Service).
No place is better than a wrong one, so unsure answers are dropped (see by_name).
"""

import json
import logging
import re
import unicodedata
from functools import lru_cache
from pathlib import PurePosixPath

import boto3
from botocore.config import Config

from common import config

logger = logging.getLogger(__name__)

_places = boto3.client("geo-places", region_name=config.PLACES_REGION,
                       config=Config(read_timeout=5, retries={"mode": "standard", "max_attempts": 5}))
_s3 = boto3.client("s3")
WORLD = [-180, -85, 180, 85]


def words(text: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return {w for w in re.split(r"\W+", plain) if len(w) >= 4}


@lru_cache(maxsize=2048)   # a failed call raises and is not cached
def by_name(name: str) -> dict | None:
    """Place of a landmark name, or None. Only a point of interest whose title shares at least half of the
    name's words is trusted ("Brenner railway" -> a driving school "Autoskola Renner" is dropped)."""
    # IntendedUse=Storage is required to keep the result (here: in the index metadata).
    items = _places.search_text(QueryText=name, MaxResults=1, IntendedUse="Storage", Language="en",
                                Filter={"BoundingBox": WORLD})["ResultItems"]
    if not items or items[0]["PlaceType"] != "PointOfInterest":
        return None
    item = items[0]
    wanted = words(name)
    if wanted and len(wanted & words(item["Title"])) / len(wanted) < 0.5:
        return None
    lon, lat = item["Position"]
    return {"lat": lat, "lon": lon, "place": item["Title"][:80], **_admin(item.get("Address", {}))}


def _admin(address: dict) -> dict:
    """Country code, region and city names of an address (the fields area search filters on); empty ones are left out."""
    fields = {"country": address.get("Country", {}).get("Code2", ""),
              "region": address.get("Region", {}).get("Name", ""), "locality": address.get("Locality", "")}
    return {name: value[:80] for name, value in fields.items() if value} | {"country": fields["country"]}


def by_position(lat: float, lon: float) -> dict:
    """Place name for a GPS point. Over open sea the name is empty, the point itself is still kept."""
    items = _places.reverse_geocode(QueryPosition=[lon, lat], MaxResults=1, IntendedUse="Storage",
                                    Language="en")["ResultItems"]
    address = items[0].get("Address", {}) if items else {}
    place = ", ".join(part for part in (address.get("Locality"), address.get("Country", {}).get("Name")) if part)
    return {"lat": lat, "lon": lon, "place": place[:80], **_admin(address)}


@lru_cache(maxsize=1)   # loaded on the first photo of a container; a failed load raises and is retried next time
def _dataset_table() -> dict:
    bucket, _, key = config.DATASET_PLACES.removeprefix("s3://").partition("/")
    return json.loads(_s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def by_dataset(key: str) -> dict | None:
    """Place of a Google Landmarks v2 photo (its file name is the dataset id), None if it is not in the table."""
    if not config.DATASET_PLACES:
        return None
    table = _dataset_table()
    place = table["landmarks"].get(table["photos"].get(PurePosixPath(key).stem))
    return {field: place[field] for field in ("lat", "lon", "place", "country", "region", "locality") if field in place} if place else None


def _degrees(dms) -> float:
    degrees, minutes, seconds = (float(x) for x in dms)
    return degrees + minutes / 60 + seconds / 3600


def position_from_gps(gps: dict) -> tuple[float, float] | None:
    """(lat, lon) from an EXIF GPS block (tags 1-4), None if it is missing, damaged or out of range."""
    try:
        lat = _degrees(gps[2]) * (-1 if gps[1] == "S" else 1)
        lon = _degrees(gps[4]) * (-1 if gps[3] == "W" else 1)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    # (0, 0) is what cameras without a fix often write
    return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0, 0) else None


def locate_photo(key: str, image) -> dict | None:
    """Place of a photo opened by image_store.load_image, from the first source that knows it (see the top of this file).
    A failure of Location Service or of the table gives None: indexing must not stop because of it."""
    try:
        position = position_from_gps(image.info.get("exif_gps") or {})
        if position:
            return by_position(*position)
        try:
            if place := by_dataset(key):
                return place
        except Exception:   # an unreadable table must not hide an explicit landmark name (the GPS source above does not fall through: it is more trusted)
            logger.exception("Dataset table lookup failed, trying the landmark name")
        name = (image.info.get("s3_metadata") or {}).get("landmark")
        return by_name(name) if name else None
    except Exception:
        logger.exception("Place lookup failed, indexing the photo without a place")
        return None
