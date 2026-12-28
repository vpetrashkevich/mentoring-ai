"""Places for the Google Landmarks v2 photos in the image bucket, taken from the dataset itself.

The dataset has no coordinates, but every landmark is a Wikimedia Commons category, and Wikidata usually knows
where it is (property P625, or the one of the category's main topic P301). For each landmark of our photos:
  1. coordinates from Wikidata, with the country from Location Service (ReverseGeocode);
  2. otherwise the landmark name searched with Location Service (geotag.by_name, less reliable).
The result is a small table "photo id -> landmark -> place", saved to geo/dataset_places.json and to the ML data
bucket (the indexer reads it, see DATASET_PLACES in config.py), and written into the metadata of the photos
that are already in the vector index.

    python -I geo/enrich_index.py --limit 20     # first 20 landmarks only: print them, change nothing
    python -I geo/enrich_index.py                # build the table, upload it, update the index
    python -I geo/enrich_index.py --skip-index   # build and upload only

Needs the GLDv2 files train.csv and train_label_to_category.csv in --meta-dir (BUCKET_NAME is read from .env).
Wikimedia is asked politely: 50 titles per call, answers cached in geo/wikidata.json.
"""

import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")   # does not override variables that are already set
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.stdout.reconfigure(encoding="utf-8")

import boto3  # noqa: E402
import build_queries as gld  # noqa: E402  (list_keys, rows, landmark_name)
from indexing import geotag  # noqa: E402  (these need the environment loaded above)
from common import config, vector_store  # noqa: E402

TABLE = ROOT / "geo" / "dataset_places.json"
WIKIDATA_CACHE = ROOT / "geo" / "wikidata.json"
CAPTIONS = ROOT / "train" / "captions.jsonl"
UPLOAD_KEY = "geo/dataset_places.json"
COMMONS = "https://commons.wikimedia.org/w/api.php"
WIKIDATA = "https://www.wikidata.org/w/api.php"
USER_AGENT = {"User-Agent": "landmark-places-builder/0.1 (one-off batch job)"}


def api(url: str, **params) -> dict:
    request = urllib.request.Request(url + "?" + urllib.parse.urlencode({**params, "format": "json"}), headers=USER_AGENT)
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(request, timeout=30))
        except urllib.error.HTTPError as error:   # 429: wait as long as the server asks
            if attempt == 5 or error.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(int(error.headers.get("Retry-After", 30)))
        except OSError:
            if attempt == 5:
                raise
            time.sleep(10)


def commons_title(category_url: str) -> str:
    return "Category:" + urllib.parse.unquote(category_url.rsplit("Category:", 1)[1]).replace("_", " ")


def wikidata_items(titles: list[str]) -> dict[str, str]:
    """Commons category title -> Wikidata item id (redirects and title normalisation are followed)."""
    found = {}
    for chunk in batched(titles, 50):
        result = api(COMMONS, action="query", prop="pageprops", ppprop="wikibase_item", redirects=1,
                     titles="|".join(chunk))["query"]
        moved = {m["from"]: m["to"] for m in result.get("normalized", []) + result.get("redirects", [])}
        item_of = {p["title"]: p.get("pageprops", {}).get("wikibase_item") for p in result["pages"].values()}
        for title in chunk:
            final = title
            for _ in range(2):   # normalised, then redirected
                final = moved.get(final, final)
            if item_of.get(final):
                found[title] = item_of[final]
    return found


def entities(ids: set[str]) -> dict[str, dict]:
    found = {}
    for chunk in batched(sorted(ids), 50):
        found.update(api(WIKIDATA, action="wbgetentities", ids="|".join(chunk), props="claims", languages="en")["entities"])
    return found


def coordinates(entity: dict) -> tuple[float, float] | None:
    for claim in entity.get("claims", {}).get("P625", []):
        value = claim["mainsnak"].get("datavalue", {}).get("value", {})
        if value.get("globe", "").endswith("/Q2"):   # Q2 = Earth
            return value["latitude"], value["longitude"]
    return None


def wikidata_coordinates(titles: list[str]) -> dict[str, tuple[float, float] | None]:
    cache = json.loads(WIKIDATA_CACHE.read_text(encoding="utf-8")) if WIKIDATA_CACHE.exists() else {}
    todo = [t for t in titles if t not in cache]
    print(f"{len(titles)} categories, {len(titles) - len(todo)} cached, {len(todo)} to ask Wikidata")
    for chunk in batched(todo, 100):   # the cache is saved after every chunk: an interrupted run continues
        item_of = wikidata_items(list(chunk))
        items = entities(set(item_of.values()))
        topic_of = {}
        for title, q in item_of.items():
            if place := coordinates(items.get(q, {})):
                cache[title] = place
            elif topic := items.get(q, {}).get("claims", {}).get("P301"):   # the category's main topic
                topic_of[title] = topic[0]["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
        topics = entities({q for q in topic_of.values() if q})
        for title, q in topic_of.items():
            if q and (place := coordinates(topics.get(q, {}))):
                cache[title] = place
        for title in chunk:
            cache.setdefault(title, None)
        WIKIDATA_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"  asked Wikidata about {len(cache)} categories so far")
        time.sleep(2)
    return {t: tuple(cache[t]) if cache[t] else None for t in titles}


def place_of(name: str, position: tuple[float, float] | None) -> dict | None:
    if position:
        try:
            admin = geotag.by_position(*position)
        except Exception:   # country, region and city are a nicety, the coordinates are what matters
            admin = {}
        return {"lat": position[0], "lon": position[1], "place": name[:80], "country": admin.get("country", ""),
                **{k: admin[k] for k in ("region", "locality") if k in admin}, "source": "wikidata"}
    found = geotag.by_name(name)
    return {**found, "source": "geocoder"} if found else None


def build_table(meta_dir: Path, bucket: str, limit: int) -> dict:
    key_of = {Path(k).stem: k for k in gld.list_keys(bucket)}
    landmark_of = {r["id"]: r["landmark_id"] for r in gld.rows(meta_dir / "train.csv") if r["id"] in key_of}
    category = {r["landmark_id"]: r["category"] for r in gld.rows(meta_dir / "train_label_to_category.csv")}
    landmarks = sorted({lm for lm in landmark_of.values() if lm in category})
    if limit:
        landmarks = landmarks[:limit]
    titles = {lm: commons_title(category[lm]) for lm in landmarks}
    names = {lm: gld.landmark_name(category[lm]) for lm in landmarks}
    wiki = wikidata_coordinates(list(titles.values()))
    with ThreadPoolExecutor(5) as pool:
        places = list(pool.map(lambda lm: place_of(names[lm], wiki[titles[lm]]), landmarks))
    return {"photos": {i: lm for i, lm in landmark_of.items() if lm in titles},
            "landmarks": dict(zip(landmarks, places))}


def write_index(table: dict) -> int:
    rows = [json.loads(line) for line in CAPTIONS.read_text(encoding="utf-8").splitlines()]
    place_of_key = {}
    for row in rows:
        landmark = table["photos"].get(Path(row["key"]).stem)
        if landmark and table["landmarks"].get(landmark):
            place_of_key[row["key"]] = {k: v for k, v in table["landmarks"][landmark].items()
                                        if k in ("lat", "lon", "place", "country", "region", "locality") and v != ""}
    written = 0
    for chunk in batched(place_of_key, 100):
        records = vector_store.get_records(list(chunk))
        for record in records:
            record["metadata"].update(place_of_key[record["key"]])
        vector_store.put_vectors(records)
        written += len(records)
        print(f"index updated: {written} / {len(place_of_key)}")
    return written


def add_regions(table: dict) -> int:
    """Fill region and locality (and a missing country) of landmarks that have coordinates, with ReverseGeocode.
    A failed call leaves the landmark as it was; run again to retry. Returns how many landmarks were completed."""
    todo = [p for p in table["landmarks"].values() if p and not p.get("admin")]

    def fill(place: dict) -> bool:
        try:
            admin = geotag.by_position(place["lat"], place["lon"])
        except Exception as error:
            print("  failed:", place["place"][:40].encode("ascii", "replace").decode(), error)
            return False
        place.update({k: admin[k] for k in ("region", "locality") if k in admin})
        place["country"] = place.get("country") or admin.get("country", "")
        place["admin"] = True   # looked up, even when the point has neither region nor city (open sea)
        return True

    with ThreadPoolExecutor(5) as pool:
        return sum(pool.map(fill, todo))


def upload(path: Path) -> str:
    stack = boto3.client("cloudformation", region_name="eu-north-1").describe_stacks(StackName="clip-storage")["Stacks"][0]
    bucket = {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}["MlDataBucketName"]
    boto3.client("s3", region_name="eu-north-1").upload_file(str(path), bucket, UPLOAD_KEY)
    return f"s3://{bucket}/{UPLOAD_KEY}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta-dir", type=Path, default=Path(tempfile.gettempdir()) / "gldv2")
    parser.add_argument("--limit", type=int, default=0, help="only the first N landmarks; prints them, changes nothing")
    parser.add_argument("--skip-index", action="store_true", help="build and upload the table, leave the index alone")
    parser.add_argument("--regions", action="store_true",
                        help="keep the built table, add region and city to every landmark (ReverseGeocode), upload, update the index")
    args = parser.parse_args()

    needed = ["BUCKET_NAME"] + ([] if args.skip_index or args.limit else ["VECTOR_BUCKET", "VECTOR_INDEX"])
    try:
        config.require(*needed)   # in .env or in the environment
    except RuntimeError as exc:
        sys.exit(f"{exc}. Put them in {ROOT / '.env'} or export them.")

    if args.regions:
        table = json.loads(TABLE.read_text(encoding="utf-8"))
        print(f"landmarks completed with region / city: {add_regions(table)}")
        TABLE.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
        print("uploaded to", upload(TABLE))
        if not args.skip_index:
            print(f"photos updated in the index: {write_index(table)}")
        sys.exit()
    table = build_table(args.meta_dir, config.BUCKET_NAME, args.limit)
    sources = [p["source"] for p in table["landmarks"].values() if p]
    print(f"{len(table['photos'])} photos, {len(table['landmarks'])} landmarks: "
          f"{sources.count('wikidata')} from Wikidata, {sources.count('geocoder')} from the geocoder, "
          f"{len(table['landmarks']) - len(sources)} without a place")
    if args.limit:
        for landmark, place in table["landmarks"].items():
            print(f"  {landmark:>7} {place and (place['place'][:34], place['country'], round(place['lat'], 3), round(place['lon'], 3), place['source'])}")
        sys.exit()
    TABLE.write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    print("uploaded to", upload(TABLE))
    if not args.skip_index:
        print(f"photos updated in the index: {write_index(table)}")
