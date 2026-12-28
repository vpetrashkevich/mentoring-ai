"""Build eval/queries.json: 50 search queries with ground-truth images taken from the GLDv2 labels.

  type queries  "a photo of a castle"    relevant = every image whose landmark has that type (supercategory)
  name queries  "Chateau de Chenonceau"  relevant = the images of that landmark (2 or more in our bucket)
  trap queries  "a plate of pasta"       relevant = none; the right answer is an empty result

The label files come from https://s3.amazonaws.com/google-landmark/metadata/ (train.csv,
train_label_to_category.csv, train_label_to_hierarchical.csv). Download them to one folder and pass it as --meta-dir.
Labels are incomplete (a castle without the "castle" label counts as a miss), so treat precision as a lower bound.

Usage:  python eval/build_queries.py --meta-dir <folder with the csv files>   (BUCKET_NAME in the environment)
"""

import argparse
import csv
import json
import os
import random
import sys
import tempfile
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import boto3
from botocore.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import config  # noqa: E402  (only for IMAGE_EXTENSIONS)

TYPE_QUERIES, NATURAL_QUERIES, NAME_QUERIES = 25, 5, 15   # NATURAL_QUERIES are part of TYPE_QUERIES
GENERIC_TYPES = {"building"}                              # too vague and overlaps with every building type
TRAPS = [
    "Eiffel Tower at night", "Statue of Liberty", "a cat sleeping on a sofa", "a plate of pasta",
    "a purple elephant riding a bicycle on mars", "asdf qwer zxcv", "a red sports car",
    "people playing football", "a snowy mountain village", "an ancient temple in a jungle",
]


def rows(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def list_keys(bucket: str) -> list[str]:
    s3 = boto3.client("s3", config=Config(retries={"mode": "standard", "max_attempts": 10}))
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].lower().endswith(config.IMAGE_EXTENSIONS)]
    return sorted(keys)


def landmark_name(category_url: str) -> str:
    return urllib.parse.unquote(category_url.rsplit("Category:", 1)[-1]).replace("_", " ").strip()


def with_article(word: str) -> str:
    return ("an " if word[0] in "aeiou" else "a ") + word


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta-dir", type=Path, default=Path(tempfile.gettempdir()) / "gldv2")
    parser.add_argument("--bucket", default=os.environ.get("BUCKET_NAME"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "queries.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-type-images", type=int, default=12, help="a type needs this many images in the bucket")
    args = parser.parse_args()
    if not args.bucket:
        sys.exit("Set BUCKET_NAME or pass --bucket")
    sys.stdout.reconfigure(encoding="utf-8")

    keys = list_keys(args.bucket)
    key_of = {Path(k).stem: k for k in keys}

    images_of = defaultdict(list)                       # landmark_id -> keys in our bucket
    for row in rows(args.meta_dir / "train.csv"):
        if row["id"] in key_of:
            images_of[row["landmark_id"]].append(key_of[row["id"]])
    categories = {r["landmark_id"]: r["category"] for r in rows(args.meta_dir / "train_label_to_category.csv")}
    hierarchy = {r["landmark_id"]: r for r in rows(args.meta_dir / "train_label_to_hierarchical.csv")}
    print(f"{len(keys)} images, {sum(map(len, images_of.values()))} labeled, {len(images_of)} landmarks")

    # --- type queries: the most common types, with a quota of natural ones (mountain, lake, island...) ---
    type_images, nature = defaultdict(list), defaultdict(Counter)
    for landmark, landmark_keys in images_of.items():
        info = hierarchy.get(landmark)
        if info and info["supercategory"]:
            type_images[info["supercategory"]] += landmark_keys
            nature[info["supercategory"]][info["natural_or_human_made"]] += len(landmark_keys)
    types = sorted((t for t, ks in type_images.items()
                    if len(ks) >= args.min_type_images and t.isascii() and t not in GENERIC_TYPES),
                   key=lambda t: (-len(type_images[t]), t))
    chosen = [t for t in types if nature[t].most_common(1)[0][0] == "natural"][:NATURAL_QUERIES]
    chosen += [t for t in types if t not in chosen][: TYPE_QUERIES - len(chosen)]
    if len(chosen) < TYPE_QUERIES:
        print(f"WARNING: only {len(chosen)} types have {args.min_type_images}+ images; lower --min-type-images")
    chosen.sort(key=lambda t: (-len(type_images[t]), t))

    # --- name queries: landmarks with 2+ images, a readable name, picked with a fixed seed ---
    names = {l: landmark_name(categories[l]) for l, ks in images_of.items() if len(ks) >= 2 and l in categories}
    candidates = sorted(l for l, n in names.items() if 3 <= len(n) <= 60)
    picked = random.Random(args.seed).sample(candidates, min(NAME_QUERIES, len(candidates)))

    queries = [{"kind": "type", "query": f"a photo of {with_article(t)}", "relevant": sorted(set(type_images[t])),
                "note": f"type: {t}"} for t in chosen]
    queries += [{"kind": "name", "query": names[l], "relevant": sorted(images_of[l]),
                 "note": f"landmark_id {l}"} for l in picked]
    queries += [{"kind": "trap", "query": q, "relevant": [], "note": "nothing in the collection should match"}
                for q in TRAPS]
    for number, q in enumerate(queries, 1):
        q["id"] = f"q{number:02d}"

    # self-check: every non-trap query has an answer, every answer is a real key, query texts are unique
    assert all(q["relevant"] for q in queries if q["kind"] != "trap"), "a query without relevant images"
    assert all(k in set(keys) for q in queries for k in q["relevant"]), "unknown key in the labels"
    assert len({q["query"].lower() for q in queries}) == len(queries), "duplicate query text"

    args.out.write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(queries)} queries to {args.out}\n")
    for q in queries:
        print(f"{q['id']}  {q['kind']:<5} {len(q['relevant']):>4}  {q['query']}")


if __name__ == "__main__":
    main()
