"""Build captions.jsonl (photo key, landmark name, landmark id) from the GLDv2 labels and upload it to the ML data bucket.

Every photo of the image bucket gets the name of its landmark as the caption. Text only: no photos are copied.
Usage:  python train/prepare_data.py --meta-dir <folder with train.csv and train_label_to_category.csv>   (BUCKET_NAME in the environment)
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import boto3
from botocore.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import build_queries as gld   # list_keys, rows, landmark_name

REGION = "eu-north-1"
UPLOAD_KEY = "clip-finetune/data/captions.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta-dir", type=Path, default=Path(tempfile.gettempdir()) / "gldv2")
    parser.add_argument("--bucket", default=os.environ.get("BUCKET_NAME"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "captions.jsonl")
    args = parser.parse_args()
    if not args.bucket:
        sys.exit("Set BUCKET_NAME or pass --bucket")

    key_of = {Path(k).stem: k for k in gld.list_keys(args.bucket)}
    landmark_of = {row["id"]: row["landmark_id"] for row in gld.rows(args.meta_dir / "train.csv") if row["id"] in key_of}
    category = {r["landmark_id"]: r["category"] for r in gld.rows(args.meta_dir / "train_label_to_category.csv")}
    lines = []
    for image_id, landmark in sorted(landmark_of.items()):
        caption = gld.landmark_name(category[landmark]) if landmark in category else ""
        if caption:
            lines.append(json.dumps({"key": key_of[image_id], "caption": caption, "landmark_id": landmark}, ensure_ascii=False))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines)} of {len(key_of)} photos have a caption; wrote {args.out}")

    retry = Config(retries={"mode": "standard", "max_attempts": 10})
    stack = boto3.client("cloudformation", region_name=REGION, config=retry).describe_stacks(StackName="clip-storage")["Stacks"][0]
    bucket = {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}["MlDataBucketName"]
    boto3.client("s3", region_name=REGION, config=retry).upload_file(str(args.out), bucket, UPLOAD_KEY)
    print(f"uploaded to s3://{bucket}/{UPLOAD_KEY}")


if __name__ == "__main__":
    main()
