"""Build gld_labels.npz: for every photo of the Google Landmarks v2 train set, the landmark it shows and its name.

indexing/geotag.py reads this file (config.DATASET_LABELS) to find a place for a photo that has no GPS and is not in the
dataset places table. About 50 MB; it is made once from the label files (see eval/build_queries.py for where they come from).

    python -m geo.build_labels --meta-dir <folder with train.csv and train_label_to_category.csv> [--upload s3://bucket/key]
"""

import argparse
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from gld.dataset import landmark_name, rows


def build(meta_dir: Path) -> dict:
    ids, landmarks = [], []
    for row in rows(meta_dir / "train.csv"):
        ids.append(int(row["id"], 16))
        landmarks.append(int(row["landmark_id"]))
    order = np.argsort(np.array(ids, dtype=np.uint64))
    names = {r["landmark_id"]: landmark_name(r["category"]) for r in rows(meta_dir / "train_label_to_category.csv")}
    return {"ids": np.array(ids, dtype=np.uint64)[order], "landmarks": np.array(landmarks, dtype=np.int32)[order],
            "names": np.frombuffer(json.dumps(names, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta-dir", type=Path, default=Path(tempfile.gettempdir()) / "gldv2")
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "gld_labels.npz")
    parser.add_argument("--upload", help="s3://bucket/key to upload the file to (changes AWS)")
    args = parser.parse_args()
    arrays = build(args.meta_dir)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    args.out.write_bytes(buffer.getvalue())
    print(f"{len(arrays['ids'])} photos, {len(buffer.getvalue()) / 1e6:.0f} MB written to {args.out}")
    if args.upload:
        from common import aws
        bucket, _, key = args.upload.removeprefix("s3://").partition("/")
        aws.client("s3", max_attempts=10).put_object(Bucket=bucket, Key=key, Body=buffer.getvalue())
        print("uploaded", args.upload)


if __name__ == "__main__":
    main()
