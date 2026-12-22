"""Check the privacy rule: logs and MLflow artifacts hold text only (no image data, no signed links, no access keys).

  1. MLflow artifacts bucket: no object that is an image (by name or by its first bytes), no marker of a signed link or key.
  2. CloudWatch logs of the Lambda functions: no signed link or access token in the last --days days.

Only counts are printed, never the matching text. Exit code 1 when a check fails.
Usage:  python eval/privacy_check.py [--days 7]
"""

import argparse
import sys
import time

import boto3
from botocore.config import Config

REGION = "eu-north-1"
ARTIFACT_BUCKET = "mlflow-artifacts-{account}-{region}"
LOG_GROUPS = ["/aws/lambda/clip-lambda-function", "/aws/lambda/clip-indexer", "/aws/bedrock/model-invocations"]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG", b"GIF8", b"RIFF")          # JPEG, PNG, GIF, WebP container
TEXT_MARKERS = (b"X-Amz-Signature", b"X-Amz-Security-Token", b"X-Amz-Credential", b"AKIA", b"ASIA", b"data:image")
LOG_TERMS = ("X-Amz-Signature", "X-Amz-Security-Token", "/9j/")   # "/9j/" is how a JPEG starts in base64


def check_artifacts(s3, bucket: str) -> list[str]:
    problems, objects = [], 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for item in page.get("Contents", []):
            objects += 1
            key = item["Key"]
            if key.lower().endswith(IMAGE_SUFFIXES):
                problems.append(f"image file name: {key}")
                continue
            if item["Size"] > 5_000_000:
                problems.append(f"large object (not scanned): {key}")
                continue
            body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            if body.startswith(IMAGE_MAGIC):
                problems.append(f"image data inside: {key}")
            hits = [m.decode() for m in TEXT_MARKERS if m in body]
            if hits:
                problems.append(f"markers {hits} inside: {key}")
    print(f"artifacts: scanned {objects} objects in {bucket}")
    return problems


def check_logs(logs, days: int) -> list[str]:
    problems, since = [], int((time.time() - days * 86400) * 1000)
    for group in LOG_GROUPS:
        for term in LOG_TERMS:
            try:
                events = 0
                for page in logs.get_paginator("filter_log_events").paginate(
                        logGroupName=group, startTime=since, filterPattern=f'"{term}"', PaginationConfig={"MaxItems": 1000}):
                    events += len(page["events"])
            except logs.exceptions.ResourceNotFoundException:
                break   # the group does not exist (yet): nothing to leak
            if events:
                problems.append(f"{group}: {events}{'+' if events >= 1000 else ''} log events contain {term}")
    print(f"logs: scanned {', '.join(LOG_GROUPS)} for the last {days} days")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    retry = Config(retries={"mode": "standard", "max_attempts": 10})
    account = boto3.client("sts", region_name=REGION, config=retry).get_caller_identity()["Account"]
    s3 = boto3.client("s3", region_name=REGION, config=retry)
    logs = boto3.client("logs", region_name=REGION, config=retry)

    results = {"MLflow artifacts": check_artifacts(s3, ARTIFACT_BUCKET.format(account=account, region=REGION)),
               "CloudWatch logs": check_logs(logs, args.days)}
    print()
    for name, problems in results.items():
        print(f"{'PASS' if not problems else 'FAIL'}  {name}")
        for problem in problems:
            print(f"      {problem}")
    sys.exit(any(results.values()))


if __name__ == "__main__":
    main()
