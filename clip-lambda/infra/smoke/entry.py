"""Runs INSIDE the SageMaker training job: GPU, internet through the NAT, S3 and MLflow as seen from the VPC.
Every check prints one line "SMOKE <name>: OK|FAIL ..."; the job fails if any check fails. Text and numbers only."""

import argparse
import json
import subprocess
import sys
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--bucket", required=True)
parser.add_argument("--tracking_uri", required=True)
args, _ = parser.parse_known_args()   # the toolkit adds more arguments of its own


def gpu():
    import torch
    assert torch.cuda.is_available(), "CUDA is not available"
    return f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}"


def pip_via_nat():
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "sagemaker-mlflow"], check=True, capture_output=True)
    return "sagemaker-mlflow installed from PyPI"


def huggingface_via_nat():
    url = "https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/config.json"
    with urllib.request.urlopen(url, timeout=30) as response:
        return f"HTTP {response.status}, {len(response.read())} bytes"


def s3():
    import boto3
    found = boto3.client("s3").list_objects_v2(Bucket=args.bucket, MaxKeys=1)
    return f"listed {args.bucket}, KeyCount={found['KeyCount']}"


def mlflow_run():
    import mlflow
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("smoke-training")
    with mlflow.start_run() as run:
        mlflow.log_param("where", "sagemaker training job in the VPC")
        mlflow.log_metric("answer", 42)
    return f"run {run.info.run_id}"


results = []
for name, check in [("gpu", gpu), ("pip_via_nat", pip_via_nat), ("huggingface_via_nat", huggingface_via_nat),
                    ("s3", s3), ("mlflow", mlflow_run)]:
    started = time.time()
    try:
        status, detail = "OK", check()
    except Exception as exc:   # noqa: BLE001  any failure of a check is the result
        status, detail = "FAIL", repr(exc)[:300]
    print(f"SMOKE {name}: {status} {detail} ({time.time() - started:.1f}s)", flush=True)
    results.append({"check": name, "status": status, "detail": detail})

with open("/opt/ml/model/smoke.json", "w") as f:
    json.dump(results, f)
sys.exit(any(r["status"] == "FAIL" for r in results))
