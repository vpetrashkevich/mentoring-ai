"""Start the CLIP fine-tuning job on SageMaker (VPC, ml.g5.xlarge), wait until it ends and print its training lines.

The settings (network, role, buckets, MLflow server) come from the CloudFormation outputs.
Usage:  python train/run_job.py [--epochs 3] [--max-images 0]
"""

import argparse
import io
import sys
import tarfile
import time
from pathlib import Path

import boto3
from botocore.config import Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "infra" / "smoke"))
from run_smoke_job import (  # the same training image and stack names as the smoke test
    IMAGE,
    STACKS,
    outputs,
)

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", default="eu-north-1")
    parser.add_argument("--instance-type", default="ml.g5.xlarge")
    parser.add_argument("--image-bucket", default=None, help="bucket with the photos (default: BUCKET_NAME from the environment)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=2.0)
    args = parser.parse_args()
    import os
    image_bucket = args.image_bucket or os.environ.get("BUCKET_NAME")
    if not image_bucket:
        sys.exit("Set BUCKET_NAME or pass --image-bucket")

    retry = Config(retries={"mode": "standard", "max_attempts": 10})
    session = boto3.Session(region_name=args.region)
    cloudformation, s3, sagemaker, logs = (session.client(n, config=retry) for n in ("cloudformation", "s3", "sagemaker", "logs"))
    network, storage, sm = (outputs(cloudformation, STACKS[k]) for k in ("network", "storage", "sagemaker"))
    bucket = storage["MlDataBucketName"]

    job = f"clip-finetune-{time.strftime('%Y%m%d-%H%M%S')}"
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w:gz") as tar:
        for name in ("entry.py", "requirements.txt"):
            tar.add(HERE / name, arcname=name)
    s3.put_object(Bucket=bucket, Key=f"clip-finetune/{job}/sourcedir.tar.gz", Body=source.getvalue())

    sagemaker.create_training_job(
        TrainingJobName=job,
        RoleArn=storage["SageMakerExecutionRoleArn"],
        AlgorithmSpecification={"TrainingImage": IMAGE.format(region=args.region), "TrainingInputMode": "File"},
        HyperParameters={"sagemaker_program": "entry.py", "sagemaker_submit_directory": f"s3://{bucket}/clip-finetune/{job}/sourcedir.tar.gz",
                         "image_bucket": image_bucket, "tracking_uri": sm["TrackingServerArn"], "epochs": str(args.epochs),
                         "batch_size": str(args.batch_size), "lr": str(args.lr), "max_images": str(args.max_images)},
        InputDataConfig=[{"ChannelName": "train", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{bucket}/clip-finetune/data/", "S3DataDistributionType": "FullyReplicated"}}}],
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 30},
        VpcConfig={"SecurityGroupIds": [network["DomainSecurityGroupId"]], "Subnets": [network["PrivateSubnetId"]]},
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/clip-finetune/{job}/output"},
        StoppingCondition={"MaxRuntimeInSeconds": int(args.max_hours * 3600)},
    )
    print(f"started {job} on {args.instance_type}")

    last = ""
    while True:
        info = sagemaker.describe_training_job(TrainingJobName=job)
        state = f"{info['TrainingJobStatus']} / {info['SecondaryStatus']}"
        if state != last:
            print(f"  {time.strftime('%H:%M:%S')}  {state}")
            last = state
        if info["TrainingJobStatus"] in ("Completed", "Failed", "Stopped"):
            break
        time.sleep(30)

    print(f"\nfinished: {info['TrainingJobStatus']}, billable seconds: {info.get('BillableTimeInSeconds', 'n/a')}")
    if info.get("FailureReason"):
        print("failure reason:", info["FailureReason"][:600])
    print(f"model: {info.get('ModelArtifacts', {}).get('S3ModelArtifacts', 'n/a')}")
    time.sleep(10)   # logs arrive a little later than the status
    try:
        streams = logs.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNamePrefix=job)["logStreams"]
    except logs.exceptions.ResourceNotFoundException:
        streams = []
    for stream in streams:
        for event in logs.filter_log_events(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNames=[stream["logStreamName"]],
                                            filterPattern="?TRAIN ?MLFLOW ?Error ?Traceback")["events"]:
            print(event["message"].strip()[:400])


if __name__ == "__main__":
    main()
