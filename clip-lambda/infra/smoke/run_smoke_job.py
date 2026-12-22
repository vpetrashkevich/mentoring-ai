"""Start one tiny SageMaker training job inside the VPC (private subnet, NAT, domain security group) and show its result.

It proves that a job on the GPU quota (ml.g5.xlarge) can reach the GPU, the internet, S3 and the MLflow server.
The job stops by itself after a few minutes; the run time is capped at 20 minutes. The stack outputs give all settings.

Usage:  python infra/smoke/run_smoke_job.py
"""

import argparse
import io
import tarfile
import time
from pathlib import Path

import boto3
from botocore.config import Config

IMAGE = "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.6.0-gpu-py312-cu126-ubuntu22.04-sagemaker"
STACKS = {"network": "clip-network", "storage": "clip-storage", "sagemaker": "clip-sagemaker"}


def outputs(cloudformation, stack: str) -> dict:
    described = cloudformation.describe_stacks(StackName=stack)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in described.get("Outputs", [])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", default="eu-north-1")
    parser.add_argument("--instance-type", default="ml.g5.xlarge")
    args = parser.parse_args()
    retry = Config(retries={"mode": "standard", "max_attempts": 10})
    session = boto3.Session(region_name=args.region)
    cloudformation, s3, sagemaker, logs = (session.client(n, config=retry) for n in ("cloudformation", "s3", "sagemaker", "logs"))
    network, storage, sm = (outputs(cloudformation, STACKS[k]) for k in ("network", "storage", "sagemaker"))

    job = f"clip-smoke-{time.strftime('%Y%m%d-%H%M%S')}"
    bucket = storage["MlDataBucketName"]
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode="w:gz") as tar:
        tar.add(Path(__file__).resolve().parent / "entry.py", arcname="entry.py")
    s3.put_object(Bucket=bucket, Key=f"smoke/{job}/sourcedir.tar.gz", Body=source.getvalue())

    sagemaker.create_training_job(
        TrainingJobName=job,
        RoleArn=storage["SageMakerExecutionRoleArn"],
        AlgorithmSpecification={"TrainingImage": IMAGE.format(region=args.region), "TrainingInputMode": "File"},
        HyperParameters={"sagemaker_program": "entry.py", "sagemaker_submit_directory": f"s3://{bucket}/smoke/{job}/sourcedir.tar.gz",
                         "bucket": bucket, "tracking_uri": sm["TrackingServerArn"]},
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 10},
        VpcConfig={"SecurityGroupIds": [network["DomainSecurityGroupId"]], "Subnets": [network["PrivateSubnetId"]]},
        OutputDataConfig={"S3OutputPath": f"s3://{bucket}/smoke/{job}/output"},
        StoppingCondition={"MaxRuntimeInSeconds": 1200},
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
        time.sleep(20)

    print(f"\nfinished: {info['TrainingJobStatus']}, billable seconds: {info.get('BillableTimeInSeconds', 'n/a')}")
    if info.get("FailureReason"):
        print("failure reason:", info["FailureReason"][:400])
    time.sleep(10)   # logs arrive a little later than the status
    try:
        streams = logs.describe_log_streams(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNamePrefix=job)["logStreams"]
    except logs.exceptions.ResourceNotFoundException:   # the job never started, so it has no log group yet
        streams = []
    if not streams:
        print("no log streams: the job did not start")
    for stream in streams:
        for event in logs.filter_log_events(logGroupName="/aws/sagemaker/TrainingJobs", logStreamNames=[stream["logStreamName"]],
                                            filterPattern="SMOKE")["events"]:
            print(event["message"].strip())


if __name__ == "__main__":
    main()
