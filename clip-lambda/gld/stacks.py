"""What the SageMaker scripts (infra/smoke, train/) share: the training image and the CloudFormation stacks."""

IMAGE = "763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-training:2.6.0-gpu-py312-cu126-ubuntu22.04-sagemaker"
STACKS = {"network": "clip-network", "storage": "clip-storage", "sagemaker": "clip-sagemaker"}


def outputs(cloudformation, stack: str) -> dict:
    described = cloudformation.describe_stacks(StackName=stack)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in described.get("Outputs", [])}
