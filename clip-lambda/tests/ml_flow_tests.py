import os
import mlflow
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_ARN"])  # arn:aws:sagemaker:<region>:<account-id>:mlflow-tracking-server/<name>
mlflow.set_experiment('smoke1')
with mlflow.start_run():
    mlflow.log_param('hello', 'world')
    mlflow.log_metric('x', 1)
    