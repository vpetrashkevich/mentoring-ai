"""Gateway Lambda for the demo search stand (small zip, no model).

Two jobs in one function:
  * "waker": Function URL. A request with the demo token creates the CloudFormation stack
    clip-ecs-demo if it does not exist, answers 503 "starting" until it is ready, then proxies
    the request to the ALB. A request without the token gets a static "demo is off" page.
  * "reaper": EventBridge schedule. Deletes the stack after 30 minutes without requests,
    or after 8 hours in any case.

shortcut: plain HTTP to the ALB (HTTPS ends at the Function URL), 1 stack, token in a cookie; demo only.
"""

import base64
import hmac
import os
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

from botocore.exceptions import ClientError

STACK = os.environ.get("STACK_NAME", "clip-ecs-demo")
TOKEN = os.environ.get("DEMO_TOKEN", "")
ROLE_ARN = os.environ.get("CFN_ROLE_ARN", "")
IDLE = timedelta(minutes=int(os.environ.get("IDLE_MINUTES", "30")))
MAX_AGE = timedelta(hours=int(os.environ.get("MAX_AGE_HOURS", "8")))
TEMPLATE = os.path.join(os.path.dirname(__file__), "ecs-demo.yaml")

OFF_PAGE = "<!doctype html><meta charset=utf-8><title>Demo off</title><p>The demo is off.</p>"
STARTING_PAGE = ("<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=20>"
                 "<title>Starting</title><p>The demo is starting, about 5 minutes. This page reloads itself.</p>")
FAILED = ("ROLLBACK_COMPLETE", "CREATE_FAILED", "ROLLBACK_FAILED", "DELETE_FAILED")


def reply(status: int, body: str, content_type: str = "text/html; charset=utf-8", headers: dict | None = None) -> dict:
    return {"statusCode": status, "headers": {"Content-Type": content_type, **(headers or {})}, "body": body}


def get_stack(cfn) -> dict | None:
    try:
        return cfn.describe_stacks(StackName=STACK)["Stacks"][0]
    except ClientError as exc:
        if "does not exist" in str(exc):
            return None
        raise


def outputs(stack: dict) -> dict:
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}


def token_from(event: dict) -> str:
    query = (event.get("queryStringParameters") or {}).get("token", "")
    cookies = dict(c.split("=", 1) for c in event.get("cookies", []) if "=" in c)
    return query or cookies.get("demo", "")


def authorized(given: str) -> bool:
    return bool(TOKEN) and hmac.compare_digest(given.encode(), TOKEN.encode())


def proxy(alb: str, event: dict) -> dict | None:
    """Forward the request to the ALB. None when the task is not ready yet."""
    method = event["requestContext"]["http"]["method"]
    body = event.get("body") or ""
    data = (base64.b64decode(body) if event.get("isBase64Encoded") else body.encode()) if method == "POST" else None
    request = urllib.request.Request(f"http://{alb}{event.get('rawPath', '/')}", data=data, method=method,
                                     headers={"X-Demo-Token": TOKEN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            return reply(response.status, response.read().decode("utf-8"), response.headers.get("Content-Type", "text/html"))
    except urllib.error.HTTPError as exc:
        if exc.code in (502, 503, 504):                # target group has no healthy task yet
            return None
        return reply(exc.code, exc.read().decode("utf-8"), exc.headers.get("Content-Type", "text/html"))
    except (urllib.error.URLError, TimeoutError):
        return None


def wake(event: dict, cfn) -> dict:
    given = token_from(event)
    if not authorized(given):
        return reply(403, OFF_PAGE)
    cookie = {"Set-Cookie": f"demo={given}; Secure; HttpOnly; SameSite=Strict; Max-Age=28800"}
    stack = get_stack(cfn)
    if stack is None:
        cfn.create_stack(StackName=STACK, TemplateBody=Path(TEMPLATE).read_text(encoding="utf-8"), RoleARN=ROLE_ARN,
                         Parameters=[{"ParameterKey": "DemoToken", "ParameterValue": TOKEN}])
    elif stack["StackStatus"] in FAILED:
        cfn.delete_stack(StackName=STACK)
    elif stack["StackStatus"] == "CREATE_COMPLETE":
        result = proxy(outputs(stack)["AlbDns"], event)
        if result:
            result["headers"].update(cookie)
            return result
    return reply(503, STARTING_PAGE, headers={**cookie, "Retry-After": "20"})


def reap(cfn, cw, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    stack = get_stack(cfn)
    if stack is None or stack["StackStatus"] == "DELETE_IN_PROGRESS":
        return "none"
    age = now - stack["CreationTime"]
    if stack["StackStatus"] in FAILED or age > MAX_AGE:
        reason = "failed or too old"
    elif age > IDLE and stack["StackStatus"] == "CREATE_COMPLETE":
        points = cw.get_metric_statistics(
            Namespace="AWS/ApplicationELB", MetricName="RequestCount", Statistics=["Sum"], Period=300,
            Dimensions=[{"Name": "LoadBalancer", "Value": outputs(stack)["LoadBalancerName"]}],
            StartTime=now - IDLE, EndTime=now)["Datapoints"]
        if sum(p["Sum"] for p in points) > 0:
            return "busy"
        reason = "idle"
    else:
        return "young"
    cfn.delete_stack(StackName=STACK)
    return f"deleted: {reason}"


def lambda_handler(event: dict, context) -> dict | str:
    import boto3
    cfn = boto3.client("cloudformation")
    if event.get("source") == "aws.events":
        return reap(cfn, boto3.client("cloudwatch"))
    return wake(event, cfn)
