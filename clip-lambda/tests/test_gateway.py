"""The demo gateway (demo/gateway.py): the waker (token, stack creation, proxy) and the reaper (idle and old stacks). No AWS calls."""

import unittest
from datetime import UTC, datetime, timedelta
from unittest import mock

import support
from botocore.exceptions import ClientError

from demo import gateway

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
gateway.TOKEN = "secret"
gateway.TEMPLATE = str(support.ROOT / "infra" / "ecs-demo.yaml")


def stack(status="CREATE_COMPLETE", age_min=0):
    return {"StackStatus": status, "CreationTime": NOW - timedelta(minutes=age_min),
            "Outputs": [{"OutputKey": "AlbDns", "OutputValue": "alb.example"},
                        {"OutputKey": "LoadBalancerName", "OutputValue": "app/x/1"}]}


def cfn_with(found):
    cfn = mock.Mock()
    if found is None:
        cfn.describe_stacks.side_effect = ClientError(
            {"Error": {"Code": "ValidationError", "Message": "Stack with id clip-ecs-demo does not exist"}}, "DescribeStacks")
    else:
        cfn.describe_stacks.return_value = {"Stacks": [found]}
    return cfn


def request(token=None, method="GET"):
    return {"requestContext": {"http": {"method": method}}, "rawPath": "/", "body": "",
            "queryStringParameters": {"token": token} if token else None}


class Waker(unittest.TestCase):
    def test_no_token_creates_nothing(self):
        cfn = cfn_with(None)
        self.assertEqual(gateway.wake(request(), cfn)["statusCode"], 403)
        cfn.create_stack.assert_not_called()

    def test_wrong_token_creates_nothing(self):
        cfn = cfn_with(None)
        self.assertEqual(gateway.wake(request("nope"), cfn)["statusCode"], 403)
        cfn.create_stack.assert_not_called()

    def test_token_creates_stack_and_answers_starting(self):
        cfn = cfn_with(None)
        self.assertEqual(gateway.wake(request("secret"), cfn)["statusCode"], 503)
        cfn.create_stack.assert_called_once()
        self.assertFalse(cfn.create_stack.call_args.kwargs.get("Capabilities"))   # no IAM in the demo stack

    def test_existing_stack_is_not_created_twice(self):
        cfn = cfn_with(stack("CREATE_IN_PROGRESS"))
        self.assertEqual(gateway.wake(request("secret"), cfn)["statusCode"], 503)
        cfn.create_stack.assert_not_called()

    def test_failed_stack_is_deleted(self):
        cfn = cfn_with(stack("ROLLBACK_COMPLETE"))
        gateway.wake(request("secret"), cfn)
        cfn.delete_stack.assert_called_once()

    def test_ready_stack_is_proxied_with_cookie(self):
        with mock.patch.object(gateway, "proxy", return_value=gateway.reply(200, "page")) as proxy:
            result = gateway.wake(request("secret"), cfn_with(stack()))
        proxy.assert_called_once()
        self.assertEqual(result["statusCode"], 200)
        self.assertIn("demo=secret", result["headers"]["Set-Cookie"])

    def test_cookie_token_is_accepted(self):
        event = {**request(), "cookies": ["demo=secret"]}
        self.assertTrue(gateway.authorized(gateway.token_from(event)))

    def test_task_not_ready_gives_starting(self):
        with mock.patch.object(gateway, "proxy", return_value=None):
            self.assertEqual(gateway.wake(request("secret"), cfn_with(stack()))["statusCode"], 503)


class Reaper(unittest.TestCase):
    def reap(self, found, requests=0):
        cw = mock.Mock()
        cw.get_metric_statistics.return_value = {"Datapoints": [{"Sum": requests}]}
        cfn = cfn_with(found)
        return gateway.reap(cfn, cw, NOW), cfn

    def test_no_stack(self):
        self.assertEqual(self.reap(None)[0], "none")

    def test_young_stack_is_kept_without_asking_cloudwatch(self):
        result, cfn = self.reap(stack(age_min=10))
        self.assertEqual(result, "young")
        cfn.delete_stack.assert_not_called()

    def test_idle_stack_is_deleted(self):
        result, cfn = self.reap(stack(age_min=45), requests=0)
        self.assertTrue(result.startswith("deleted"))
        cfn.delete_stack.assert_called_once()

    def test_busy_stack_is_kept(self):
        result, cfn = self.reap(stack(age_min=45), requests=7)
        self.assertEqual(result, "busy")
        cfn.delete_stack.assert_not_called()

    def test_stack_older_than_max_age_is_deleted_even_when_busy(self):
        _, cfn = self.reap(stack(age_min=9 * 60), requests=100)
        cfn.delete_stack.assert_called_once()

    def test_failed_stack_is_deleted(self):
        _, cfn = self.reap(stack("ROLLBACK_COMPLETE", age_min=2))
        cfn.delete_stack.assert_called_once()

    def test_deleting_stack_is_left_alone(self):
        result, cfn = self.reap(stack("DELETE_IN_PROGRESS", age_min=600))
        self.assertEqual(result, "none")
        cfn.delete_stack.assert_not_called()


if __name__ == "__main__":
    unittest.main()
