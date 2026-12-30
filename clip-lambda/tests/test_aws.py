"""The single client factory (common/aws.py): lazy cached clients, initialising again when the credentials fail. No AWS calls."""

import unittest
from unittest import mock

import support  # noqa: F401  (must come first: environment, network block)
from botocore.exceptions import ClientError, NoCredentialsError

from common import aws, credentials


def client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "Op")


class AwsCase(unittest.TestCase):
    def setUp(self):
        aws.Aws._instance = None
        self.addCleanup(setattr, aws.Aws, "_instance", None)
        self.error = None      # when set, every new client fails with it
        self.created = []      # (service, kwargs) of every boto3 client made
        self.clients = []
        patcher = mock.patch.object(aws.boto3, "Session", side_effect=self.new_session)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(credentials, "load_dotenv")
        self.load_dotenv = patcher.start()
        self.addCleanup(patcher.stop)

    def new_session(self, *args, **kwargs):
        session = mock.Mock()
        session.client.side_effect = self.new_client
        return session

    def new_client(self, service, **kwargs):
        client = mock.Mock()
        client.get.return_value = "ok"
        client.get.side_effect = self.error
        client.name = service
        self.created.append((service, kwargs))
        self.clients.append(client)
        return client


class Clients(AwsCase):
    def test_nothing_is_made_until_the_first_call(self):
        aws.client("s3")
        self.assertEqual(self.created, [])

    def test_same_settings_share_one_client_different_settings_do_not(self):
        self.assertIs(aws.client("s3"), aws.client("s3"))
        self.assertIsNot(aws.client("s3"), aws.client("s3", max_attempts=10))
        self.assertIsNot(aws.client("s3"), aws.client("sqs"))

    def test_region_and_settings_reach_boto3(self):
        aws.client("geo-places", "eu-north-1", read_timeout=5, max_attempts=5).get()
        service, kwargs = self.created[0]
        self.assertEqual((service, kwargs["region_name"]), ("geo-places", "eu-north-1"))
        self.assertEqual((kwargs["config"].read_timeout, kwargs["config"].retries["max_attempts"]), (5, 5))

    def test_the_client_is_made_once(self):
        box = aws.client("s3")
        box.get()
        box.get()
        self.assertEqual(len(self.created), 1)

    def test_attributes_that_are_not_calls_pass_through(self):
        box = aws.client("s3")
        self.assertEqual(box.name, "s3")


class CredentialFailures(AwsCase):
    def test_expired_token_initialises_again_once_and_repeats_the_call(self):
        box = aws.client("s3")
        box.get()
        self.clients[0].get.side_effect = client_error("ExpiredTokenException")
        self.assertEqual(box.get(), "ok")
        self.assertEqual(len(self.clients), 2)                                   # a new client with new credentials
        self.load_dotenv.assert_called_once_with(credentials.ENV_FILE, override=True)   # the variables are read again

    def test_all_clients_are_made_again_not_only_the_failing_one(self):
        first, second = aws.client("s3"), aws.client("sqs")
        first.get(), second.get()
        self.clients[0].get.side_effect = NoCredentialsError()
        first.get()
        second.get()                                              # its old client is dropped too, on its next use
        self.assertEqual([s for s, _ in self.created], ["s3", "sqs", "s3", "sqs"])

    def test_credentials_that_stay_wrong_fail_after_one_retry(self):
        self.error = client_error("UnrecognizedClientException")
        with self.assertRaises(ClientError):
            aws.client("s3").get()
        self.assertEqual(len(self.clients), 2)   # the first one and one new one, not a loop
        self.load_dotenv.assert_called_once()

    def test_other_errors_are_not_retried(self):
        self.error = client_error("ThrottlingException")
        with self.assertRaises(ClientError):
            aws.client("s3").get()
        self.assertEqual(len(self.clients), 1)
        self.load_dotenv.assert_not_called()


if __name__ == "__main__":
    unittest.main()
