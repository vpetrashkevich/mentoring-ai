"""The Bedrock object (common/bedrock.py): singleton, async call, initialising again when the credentials fail. No AWS calls."""

import asyncio
import unittest
from unittest import mock

import support  # noqa: F401  (must come first: environment, network block)
from botocore.exceptions import ClientError, NoCredentialsError
from common import bedrock

REPLY = {"output": {"message": {"content": [{"text": "ok"}]}}}


def client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "Converse")


class BedrockObject(unittest.TestCase):
    def setUp(self):
        bedrock.Bedrock._instance = None
        self.addCleanup(setattr, bedrock.Bedrock, "_instance", None)
        self.clients = []   # one fake client per initialisation, in order
        self.error = None   # when set, every new client fails with it
        self.session = mock.patch.object(bedrock.boto3, "Session", side_effect=self.new_session)
        self.session.start()
        self.addCleanup(self.session.stop)
        self.dotenv = mock.patch.object(bedrock, "load_dotenv")
        self.load_dotenv = self.dotenv.start()
        self.addCleanup(self.dotenv.stop)
        patcher = mock.patch.object(bedrock.config, "FALLBACK_MODEL_ID", "test-model")
        patcher.start()
        self.addCleanup(patcher.stop)

    def new_session(self):
        client = mock.Mock()
        client.converse.return_value = REPLY
        client.converse.side_effect = self.error
        self.clients.append(client)
        return mock.Mock(client=mock.Mock(return_value=client))

    def test_one_object_for_the_whole_process(self):
        self.assertIs(bedrock.Bedrock(), bedrock.Bedrock())

    def test_client_is_created_at_first_use_only(self):
        self.assertEqual(self.clients, [])
        bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        self.assertEqual(len(self.clients), 1)
        self.load_dotenv.assert_not_called()

    def test_async_call_and_request_shape(self):
        text = asyncio.run(bedrock.Bedrock().converse([{"text": "hi"}], max_tokens=10, temperature=0))
        self.assertEqual(text, "ok")
        kwargs = self.clients[0].converse.call_args.kwargs
        self.assertEqual(kwargs["modelId"], "test-model")
        self.assertEqual(kwargs["inferenceConfig"], {"maxTokens": 10, "temperature": 0})

    def test_expired_token_initialises_again_once_and_repeats_the_call(self):
        box = bedrock.Bedrock()
        box.initialize()
        self.clients[0].converse.side_effect = client_error("ExpiredTokenException")
        self.assertEqual(box.converse_sync([{"text": "hi"}], max_tokens=10), "ok")
        self.assertEqual(len(self.clients), 2)                       # a new client with new credentials
        self.load_dotenv.assert_called_once_with(bedrock.ENV_FILE, override=True)   # the variables are read again

    def test_missing_credentials_initialise_again(self):
        box = bedrock.Bedrock()
        box.initialize()
        self.clients[0].converse.side_effect = NoCredentialsError()
        self.assertEqual(box.converse_sync([{"text": "hi"}], max_tokens=10), "ok")

    def test_credentials_that_stay_wrong_fail_after_one_retry(self):
        self.error = client_error("UnrecognizedClientException")   # every client made from now on is rejected
        with self.assertRaises(ClientError):
            bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        self.assertEqual(len(self.clients), 2)                      # the first one and one new one, not a loop
        self.load_dotenv.assert_called_once()

    def test_other_errors_are_not_retried(self):
        box = bedrock.Bedrock()
        box.initialize()
        self.clients[0].converse.side_effect = client_error("ThrottlingException")
        with self.assertRaises(ClientError):
            box.converse_sync([{"text": "hi"}], max_tokens=10)
        self.assertEqual(len(self.clients), 1)
        self.load_dotenv.assert_not_called()

    def test_model_off_is_an_error_before_any_client_exists(self):
        with mock.patch.object(bedrock.config, "FALLBACK_MODEL_ID", ""), self.assertRaises(RuntimeError):
            bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        self.assertEqual(self.clients, [])

    def test_calls_from_threads_share_the_object(self):
        async def many():
            return await asyncio.gather(*(bedrock.Bedrock().converse([{"text": str(i)}], max_tokens=10) for i in range(5)))
        self.assertEqual(asyncio.run(many()), ["ok"] * 5)
        self.assertEqual(len(self.clients), 1)


if __name__ == "__main__":
    unittest.main()
