"""The Bedrock object (common/bedrock.py): singleton, async call, request shape. No AWS calls."""

import asyncio
import unittest
from unittest import mock

import support  # noqa: F401  (must come first: environment, network block)
from botocore.exceptions import ClientError

from common import aws, bedrock, credentials

REPLY = {"output": {"message": {"content": [{"text": "ok"}]}}}


class BedrockObject(unittest.TestCase):
    def setUp(self):
        for cls in (aws.Aws, bedrock.Bedrock):
            cls._instance = None
            self.addCleanup(setattr, cls, "_instance", None)
        self.clients = []
        for target, name in ((aws.boto3, "Session"), (credentials, "load_dotenv")):
            patcher = mock.patch.object(target, name, side_effect=self.new_session if name == "Session" else None)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(bedrock.config, "FALLBACK_MODEL_ID", "test-model")
        patcher.start()
        self.addCleanup(patcher.stop)

    def new_session(self):
        client = mock.Mock()
        client.converse.return_value = REPLY
        self.clients.append(client)
        return mock.Mock(client=mock.Mock(return_value=client))

    def test_one_object_for_the_whole_process(self):
        self.assertIs(bedrock.Bedrock(), bedrock.Bedrock())

    def test_client_is_made_at_first_use_only(self):
        self.assertEqual(self.clients, [])
        bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        self.assertEqual(len(self.clients), 1)

    def test_async_call_and_request_shape(self):
        text = asyncio.run(bedrock.Bedrock().converse([{"text": "hi"}], max_tokens=10, temperature=0))
        self.assertEqual(text, "ok")
        kwargs = self.clients[0].converse.call_args.kwargs
        self.assertEqual(kwargs["modelId"], "test-model")
        self.assertEqual(kwargs["inferenceConfig"], {"maxTokens": 10, "temperature": 0})

    def test_expired_credentials_are_handled_by_the_factory(self):
        box = bedrock.Bedrock()
        box.converse_sync([{"text": "hi"}], max_tokens=10)
        self.clients[0].converse.side_effect = ClientError({"Error": {"Code": "ExpiredTokenException"}}, "Converse")
        self.assertEqual(box.converse_sync([{"text": "hi"}], max_tokens=10), "ok")
        self.assertEqual(len(self.clients), 2)

    def test_model_off_is_an_error_before_any_client_exists(self):
        with mock.patch.object(bedrock.config, "FALLBACK_MODEL_ID", ""), self.assertRaises(RuntimeError):
            bedrock.Bedrock().converse_sync([{"text": "hi"}], max_tokens=10)
        self.assertEqual(self.clients, [])

    def test_another_model_can_be_named_even_when_the_project_model_is_off(self):
        with mock.patch.object(bedrock.config, "FALLBACK_MODEL_ID", ""):
            self.assertEqual(bedrock.Bedrock().ask_text("hi", model_id="other-model"), "ok")
        self.assertEqual(self.clients[0].converse.call_args.kwargs["modelId"], "other-model")

    def test_calls_in_parallel_share_the_object_and_the_client(self):
        async def many():
            return await asyncio.gather(*(bedrock.Bedrock().converse([{"text": str(i)}], max_tokens=10) for i in range(5)))
        self.assertEqual(asyncio.run(many()), ["ok"] * 5)
        self.assertEqual(len(self.clients), 1)


if __name__ == "__main__":
    unittest.main()
