"""The ECS queue worker (indexing/worker.py): SQS messages to Lambda events, what is deleted. No AWS calls."""

import unittest
from unittest import mock

import support

from indexing import worker


def message(n: int) -> dict:
    return {"MessageId": f"m{n}", "ReceiptHandle": f"r{n}", "Body": f"body{n}"}


class Worker(unittest.TestCase):
    def test_to_event_record_uses_lambda_field_names(self):
        record = worker.to_event_record(message(1))
        self.assertEqual((record["messageId"], record["body"]), ("m1", "body1"))

    def test_all_messages_deleted_when_batch_succeeds(self):
        sqs = mock.Mock()
        sqs.receive_message.return_value = {"Messages": [message(1), message(2)]}
        self.assertEqual(worker.run_once(sqs, "q", mock.Mock()), 2)
        entries = sqs.delete_message_batch.call_args.kwargs["Entries"]
        self.assertEqual([e["ReceiptHandle"] for e in entries], ["r1", "r2"])

    def test_poison_message_stays_and_others_are_deleted(self):
        def handle(event, context):
            if any(r["body"] == "body2" for r in event["Records"]):
                raise ValueError("bad body")
        sqs = mock.Mock()
        sqs.receive_message.return_value = {"Messages": [message(1), message(2), message(3)]}
        worker.run_once(sqs, "q", handle)
        entries = sqs.delete_message_batch.call_args.kwargs["Entries"]
        self.assertEqual([e["ReceiptHandle"] for e in entries], ["r1", "r3"])

    def test_empty_queue_deletes_nothing(self):
        sqs = mock.Mock()
        sqs.receive_message.return_value = {}
        self.assertEqual(worker.run_once(sqs, "q", mock.Mock()), 0)
        sqs.delete_message_batch.assert_not_called()

    def test_all_failed_deletes_nothing(self):
        sqs = mock.Mock()
        sqs.receive_message.return_value = {"Messages": [message(1)]}
        worker.run_once(sqs, "q", mock.Mock(side_effect=ValueError))
        sqs.delete_message_batch.assert_not_called()

    def test_works_with_the_real_sqs_handler(self):
        indexer = support.import_indexer()
        body = support.sqs_event(("ObjectCreated:Put", "a/none.jpg"))["Records"][0]["body"]
        sqs = mock.Mock()
        sqs.receive_message.return_value = {"Messages": [{**message(1), "Body": body}]}
        with mock.patch.object(indexer, "index_keys", return_value=(1, 0)) as index_keys, \
             mock.patch.object(indexer.vector_store, "delete_vectors"):
            worker.run_once(sqs, "q", indexer.sqs_handler)
        index_keys.assert_called_once_with(["a/none.jpg"])
        sqs.delete_message_batch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
