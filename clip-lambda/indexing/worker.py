"""ECS/Fargate worker: reads the index queue and runs the same indexer.sqs_handler as the Lambda.

Only successfully handled messages are deleted. A failed message stays in the queue and, after
the queue's redrive limit (3 receives), moves to the DLQ, exactly as with the Lambda mapping.
SIGTERM (ECS stop) finishes the batch in hand and exits.
"""

import logging
import signal

import boto3

from common import config

logger = logging.getLogger("worker")
_stop = False


def _on_sigterm(signum, frame):
    global _stop
    _stop = True


def handle_batch(handle, messages: list[dict]) -> list[dict]:
    """Run the handler on the batch; return the messages that were handled.
    If the batch fails, retry one by one so one bad message does not hold back the others."""
    try:
        handle({"Records": messages}, None)
        return messages
    except Exception:
        logger.exception("Batch of %d failed, retrying one by one", len(messages))
    done = []
    for message in messages:
        try:
            handle({"Records": [message]}, None)
            done.append(message)
        except Exception:
            logger.exception("Message %s failed, left in the queue", message.get("MessageId"))
    return done


def to_event_record(message: dict) -> dict:
    """SQS receive_message uses MessageId/Body; the Lambda event (and indexer.sqs_handler) use messageId/body."""
    return {**message, "messageId": message["MessageId"], "body": message["Body"]}


def run_once(sqs, queue_url: str, handle) -> int:
    """One long poll. Return the number of messages received (0 = queue empty)."""
    response = sqs.receive_message(QueueUrl=queue_url, MaxNumberOfMessages=10, WaitTimeSeconds=20)
    received = response.get("Messages", [])
    if not received:
        return 0
    by_id = {message["MessageId"]: message for message in received}
    done = handle_batch(handle, [to_event_record(message) for message in received])
    entries = [{"Id": str(i), "ReceiptHandle": by_id[m["messageId"]]["ReceiptHandle"]} for i, m in enumerate(done)]
    if entries:
        sqs.delete_message_batch(QueueUrl=queue_url, Entries=entries)
    logger.info("Received %d, handled %d", len(received), len(done))
    return len(received)


def main() -> None:
    config.require("QUEUE_URL")
    logging.basicConfig(level=config.LOG_LEVEL, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("botocore").setLevel(logging.WARNING)    # at DEBUG it would print signed requests
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    from indexing import indexer                     # loads the model: slow, once
    signal.signal(signal.SIGTERM, _on_sigterm)
    sqs = boto3.client("sqs")
    while not _stop:
        run_once(sqs, config.QUEUE_URL, indexer.sqs_handler)


if __name__ == "__main__":
    main()
