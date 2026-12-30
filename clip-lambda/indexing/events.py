"""Reading the notifications the indexer gets: SQS messages that carry S3 events."""

import json
import logging
from urllib.parse import unquote_plus

from common import config

logger = logging.getLogger(__name__)


def message_records(message: dict) -> list:
    """S3 records of one SQS message. A body that is not an S3 notification cannot succeed on retry:
    it is skipped (and logged by id), so it does not fail the whole batch."""
    try:
        records = json.loads(message["body"]).get("Records", [])   # s3:TestEvent has no Records field
    except (ValueError, AttributeError):                          # not JSON, or JSON that is not an object
        records = None
    if not isinstance(records, list):
        logger.warning("Skipping message %s: body is not an S3 notification", message.get("messageId"))
        return []
    return records


def image_changes(event: dict) -> tuple[dict, dict]:
    """(created, removed): the image keys of an SQS event as dicts (they keep the order, a set would not)."""
    created, removed = {}, {}
    for message in event["Records"]:
        for record in message_records(message):
            key = unquote_plus(record["s3"]["object"]["key"])
            if not key.lower().endswith(config.IMAGE_EXTENSIONS):
                continue                               # placeholder "folder" objects like "5/" and non-images
            if record["eventName"].startswith("ObjectRemoved"):
                removed[key] = None
            elif record["eventName"].startswith("ObjectCreated"):
                created[key] = None
    return created, removed
