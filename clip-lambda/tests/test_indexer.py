"""Indexing: SQS events, bad files, records, re-runs (indexer.py, image_store.py). No AWS calls."""

import io
import json
import unittest
from typing import ClassVar
from unittest import mock

import support
from botocore.exceptions import ClientError
from PIL import Image

from common import image_store

indexer = support.import_indexer()

from indexing import records

CREATED, REMOVED = "ObjectCreated:Put", "ObjectRemoved:Delete"


class SqsHandler(unittest.TestCase):
    def setUp(self):
        self.index_keys = self.patch(indexer, "index_keys", (0, 0))
        self.delete = self.patch(indexer.vector_store, "delete_vectors", None)

    def patch(self, target, name, value):
        patcher = mock.patch.object(target, name, return_value=value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def run_event(self, *pairs):
        return indexer.sqs_handler(support.sqs_event(*pairs), None)

    def test_non_images_and_folder_placeholders_are_ignored(self):   # IX-3
        self.run_event((CREATED, "5/"), (CREATED, "notes.txt"), (CREATED, "a.pdf"), (CREATED, "1/a.jpg"))
        self.index_keys.assert_called_once_with(["1/a.jpg"])

    @unittest.skipUnless((support.ROOT / "events" / "sqs-batch.json").exists(),
                         "events/ is git-ignored, sample files exist only locally")
    def test_event_files_from_the_repo(self):   # IX-3: TestEvent and a folder object in a real batch
        batch = json.loads((support.ROOT / "events" / "sqs-batch.json").read_text())
        indexer.sqs_handler(batch, None)
        self.index_keys.assert_called_once_with(["test/005aeb08f8b57e9e.jpg"])
        indexer.sqs_handler(json.loads((support.ROOT / "events" / "sqs-testevent.json").read_text()), None)
        self.index_keys.assert_called_with([])

    def test_keys_are_url_decoded(self):   # IX-7
        self.run_event((CREATED, "my+photos/a%26b+c%25.jpg"), (CREATED, "%D1%84%D0%BE%D1%82%D0%BE.jpg"))
        self.index_keys.assert_called_once_with(["my photos/a&b c%.jpg", "фото.jpg"])

    def test_removed_keys_are_deleted_not_indexed(self):   # IX-9
        result = self.run_event((REMOVED, "1/a.jpg"), (REMOVED, "1/never-indexed.jpg"))
        self.delete.assert_called_once_with(["1/a.jpg", "1/never-indexed.jpg"])
        self.index_keys.assert_called_once_with([])
        self.assertEqual(result["deleted"], 2)

    def test_created_and_removed_in_one_batch(self):   # IX-10: both lists are filled, the later delete wins
        self.run_event((CREATED, "1/a.jpg"), (REMOVED, "1/a.jpg"), (CREATED, "1/b.jpg"))
        self.index_keys.assert_called_once_with(["1/a.jpg", "1/b.jpg"])
        self.delete.assert_called_once_with(["1/a.jpg"])

    def test_duplicates_collapse(self):
        self.run_event((CREATED, "1/a.jpg"), (CREATED, "1/a.jpg"))
        self.index_keys.assert_called_once_with(["1/a.jpg"])

    def test_result_counts(self):
        self.index_keys.return_value = (3, 1)
        self.assertEqual(self.run_event((REMOVED, "x.jpg")), {"indexed": 3, "invalid": 1, "deleted": 1})

    def test_invalid_json_body_does_not_break_the_batch(self):   # IX-12
        good = support.sqs_event((CREATED, "1/a.jpg"))["Records"][0]
        for body in ("not json", "[]", '"text"', "null", "123", '{"Records": "x"}'):   # also valid JSON that is not an S3 notification
            with self.subTest(body=body):
                self.index_keys.reset_mock()
                event = {"Records": [{"messageId": "bad", "body": body}, good]}
                with self.assertLogs(indexer.logger, "WARNING") as logs:
                    result = indexer.sqs_handler(event, None)
                self.assertIn("Skipping message bad", logs.output[0])
                self.index_keys.assert_called_once_with(["1/a.jpg"])
                self.assertEqual(result["deleted"], 0)


class LoadImages(unittest.TestCase):
    def load(self, objects: dict):
        """load_images over fake S3 objects: {key: bytes | Exception}."""
        def get_object(Bucket, Key):
            value = objects[Key]
            if isinstance(value, Exception):
                raise value
            return support.s3_object(value)
        with mock.patch.object(image_store._s3, "get_object", side_effect=get_object):
            return image_store.load_images("b", list(objects))

    def test_bad_files_are_skipped_and_the_rest_loads(self):   # IX-4
        keys, images = self.load({"good.jpg": support.jpeg_bytes(), "empty.jpg": b"",
                                  "text.jpg": b"this is not a picture", "cut.jpg": support.jpeg_bytes()[:40],
                                  "good2.jpg": support.jpeg_bytes()})
        self.assertEqual(keys, ["good.jpg", "good2.jpg"])
        self.assertEqual(len(images), 2)

    def test_missing_object_is_skipped(self):
        gone = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        keys, _ = self.load({"gone.jpg": gone, "good.jpg": support.jpeg_bytes()})
        self.assertEqual(keys, ["good.jpg"])

    def test_other_s3_errors_are_raised(self):   # the SQS message must return to the queue
        denied = ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
        with self.assertRaises(ClientError):
            self.load({"a.jpg": denied})

    def test_oversized_image_is_skipped(self):   # IX-5: DecompressionBombError is not an OSError
        small = io.BytesIO()
        Image.new("RGB", (8, 8)).save(small, "JPEG")                 # 64 pixels: under the patched limit
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 1000):     # the 64x48 fixture (3072 pixels) is over twice the limit
            keys, images = self.load({"huge.jpg": support.jpeg_bytes(), "small.jpg": small.getvalue()})
        self.assertEqual(keys, ["small.jpg"])
        self.assertEqual(len(images), 1)

    def test_image_slightly_over_the_pixel_limit_is_skipped_too(self):   # IX-5: Pillow only warns between 1x and 2x the limit
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 2000):     # 3072 pixels = 1.5x the limit
            keys, _ = self.load({"big.jpg": support.jpeg_bytes()})
        self.assertEqual(keys, [])


class Records(unittest.TestCase):
    PLACE: ClassVar[dict] = {"lat": 1.0, "lon": 2.0, "place": "Old", "country": "XX"}

    def build(self, located, stored, keys=("1/a.jpg",)):
        with mock.patch.object(records.geotag, "locate_photo", side_effect=located), \
                mock.patch.object(indexer.vector_store, "get_geo", return_value=stored) as get_geo:
            built = records.build_records(list(keys), [object()] * len(keys), [[0.5] * 512] * len(keys))
        return built, get_geo

    def test_record_shape(self):   # IX-1
        record = records.to_record("1/a.jpg", [0.5] * 512)
        self.assertEqual(record["key"], "1/a.jpg")
        self.assertEqual(len(record["data"]["float32"]), 512)
        self.assertEqual(set(record["metadata"]), {"folder", "model", "indexed_at"})
        self.assertEqual(record["metadata"]["folder"], "1")
        self.assertEqual(records.to_record("top.jpg", [0.0])["metadata"]["folder"], "")

    def test_place_goes_into_metadata(self):
        self.assertEqual(records.to_record("1/a.jpg", [0.0], self.PLACE)["metadata"]["place"], "Old")

    def test_stored_place_is_kept_when_nothing_new_is_found(self):   # L-11
        records, get_geo = self.build([None], {"1/a.jpg": self.PLACE})
        get_geo.assert_called_once_with(["1/a.jpg"])
        self.assertEqual(records[0]["metadata"]["place"], "Old")

    def test_new_place_replaces_the_stored_one(self):   # L-11
        new = {"lat": 5.0, "lon": 6.0, "place": "New", "country": "YY"}
        records, get_geo = self.build([new], {})
        get_geo.assert_called_once_with([])
        self.assertEqual((records[0]["metadata"]["place"], records[0]["metadata"]["lat"]), ("New", 5.0))

    def test_photo_without_any_place_has_none(self):
        records, _ = self.build([None], {})
        self.assertNotIn("place", records[0]["metadata"])

    def test_mixed_batch_keeps_order(self):
        new = {"lat": 5.0, "lon": 6.0, "place": "New", "country": "YY"}
        records, _ = self.build([new, None, None], {"b.jpg": self.PLACE}, keys=("a.jpg", "b.jpg", "c.jpg"))
        self.assertEqual([r["key"] for r in records], ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual([r["metadata"].get("place") for r in records], ["New", "Old", None])


class FakeStore:
    """In-memory stand-in for S3 + vector index, enough for index_prefix."""
    def __init__(self, keys):
        self.keys, self.vectors, self.places = list(keys), {}, {}

    def install(self, test):
        for target, name, fn in (
                (indexer.image_store, "list_image_keys", lambda bucket, prefix: iter(self.keys)),
                (indexer.image_store, "load_images", lambda bucket, keys: (list(keys), [support.loaded_image()] * len(keys))),
                (indexer.vector_store, "existing_keys", lambda: set(self.vectors)),
                (indexer.vector_store, "put_vectors", self.put),
                (indexer.vector_store, "get_geo", lambda keys: {k: self.places[k] for k in keys if k in self.places}),
                (records.geotag, "locate_photo", lambda key, image: None)):
            patcher = mock.patch.object(target, name, side_effect=fn)
            patcher.start()
            test.addCleanup(patcher.stop)

    def put(self, records):
        for record in records:
            self.vectors[record["key"]] = record
            if "place" in record["metadata"]:
                self.places[record["key"]] = {"place": record["metadata"]["place"]}


class IndexPrefix(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore(f"1/{i:03}.jpg" for i in range(150))
        self.store.install(self)
        patcher = mock.patch.object(indexer.config, "BATCH_SIZE", 16)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_prefix(self, force=False, left=lambda: float("inf")):
        return indexer.index_prefix("1/", force, time_left_ms=left)

    def test_150_keys_are_counted_exactly(self):   # IX-11
        result = self.run_prefix()
        self.assertEqual((result["found"], result["indexed"], result["invalid"], result["remaining"], result["done"]),
                         (150, 150, 0, 0, True))
        self.assertEqual(len(self.store.vectors), 150)

    def test_second_run_indexes_nothing(self):   # IX-15
        self.run_prefix()
        result = self.run_prefix()
        self.assertEqual((result["indexed"], result["done"]), (0, True))

    def test_force_reindexes_all_and_keeps_places(self):   # IX-15, L-11
        self.run_prefix()
        self.store.places["1/000.jpg"] = {"lat": 1.0, "lon": 2.0, "place": "Kept", "country": "XX"}
        result = self.run_prefix(force=True)
        self.assertEqual(result["indexed"], 150)
        self.assertEqual(self.store.vectors["1/000.jpg"]["metadata"]["place"], "Kept")

    def test_stops_when_time_is_short_and_reports_remaining(self):   # IX-16
        times = iter([10 * 60_000, 10 * 60_000, 1_000])   # time for two batches, then less than the margin
        result = self.run_prefix(left=lambda: next(times))
        self.assertEqual((result["indexed"], result["remaining"], result["done"]), (32, 118, False))

    def test_invalid_images_are_counted_and_not_retried_forever(self):
        with mock.patch.object(indexer.image_store, "load_images",
                               side_effect=lambda bucket, keys: (list(keys)[:-1], [support.loaded_image()] * (len(keys) - 1))):
            result = self.run_prefix()
        self.assertEqual(result["indexed"] + result["invalid"], 150)
        self.assertEqual(result["remaining"], 0)


if __name__ == "__main__":
    unittest.main()
