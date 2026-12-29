"""Finding a photo's place at indexing time (geotag.py, image_store.load_image). No AWS calls."""

import io
import unittest
from unittest import mock

import support
from botocore.exceptions import ClientError
from PIL import Image

from common import image_store
from indexing import geotag

TABLE = {"photos": {"0010089264bb0573": "7", "00100b5252453ed9": "8"},
         "landmarks": {"7": {"lat": 1.0, "lon": 2.0, "place": "Kopaonik", "country": "RS", "source": "wikidata"},
                       "8": None}}


def load(data: bytes, metadata: dict | None = None) -> image_store.LoadedImage:
    with mock.patch.object(image_store._s3, "get_object", return_value=support.s3_object(data, metadata)):
        return image_store.load_image("bucket", "key.jpg")


class PositionFromGps(unittest.TestCase):
    def test_north_east(self):
        lat, lon = geotag.position_from_gps(support.ODAIBA)
        self.assertAlmostEqual(lat, 35.6313, places=3)
        self.assertAlmostEqual(lon, 139.7778, places=3)

    def test_south_west_signs(self):   # L-2
        self.assertEqual(geotag.position_from_gps({1: "S", 2: (10, 0, 0), 3: "W", 4: (20, 30, 0)}), (-10.0, -20.5))

    def test_unusable_blocks_give_none(self):   # L-2
        for gps in ({},
                    {1: "N", 2: (0, 0, 0), 3: "E", 4: (0, 0, 0)},          # "no fix" (0, 0)
                    {1: "N", 2: (95, 0, 0), 3: "E", 4: (10, 0, 0)},        # latitude out of range
                    {1: "N", 2: (10, 0, 0), 3: "E", 4: (181, 0, 0)},       # longitude out of range
                    {1: "N", 2: "garbage", 3: "E", 4: (1, 1, 1)},
                    {1: "N", 2: (1, 1, 1)}):                               # half of the block
            with self.subTest(gps=gps):
                self.assertIsNone(geotag.position_from_gps(gps))


class LoadImage(unittest.TestCase):
    def test_keeps_gps_metadata_and_rgb(self):
        image = load(support.jpeg_bytes(support.ODAIBA), {"landmark": "Nagoya Castle"})
        self.assertEqual(image.pixels.mode, "RGB")
        self.assertEqual(image.s3_metadata, {"landmark": "Nagoya Castle"})
        self.assertIsNotNone(geotag.position_from_gps(image.gps))

    def test_photo_without_gps(self):
        self.assertEqual(load(support.jpeg_bytes()).gps, {})

    def test_damaged_exif_keeps_the_photo(self):   # IX-4 (EXIF part)
        with mock.patch.object(Image.Image, "getexif", side_effect=ValueError("bad exif")):
            image = load(support.jpeg_bytes(support.ODAIBA))
        self.assertEqual(image.gps, {})


class ByDataset(unittest.TestCase):
    def setUp(self):
        for patcher in (mock.patch.object(geotag.config, "DATASET_PLACES", "s3://bucket/table.json"),
                        mock.patch.object(geotag, "_dataset_table", return_value=TABLE)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_known_photo(self):
        self.assertEqual(geotag.by_dataset("1/0010089264bb0573.jpg"),
                         {"lat": 1.0, "lon": 2.0, "place": "Kopaonik", "country": "RS"})

    def test_region_and_city_of_the_table_are_passed_on(self):
        table = {"photos": {"abc": "1"}, "landmarks": {"1": {"lat": 1.0, "lon": 2.0, "place": "X", "country": "DE",
                                                                "region": "Bavaria", "locality": "Munich", "admin": True}}}
        with mock.patch.object(geotag, "_dataset_table", return_value=table):
            self.assertEqual(geotag.by_dataset("1/abc.jpg"), {"lat": 1.0, "lon": 2.0, "place": "X", "country": "DE",
                                                              "region": "Bavaria", "locality": "Munich"})

    def test_only_the_id_matters_not_the_folder(self):   # L-4
        for key in ("geo-test/0010089264bb0573.jpg", "0010089264bb0573.jpg", "5/x/0010089264bb0573.JPG"):
            with self.subTest(key=key):
                self.assertEqual(geotag.by_dataset(key)["place"], "Kopaonik")

    def test_landmark_without_place_and_unknown_id(self):
        self.assertIsNone(geotag.by_dataset("1/00100b5252453ed9.jpg"))
        self.assertIsNone(geotag.by_dataset("1/ffffffffffffffff.jpg"))

    def test_feature_off(self):
        with mock.patch.object(geotag.config, "DATASET_PLACES", ""), \
                mock.patch.object(geotag, "_dataset_table", side_effect=AssertionError("must not be read")):
            self.assertIsNone(geotag.by_dataset("1/0010089264bb0573.jpg"))


class LocatePhoto(unittest.TestCase):
    def setUp(self):
        self.gps = load(support.jpeg_bytes(support.ODAIBA), {"landmark": "Nagoya Castle"})
        self.plain = load(support.jpeg_bytes(), {"landmark": "Nagoya Castle"})
        self.bare = load(support.jpeg_bytes())
        self.by_position = self.patch("by_position", {"place": "gps"})
        self.by_dataset = self.patch("by_dataset", {"place": "dataset"})
        self.by_name = self.patch("by_name", {"place": "name"})

    def patch(self, name, value):
        patcher = mock.patch.object(geotag, name, return_value=value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def test_priority_matrix(self):   # L-1
        self.assertEqual(geotag.locate_photo("k.jpg", self.gps), {"place": "gps"})
        self.by_dataset.assert_not_called()
        self.by_name.assert_not_called()
        self.assertEqual(geotag.locate_photo("k.jpg", self.plain), {"place": "dataset"})
        self.by_name.assert_not_called()
        self.by_dataset.return_value = None
        self.assertEqual(geotag.locate_photo("k.jpg", self.plain), {"place": "name"})
        self.assertIsNone(geotag.locate_photo("k.jpg", self.bare))
        self.by_position.assert_called_once()

    def test_landmark_metadata_is_not_used_when_dataset_knows_the_photo(self):   # L-5
        geotag.locate_photo("k.jpg", self.plain)
        self.by_name.assert_not_called()

    def test_gps_service_failure_does_not_stop_indexing(self):   # L-6
        self.by_position.side_effect = RuntimeError("boom")
        self.assertIsNone(geotag.locate_photo("k.jpg", self.gps))
        self.by_dataset.assert_not_called()      # GPS is the most trusted source: a failure does not hand the photo to a weaker one
        self.by_name.assert_not_called()

    def test_table_failure_does_not_stop_indexing(self):   # L-6
        self.by_dataset.side_effect = RuntimeError("table unreadable")
        self.assertIsNone(geotag.locate_photo("k.jpg", self.bare))       # nothing else to try

    def test_table_failure_falls_through_to_landmark_metadata(self):   # L-6
        self.by_dataset.side_effect = RuntimeError("table unreadable")
        self.assertEqual(geotag.locate_photo("k.jpg", self.plain), {"place": "name"})

    def test_table_and_name_failure_does_not_stop_indexing(self):   # L-6
        self.by_dataset.side_effect = RuntimeError("table unreadable")
        self.by_name.side_effect = RuntimeError("service down")
        self.assertIsNone(geotag.locate_photo("k.jpg", self.plain))


def labels_file(photos: dict, names: dict) -> bytes:
    """A gld_labels.npz as geo/build_labels.py writes it: photo id (hex) -> landmark id, landmark id -> name."""
    import json

    import numpy as np
    order = sorted(photos)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, ids=np.array([int(i, 16) for i in order], dtype=np.uint64),
                        landmarks=np.array([photos[i] for i in order], dtype=np.int32),
                        names=np.frombuffer(json.dumps(names).encode("utf-8"), dtype=np.uint8))
    return buffer.getvalue()


class FromLabels(unittest.TestCase):
    def setUp(self):
        raw = labels_file({"0010089264bb0573": 7, "00100b5252453ed9": 8}, {"7": "Kopaonik", "8": "Nagoya Castle"})
        geotag._labels.cache_clear()
        self.addCleanup(geotag._labels.cache_clear)
        for patcher in (mock.patch.object(geotag.config, "DATASET_LABELS", "s3://bucket/geo/gld_labels.npz"),
                        mock.patch.object(geotag._s3, "get_object", side_effect=lambda **kw: {"Body": io.BytesIO(raw)})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_name_of_the_landmark_by_the_file_name(self):
        self.assertEqual(geotag.landmark_of("3/0010089264bb0573.jpg"), "Kopaonik")
        self.assertEqual(geotag.landmark_of("4/00100B5252453ED9.JPG"), "Nagoya Castle")

    def test_unknown_photo_and_not_a_dataset_id(self):
        self.assertIsNone(geotag.landmark_of("3/ffffffffffffffff.jpg"))
        self.assertIsNone(geotag.landmark_of("holiday.jpg"))

    def test_off_when_no_labels_are_configured(self):
        with mock.patch.object(geotag.config, "DATASET_LABELS", ""):
            self.assertIsNone(geotag.landmark_of("3/0010089264bb0573.jpg"))

    def test_the_name_is_searched_as_a_place(self):
        with mock.patch.object(geotag, "by_name", return_value={"place": "Kopaonik"}) as by_name:
            self.assertEqual(geotag.from_labels("3/0010089264bb0573.jpg", support.loaded_image()), {"place": "Kopaonik"})
        by_name.assert_called_once_with("Kopaonik")

    def test_unreadable_labels_do_not_stop_the_next_source(self):
        with mock.patch.object(geotag._s3, "get_object", side_effect=RuntimeError("denied")), \
                self.assertLogs(geotag.logger, "ERROR"):
            self.assertIsNone(geotag.from_labels("3/0010089264bb0573.jpg", support.loaded_image()))

    def test_default_location_is_next_to_the_places_table(self):
        import importlib
        with mock.patch.dict("os.environ", {"DATASET_PLACES": "s3://b/geo/dataset_places.json", "DATASET_LABELS": ""}):
            self.assertEqual(importlib.reload(geotag.config).DATASET_LABELS, "s3://b/geo/gld_labels.npz")
        importlib.reload(geotag.config)


class FromPicture(unittest.TestCase):
    def ask(self, answer=None, error=None):
        patcher = mock.patch.object(geotag.Bedrock, "converse_sync", return_value=answer, side_effect=error)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        patcher = mock.patch.object(geotag.config, "FALLBACK_MODEL_ID", "test-model")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_named_landmark_is_searched_and_the_picture_has_no_gps(self):
        model = self.ask('{"name": "Nagoya Castle"}')
        with mock.patch.object(geotag, "by_name", return_value={"place": "Nagoya Castle"}) as by_name:
            place = geotag.from_picture("k.jpg", support.loaded_image(gps=support.ODAIBA))
        self.assertEqual(place, {"place": "Nagoya Castle"})
        by_name.assert_called_once_with("Nagoya Castle")
        sent = Image.open(io.BytesIO(model.call_args.args[0][1]["image"]["source"]["bytes"]))
        self.assertFalse(dict(sent.getexif().get_ifd(0x8825)))

    def test_no_answer_means_no_place(self):
        for answer in ('{"name": null}', "I do not know", '{"name": "ab"}', '{"name": 5}'):
            with self.subTest(answer=answer):
                self.ask(answer)
                with mock.patch.object(geotag, "by_name", side_effect=AssertionError("must not search")):
                    self.assertIsNone(geotag.from_picture("k.jpg", support.loaded_image()))

    def test_throttling_is_waited_out_and_then_asked_again(self):
        throttled = ClientError({"Error": {"Code": "ThrottlingException", "Message": "x"}}, "Converse")
        model = self.ask(error=[throttled, throttled, '{"name": "Nagoya Castle"}'])
        with mock.patch.object(geotag.time, "sleep") as sleep, mock.patch.object(geotag, "by_name", return_value={"place": "N"}):
            self.assertEqual(geotag.from_picture("k.jpg", support.loaded_image()), {"place": "N"})
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [3, 6])
        self.assertEqual(model.call_count, 3)

    def test_throttling_that_never_stops_gives_up_and_other_errors_are_not_retried(self):
        throttled = ClientError({"Error": {"Code": "ThrottlingException", "Message": "x"}}, "Converse")
        model = self.ask(error=throttled)
        with mock.patch.object(geotag.time, "sleep"), self.assertRaises(ClientError):
            geotag.from_picture("k.jpg", support.loaded_image())
        self.assertEqual(model.call_count, 4)
        model = self.ask(error=ClientError({"Error": {"Code": "AccessDeniedException", "Message": "x"}}, "Converse"))
        with mock.patch.object(geotag.time, "sleep") as sleep, self.assertRaises(ClientError):
            geotag.from_picture("k.jpg", support.loaded_image())
        sleep.assert_not_called()

    def test_off_when_bedrock_is_off(self):
        model = self.ask("{}")
        with mock.patch.object(geotag.config, "FALLBACK_MODEL_ID", ""):
            self.assertIsNone(geotag.from_picture("k.jpg", support.loaded_image()))
        model.assert_not_called()


class SourceOrder(unittest.TestCase):
    def test_order_is_gps_dataset_metadata_labels_picture(self):
        self.assertEqual([s.__name__ for s in geotag.SOURCES],
                         ["from_gps", "from_dataset", "from_landmark_name", "from_labels", "from_picture"])


class ByPosition(unittest.TestCase):
    def reverse(self, address):
        patcher = mock.patch.object(geotag._places, "reverse_geocode", return_value={"ResultItems": [{"Address": address}]})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_country_region_and_city_are_kept(self):
        self.reverse({"Locality": "Paris", "Region": {"Name": "Ile-de-France"}, "Country": {"Code2": "FR", "Name": "France"}})
        self.assertEqual(geotag.by_position(48.858, 2.2945),
                         {"lat": 48.858, "lon": 2.2945, "place": "Paris, France", "country": "FR",
                          "region": "Ile-de-France", "locality": "Paris"})

    def test_open_sea_has_no_region_or_city(self):
        self.reverse({})
        result = geotag.by_position(0.5, -30.0)
        self.assertEqual((result["place"], result["country"]), ("", ""))
        self.assertNotIn("region", result)
        self.assertNotIn("locality", result)


class ByName(unittest.TestCase):
    def search(self, title, place_type="PointOfInterest"):
        item = {"PlaceType": place_type, "Title": title, "Position": [10.0, 20.0],
                "Address": {"Country": {"Code2": "DE"}}}
        patcher = mock.patch.object(geotag._places, "search_text", return_value={"ResultItems": [item]})
        patcher.start()
        self.addCleanup(patcher.stop)
        geotag.by_name.cache_clear()

    def test_name_match_is_accepted(self):   # L-7
        self.search("Nagoya Castle")
        self.assertEqual(geotag.by_name("Nagoya Castle"),
                         {"lat": 20.0, "lon": 10.0, "place": "Nagoya Castle", "country": "DE"})

    def test_wrong_match_is_dropped(self):   # L-7
        self.search("Autoskola Renner")
        self.assertIsNone(geotag.by_name("Brenner railway"))

    def test_not_a_point_of_interest_is_dropped(self):
        self.search("Nagoya", "Locality")
        self.assertIsNone(geotag.by_name("Nagoya Castle"))


class Privacy(unittest.TestCase):
    def test_jpeg_sent_to_bedrock_has_no_gps(self):
        image = load(support.jpeg_bytes(support.ODAIBA))
        service = support.import_service()
        with mock.patch.object(service.image_store, "load_image", return_value=image):
            sent = Image.open(io.BytesIO(service.load_jpeg("key.jpg")))
        self.assertFalse(dict(sent.getexif().get_ifd(0x8825)))
        self.assertNotIn("exif", sent.info)


if __name__ == "__main__":
    unittest.main()
