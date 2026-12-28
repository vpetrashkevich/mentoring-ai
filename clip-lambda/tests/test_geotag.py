"""Finding a photo's place at indexing time (geotag.py, image_store.load_image). No AWS calls."""

import io
import unittest
from unittest import mock

import support
from PIL import Image

from common import image_store
from indexing import geotag
from search import fallback

TABLE = {"photos": {"0010089264bb0573": "7", "00100b5252453ed9": "8"},
         "landmarks": {"7": {"lat": 1.0, "lon": 2.0, "place": "Kopaonik", "country": "RS", "source": "wikidata"},
                       "8": None}}


def load(data: bytes, metadata: dict | None = None) -> Image.Image:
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
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.info["s3_metadata"], {"landmark": "Nagoya Castle"})
        self.assertIsNotNone(geotag.position_from_gps(image.info["exif_gps"]))

    def test_photo_without_gps(self):
        self.assertEqual(load(support.jpeg_bytes()).info["exif_gps"], {})

    def test_damaged_exif_keeps_the_photo(self):   # IX-4 (EXIF part)
        with mock.patch.object(Image.Image, "getexif", side_effect=ValueError("bad exif")):
            image = load(support.jpeg_bytes(support.ODAIBA))
        self.assertEqual(image.info["exif_gps"], {})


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
        with mock.patch.object(fallback.image_store, "load_image", return_value=image):
            sent = Image.open(io.BytesIO(fallback._jpeg("key.jpg")))
        self.assertFalse(dict(sent.getexif().get_ifd(0x8825)))
        self.assertNotIn("exif", sent.info)


if __name__ == "__main__":
    unittest.main()
