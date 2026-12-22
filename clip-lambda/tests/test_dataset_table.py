"""Checks on the built table geo/dataset_places.json (local file, no AWS). Skipped when the file is absent."""

import json
import unittest

import support

TABLE_FILE = support.ROOT / "geo" / "dataset_places.json"
CAPTIONS = support.ROOT / "train" / "captions.jsonl"

# Well-known landmarks, position from general knowledge: (name part, lat, lon). Allowed error: 1 degree.
GOLDEN = [("Mount Rainier", 46.85, -121.76), ("Westminster Bridge", 51.50, -0.12),
          ("Happy Valley Racecourse", 22.27, 114.18), ("Jotunheimen", 61.63, 8.30),
          ("Ilulissat", 69.22, -51.10), ("Pacific Aviation Museum", 21.36, -157.96),
          ("Tron Kirk", 55.95, -3.19), ("Hernen", 51.84, 5.68), ("Niasvi", 53.22, 26.69),
          ("Universidade de S", -23.56, -46.73)]


@unittest.skipUnless(TABLE_FILE.exists(), "geo/dataset_places.json not built")
class DatasetTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = json.loads(TABLE_FILE.read_text(encoding="utf-8"))
        cls.landmarks = {k: v for k, v in cls.table["landmarks"].items() if v}

    def test_every_photo_points_to_a_listed_landmark(self):   # L-9
        missing = {lid for lid in self.table["photos"].values() if lid not in self.table["landmarks"]}
        self.assertEqual(missing, set())

    def test_coordinates_are_valid(self):   # L-9
        for lid, place in self.landmarks.items():
            with self.subTest(landmark=lid):
                self.assertTrue(-90 <= place["lat"] <= 90 and -180 <= place["lon"] <= 180)
                self.assertIn(place["source"], {"wikidata", "geocoder"})
                self.assertTrue(place["place"])

    def test_most_landmarks_have_a_place(self):   # L-9
        self.assertGreaterEqual(len(self.landmarks) / len(self.table["landmarks"]), 0.9)

    @unittest.skipUnless(CAPTIONS.exists(), "train/captions.jsonl absent")
    def test_every_captioned_photo_is_in_the_table(self):   # L-9
        ids = {json.loads(line)["key"].rpartition("/")[2].rpartition(".")[0]
               for line in CAPTIONS.read_text(encoding="utf-8").splitlines() if line.strip()}
        self.assertEqual(ids - set(self.table["photos"]), set())

    def test_golden_landmarks_are_where_they_should_be(self):   # L-9 / L-10
        for name, lat, lon in GOLDEN:
            hits = [p for p in self.landmarks.values() if name.lower() in p["place"].lower()]
            with self.subTest(name=name):
                if not hits:
                    self.skipTest("name not in this table build")
                self.assertTrue(any(abs(p["lat"] - lat) <= 1 and abs(p["lon"] - lon) <= 1 for p in hits), hits)


if __name__ == "__main__":
    unittest.main()
