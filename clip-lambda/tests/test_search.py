"""The search policy in service.search: area first, then every photo of the sample against the threshold, Bedrock last."""

import unittest
from types import SimpleNamespace
from unittest import mock

import support

from common.area import Area

service = support.import_service()


def photo(name, similarity):
    return {"image": name, "similarity": similarity, "place": ""}


AREA = Area("Japan", country=("JP",))


class Search(unittest.TestCase):
    def setUp(self):
        self.sample = [photo(f"{i}.jpg", s) for i, s in enumerate((0.31, 0.29, 0.27, 0.26, 0.20))]
        self.query = mock.Mock(return_value=self.sample)
        self.verify = mock.Mock(return_value=["4.jpg"])
        self.locate = mock.Mock(return_value=None)
        self.fakes = {"index": SimpleNamespace(query=self.query), "encoder": SimpleNamespace(embed_text=lambda text: [0.0]),
                      "judge": SimpleNamespace(verify=self.verify), "locate": self.locate}
        for name, value in (("FALLBACK_MODEL_ID", "test-model"), ("CONFIDENCE_MIN", 0.27), ("FALLBACK_CANDIDATES", 10), ("TOP_K", 5)):
            patcher = mock.patch.object(service.config, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def search(self, query):
        return service.search(query, **self.fakes)

    def keys(self, results):
        return [r["image"] for r in results]

    def test_ten_photos_are_taken_from_the_index(self):
        self.search("a castle")
        self.assertEqual(self.query.call_args.args[1], 10)

    def test_each_photo_must_reach_the_threshold_not_only_the_first(self):
        found = self.search("a castle")
        self.assertEqual(self.keys(found.results), ["0.jpg", "1.jpg", "2.jpg"])
        self.assertEqual((found.source, found.confident), ("index", True))
        self.verify.assert_not_called()

    def test_bedrock_only_when_no_photo_matches(self):
        self.query.return_value = [photo("a.jpg", 0.25), photo("b.jpg", 0.20)]
        self.verify.return_value = ["b.jpg"]
        found = self.search("a castle")
        self.assertEqual((self.keys(found.results), found.source, found.confident), (["b.jpg"], "bedrock", False))
        self.assertEqual(len(self.verify.call_args.args[1]), 2)   # the whole sample is judged

    def test_bedrock_failure_returns_the_index_sample(self):
        self.query.return_value = [photo("a.jpg", 0.25)]
        self.verify.side_effect = RuntimeError("throttled")
        found = self.search("a castle")
        self.assertEqual((self.keys(found.results), found.source), (["a.jpg"], "index"))

    def test_empty_index_does_not_call_bedrock(self):
        self.query.return_value = []
        self.assertEqual(self.search("a castle").results, [])
        self.verify.assert_not_called()

    def test_area_is_applied_before_the_threshold(self):
        self.locate.return_value = ("a castle", iter([AREA]), False)
        found = self.search("a castle in Japan")
        self.assertEqual(self.query.call_args.args[2], AREA)
        self.assertEqual((found.area, found.approximate, len(found.results)), ("Japan", False, 3))

    def test_area_without_photos_goes_to_the_next_area_then_to_an_empty_answer(self):
        second = Area("Honshu", True, country=("JP",))
        self.locate.return_value = ("a castle", iter([AREA, second]), False)
        self.query.side_effect = [[], []]
        found = self.search("a castle in Antarctica")
        self.assertEqual((found.results, found.source, found.confident, found.area), ([], "index", False, ""))
        self.assertEqual(self.query.call_count, 2)   # no search everywhere
        self.verify.assert_not_called()

    def test_bedrock_judges_the_what_without_the_place(self):
        self.locate.return_value = ("a castle", iter([AREA]), False)
        self.query.return_value = [photo("a.jpg", 0.24)]
        self.search("a castle in Japan")
        self.assertEqual(self.verify.call_args.args[0], "a castle")

    def test_area_photos_below_the_threshold_go_to_bedrock_inside_the_area(self):
        self.locate.return_value = ("a castle", iter([AREA]), False)
        self.query.return_value = [photo("a.jpg", 0.24), photo("b.jpg", 0.22)]
        self.verify.return_value = ["a.jpg"]
        found = self.search("a castle in Japan")
        self.assertEqual((self.keys(found.results), found.source, found.area), (["a.jpg"], "bedrock", "Japan"))

    def test_a_bare_place_name_needs_no_similarity_threshold(self):   # "Vietnam": location is the match
        self.locate.return_value = ("Vietnam", iter([AREA]), True)
        self.query.return_value = [photo("a.jpg", 0.22), photo("b.jpg", 0.20)]
        found = self.search("Vietnam")
        self.assertEqual((self.keys(found.results), found.source, found.confident, found.area),
                         (["a.jpg", "b.jpg"], "index", True, "Japan"))
        self.verify.assert_not_called()

    def test_a_bare_name_that_is_not_a_place_is_an_ordinary_search(self):
        self.locate.return_value = ("castle", iter([]), True)
        self.assertEqual(len(self.search("castle").results), 3)   # the threshold still applies

    def test_without_a_fallback_model_the_sample_is_returned_as_before(self):
        with mock.patch.object(service.config, "FALLBACK_MODEL_ID", ""):
            found = self.search("a castle")
        self.assertEqual((len(found.results), found.source), (5, "index"))
        self.assertEqual(self.query.call_args.args[1], 5)


if __name__ == "__main__":
    unittest.main()
