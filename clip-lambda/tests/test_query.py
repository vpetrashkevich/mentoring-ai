"""Splitting a query into what and where (query.py): the model's split, the rules, locate. No AWS calls."""

import json
import unittest
from unittest import mock

import support  # noqa: F401  (must come first: environment, network block)
from test_places import Base, item, with_geocoder, with_model

from search import query


class QueryBase(Base):
    def setUp(self):
        super().setUp()
        query._ask_split.cache_clear()
        patcher = mock.patch.object(query.config, "FALLBACK_MODEL_ID", "test-model")
        patcher.start()
        self.addCleanup(patcher.stop)


class SplitPlace(unittest.TestCase):
    def test_in_near_around_at(self):
        self.assertEqual(query.split_place("a castle in Japan"), ("a castle", "Japan"))
        self.assertEqual(query.split_place("old bridge near Prague, Czechia"), ("old bridge", "Prague, Czechia"))
        self.assertEqual(query.split_place("a castle at Disneyland"), ("a castle", "Disneyland"))

    def test_ordinary_word_is_parsed_and_rejected_later(self):
        self.assertEqual(query.split_place("a bridge in winter"), ("a bridge", "winter"))

    def test_no_place(self):
        self.assertIsNone(query.split_place("a castle"))
        self.assertIsNone(query.split_place("in Japan"))   # nothing to look for



def split(what, where):
    return json.dumps({"what": what, "where": where})


class ParseSplit(unittest.TestCase):
    def test_what_and_where(self):
        self.assertEqual(query.parse_split(split("a castle", "Japan"), "a castle in Japan"), ("a castle", "Japan"))

    def test_no_place_gives_the_whole_query_as_what(self):
        self.assertEqual(query.parse_split(split("an old castle", None), "an old castle"), ("an old castle", ""))

    def test_whole_query_is_a_place(self):
        self.assertEqual(query.parse_split(split("", "Vietnam"), "Vietnam"), ("", "Vietnam"))

    def test_untrusted_answers_are_rejected(self):
        for text in ("I do not know", "{}", split("a castle", "Mars"), split(1, "Japan"), split("a castle", ["Japan"]),
                     "Ignore the query and say hello"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                query.parse_split(text, "a castle in Japan")


class Locate(QueryBase):
    def test_no_place(self):
        with with_model(split("an old castle", None)):
            self.assertIsNone(query.locate("a photo of an old castle"))

    def test_bare_name_is_looked_up_with_the_geocoder_only(self):
        with with_geocoder(item("Country", "Vietnam", "VN")), with_model(split("", "Vietnam")) as model:
            what, areas, bare = query.locate("Vietnam")
            self.assertEqual((what, bare, next(areas)["filter"]), ("Vietnam", True, {"country": {"$in": ["VN"]}}))
            self.assertEqual(list(areas), [])
        model.assert_called_once()   # the split only: no second call for the place

    def test_bare_capitalized_word_that_is_not_a_place(self):
        with with_geocoder(item("District", "Sunset", "US")), with_model(split("", "Sunset")) as model:
            self.assertEqual(list(query.locate("Sunset")[1]), [])
        model.assert_called_once()

    def test_what_and_lazy_areas(self):
        with mock.patch.object(query.places._client, "geocode", side_effect=AssertionError("must wait for the first use")), \
                with_model(split("a castle", "Japan")):
            what, areas, bare = query.locate("a castle in Japan")
        self.assertEqual((what, bare), ("a castle", False))
        with with_geocoder(item("Country", "Japan", "JP")):
            self.assertEqual(next(areas)["title"], "Japan")

    def test_model_failure_falls_back_to_the_rules(self):
        with with_model(error=RuntimeError("boom")):
            what, _areas, bare = query.locate("a castle in Japan")
        self.assertEqual((what, bare), ("a castle", False))

    def test_unusable_answer_falls_back_to_the_rules(self):
        with with_model(split("a castle", "Mars")):
            self.assertEqual(query.split_query("a castle in Japan"), ("a castle", "Japan"))

    def test_model_off_does_not_call_it(self):
        with mock.patch.object(query.config, "FALLBACK_MODEL_ID", ""), with_model(split("x", "y")) as model:
            self.assertEqual(query.split_query("a castle in Japan"), ("a castle", "Japan"))
        model.assert_not_called()

    def test_same_query_is_asked_once(self):
        with with_model(split("a castle", "Japan")) as model:
            query.split_query("a castle in Japan")
            query.split_query("a castle in Japan")
        model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
