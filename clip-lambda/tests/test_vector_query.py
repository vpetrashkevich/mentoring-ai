"""Search results built from the index (vector_query.query) and the area filters. No AWS calls."""

import unittest
from unittest import mock

import support  # noqa: F401

from common import vector_query
from common.area import Area


def query(vectors):
    with mock.patch.object(vector_query._client, "query_vectors", return_value={"vectors": vectors}):
        return vector_query.query([0.0] * 512)


class Query(unittest.TestCase):
    def test_place_and_exact_coordinates(self):   # rounding for the public answer is done in app.lambda_handler
        [result] = query([{"key": "a.jpg", "distance": 0.25,
                           "metadata": {"place": "Paris, France", "lat": 48.858222, "lon": 2.2945}}])
        self.assertEqual(result, {"image": "a.jpg", "similarity": 0.75, "place": "Paris, France",
                                  "lat": 48.858222, "lon": 2.2945})

    def test_country_is_returned_and_the_area_filter_is_passed_on(self):
        flt = {"country": {"$in": ["KH"]}}
        with mock.patch.object(vector_query._client, "query_vectors", return_value={"vectors": [
                {"key": "a.jpg", "distance": 0.1, "metadata": {"country": "KH"}}]}) as call:
            [result] = vector_query.query([0.0] * 512, 5, Area("Cambodia", country=("KH",)))
        self.assertEqual(call.call_args.kwargs["filter"], flt)
        self.assertEqual(result["country"], "KH")

    def test_no_filter_when_none_given(self):
        with mock.patch.object(vector_query._client, "query_vectors", return_value={"vectors": []}) as call:
            vector_query.query([0.0] * 512)
        self.assertNotIn("filter", call.call_args.kwargs)

    def test_photo_without_place_has_no_coordinates(self):
        [result] = query([{"key": "a.jpg", "distance": 0.5, "metadata": {"folder": "1"}}])
        self.assertEqual(result, {"image": "a.jpg", "similarity": 0.5, "place": ""})


BOX = (2.2, 48.8, 2.5, 48.9)
BOX_FILTER = {"$and": [{"lat": {"$gte": 48.8}}, {"lat": {"$lte": 48.9}}, {"lon": {"$gte": 2.2}}, {"lon": {"$lte": 2.5}}]}


class AreaFilter(unittest.TestCase):
    def test_a_country_and_its_territories(self):
        self.assertEqual(vector_query.area_filter(Area("France", country=("FR", "RE"), final=True)),
                         {"country": {"$in": ["FR", "RE"]}})

    def test_one_exact_country_with_a_locality_or_a_region(self):
        self.assertEqual(vector_query.area_filter(Area("Paris", country="FR", locality="Paris")),
                         {"$and": [{"country": {"$eq": "FR"}}, {"locality": {"$eq": "Paris"}}]})
        self.assertEqual(vector_query.area_filter(Area("Bavaria", country="DE", region="Bavaria")),
                         {"$and": [{"country": {"$eq": "DE"}}, {"region": {"$eq": "Bavaria"}}]})

    def test_exact_country_and_a_box(self):
        self.assertEqual(vector_query.area_filter(Area("Paris", country="FR", box=BOX)),
                         {"$and": [{"country": {"$eq": "FR"}}, BOX_FILTER]})

    def test_countries_of_a_model_answer_with_and_without_a_box(self):
        self.assertEqual(vector_query.area_filter(Area("Alps", True, country=("FR", "CH"), box=BOX)),
                         {"$and": [{"country": {"$in": ["FR", "CH"]}}, BOX_FILTER]})
        self.assertEqual(vector_query.area_filter(Area("Scandinavia", True, country=("NO", "SE"))),
                         {"country": {"$in": ["NO", "SE"]}})

    def test_alternatives_are_an_or(self):   # "Springfield": all of them, none guessed
        area = Area("Springfield", alternatives=(Area("", country="US", locality="Springfield"),
                                                 Area("", country="AU", locality="Springfield")))
        self.assertEqual(vector_query.area_filter(area), {"$or": [
            {"$and": [{"country": {"$eq": "US"}}, {"locality": {"$eq": "Springfield"}}]},
            {"$and": [{"country": {"$eq": "AU"}}, {"locality": {"$eq": "Springfield"}}]}]})


if __name__ == "__main__":
    unittest.main()
