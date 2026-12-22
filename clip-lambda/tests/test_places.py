"""Place names in search queries (places.py): parsing, the cascade of areas, the model's answer. No AWS calls."""

import json
import unittest
from unittest import mock

import support  # noqa: F401  (must come first: environment, network block)
import places


def item(kind, title, country, region="", locality="", score=1.0, view=(0.0, 0.0, 1.0, 1.0)):
    address = {"Country": {"Code2": country}, "Region": {"Name": region}, "Locality": locality}
    return {"PlaceType": kind, "Title": title, "MapView": list(view), "MatchScores": {"Overall": score}, "Address": address}


def with_geocoder(*items):
    return mock.patch.object(places._client, "geocode", return_value={"ResultItems": list(items)})


def with_model(text=None, error=None):
    return mock.patch.object(places.fallback, "converse_text", return_value=text, side_effect=error)


class Base(unittest.TestCase):
    def setUp(self):
        places._geocode.cache_clear()
        places._ask_model.cache_clear()
        patcher = mock.patch.object(places.config, "FALLBACK_MODEL_ID", "test-model")
        patcher.start()
        self.addCleanup(patcher.stop)


class SplitPlace(unittest.TestCase):
    def test_in_near_around_at(self):
        self.assertEqual(places.split_place("a castle in Japan"), ("a castle", "Japan"))
        self.assertEqual(places.split_place("old bridge near Prague, Czechia"), ("old bridge", "Prague, Czechia"))
        self.assertEqual(places.split_place("a castle at Disneyland"), ("a castle", "Disneyland"))

    def test_ordinary_word_is_parsed_and_rejected_later(self):
        self.assertEqual(places.split_place("a bridge in winter"), ("a bridge", "winter"))

    def test_no_place(self):
        self.assertIsNone(places.split_place("a castle"))
        self.assertIsNone(places.split_place("in Japan"))   # nothing to look for


class IsUsable(unittest.TestCase):
    def test_accepted(self):
        self.assertTrue(places.is_usable("Country", 1.0, "japan"))        # lowercase country is fine
        self.assertTrue(places.is_usable("Locality", 1.0, "Prague"))
        self.assertTrue(places.is_usable("Locality", 1.0, "the Hague"))   # a leading "the" is skipped

    def test_rejected(self):
        self.assertFalse(places.is_usable("Locality", 1.0, "winter"))     # ordinary word that is also a town
        self.assertFalse(places.is_usable("PointOfInterest", 1.0, "The Sun"))
        self.assertFalse(places.is_usable("Country", 0.8, "Japan"))       # weak match


class GeocoderAreas(Base):
    def test_country_filters_by_code_without_a_box(self):
        with with_geocoder(item("Country", "Cambodia", "KH")):
            [area] = list(places.areas("Cambodia"))
        self.assertEqual(area["filter"], {"country": {"$in": ["KH"]}})
        self.assertFalse(area["approximate"])

    def test_country_includes_its_overseas_territories(self):
        with with_geocoder(item("Country", "France", "FR")):
            [area] = list(places.areas("France"))
        self.assertIn("RE", area["filter"]["country"]["$in"])
        self.assertIn("GF", area["filter"]["country"]["$in"])

    def test_territory_itself_is_not_widened(self):
        with with_geocoder(item("Country", "Hong Kong SAR", "HK")):
            [area] = list(places.areas("Hong Kong"))
        self.assertEqual(area["filter"], {"country": {"$in": ["HK"]}})

    def test_country_without_photos_does_not_ask_the_model(self):
        with with_geocoder(item("Country", "Cambodia", "KH")), with_model("{}") as model:
            list(places.areas("Cambodia"))   # the caller found nothing and asks for the next area
        model.assert_not_called()

    def test_city_tries_names_then_country_and_box(self):
        with with_geocoder(item("Locality", "Paris", "FR", "Ile-de-France", "Paris", view=(2.2, 48.8, 2.5, 48.9))):
            names, box = list(places.areas("Paris"))[:2]
        self.assertEqual(names["filter"], {"$and": [{"country": {"$eq": "FR"}}, {"locality": {"$eq": "Paris"}}]})
        self.assertEqual(box["filter"]["$and"][0], {"country": {"$eq": "FR"}})
        self.assertIn({"lat": {"$gte": 48.8}}, box["filter"]["$and"][1]["$and"])

    def test_region_filters_by_region_name(self):
        with with_geocoder(item("Region", "Bavaria", "DE", "Bavaria")):
            names = next(places.areas("Bavaria"))
        self.assertEqual(names["filter"], {"$and": [{"country": {"$eq": "DE"}}, {"region": {"$eq": "Bavaria"}}]})

    def test_same_name_in_several_countries_is_an_or(self):   # "Springfield": all of them, none guessed
        with with_geocoder(item("Locality", "Springfield", "US", "Illinois", "Springfield"),
                           item("Locality", "Springfield", "AU", "Queensland", "Springfield")):
            names = next(places.areas("Springfield"))
        self.assertEqual([c["$and"][0]["country"]["$eq"] for c in names["filter"]["$or"]], ["US", "AU"])

    def test_box_crossing_the_antimeridian_is_skipped(self):
        with with_geocoder(item("Region", "Chukotka", "RU", "", view=(160.0, 62.0, -170.0, 70.0))):
            self.assertEqual(list(places.areas("Chukotka"))[:1], [])   # no region field -> no names area; box skipped

    def test_ordinary_word_matching_a_town_is_not_used(self):
        with with_geocoder(item("Locality", "Winter", "US", "Wisconsin", "Winter")), with_model('{"places": []}'):
            self.assertEqual(list(places.areas("winter")), [])


class ModelAreas(Base):
    ALPS = json.dumps({"places": [{"countries": ["FR", "CH", "IT", "AT", "DE", "SI", "LI"], "box": [5.9, 43.5, 16.5, 48.0]}]})

    def test_non_administrative_name_goes_to_the_model(self):
        with with_geocoder(item("District", "Alps, Milford", "US")), with_model(self.ALPS) as model:
            [area] = list(places.areas("the Alps"))
        self.assertTrue(area["approximate"])
        self.assertEqual(area["filter"]["$and"][0], {"country": {"$in": ["FR", "CH", "IT", "AT", "DE", "SI", "LI"]}})
        self.assertIn("the Alps", model.call_args.args[0])

    def test_town_with_no_photos_falls_back_to_the_model(self):   # "Scandinavia" is also a town in Wisconsin
        scandinavia = json.dumps({"places": [{"countries": ["NO", "SE", "DK"], "box": None}]})
        with with_geocoder(item("Locality", "Scandinavia", "US", "Wisconsin", "Scandinavia")), with_model(scandinavia):
            *geocoder, last = list(places.areas("Scandinavia"))
        self.assertEqual(len(geocoder), 2)
        self.assertEqual(last["filter"], {"country": {"$in": ["NO", "SE", "DK"]}})

    def test_several_places_make_an_or(self):
        parks = json.dumps({"places": [{"countries": ["US"], "box": [-118.0, 33.7, -117.8, 33.9]},
                                       {"countries": ["FR"], "box": [2.7, 48.8, 2.9, 48.9]}]})
        with with_geocoder(), with_model(parks):
            [area] = list(places.areas("Disneyland"))
        self.assertEqual(len(area["filter"]["$or"]), 2)

    def test_lowercase_ordinary_word_is_never_sent_to_the_model(self):
        with with_geocoder(), with_model('{"places": []}') as model:
            self.assertEqual(list(places.areas("winter")), [])
        model.assert_not_called()

    def test_model_switched_off(self):
        with with_geocoder(), with_model("{}") as model, mock.patch.object(places.config, "FALLBACK_MODEL_ID", ""):
            self.assertEqual(list(places.areas("Disneyland")), [])
        model.assert_not_called()

    def test_model_failure_gives_no_area(self):
        with with_geocoder(), with_model(error=RuntimeError("throttled")):
            self.assertEqual(list(places.areas("Disneyland")), [])

    def test_geocoder_failure_still_asks_the_model(self):
        with mock.patch.object(places._client, "geocode", side_effect=RuntimeError("boom")), with_model(self.ALPS):
            [area] = list(places.areas("the Alps"))
        self.assertTrue(area["approximate"])

    def test_answer_is_cached(self):
        with with_geocoder(), with_model(self.ALPS) as model:
            list(places.areas("the Alps"))
            list(places.areas("the Alps"))
        model.assert_called_once()


class ParsePlaces(unittest.TestCase):
    def test_valid_answer_with_text_around_it(self):
        text = 'Sure: {"places": [{"countries": ["FR"], "box": null}]} done'
        self.assertEqual(places.parse_places(text), [{"countries": ["FR"], "box": None}])

    def test_not_json_raises(self):
        with self.assertRaises(ValueError):
            places.parse_places("I do not know")

    def test_bad_entries_are_dropped(self):
        bad = [{"countries": ["France"], "box": None},                       # not a two-letter code
               {"countries": ["fr"], "box": None},                           # lowercase
               {"countries": [], "box": None},
               {"countries": ["FR"], "box": [10, 0, 5, 1]},                  # west > east
               {"countries": ["FR"], "box": [-180, -80, 180, 80]},           # larger than a continent
               {"countries": ["FR"], "box": [0, 0, 1]},                      # three numbers
               {"countries": ["FR"], "box": ["a", "b", "c", "d"]},
               {"countries": "FR", "box": None}]
        self.assertEqual(places.parse_places(json.dumps({"places": bad})), [])

    def test_at_most_six_places(self):
        many = {"places": [{"countries": ["FR"], "box": None}] * 9}
        self.assertEqual(len(places.parse_places(json.dumps(many))), 6)


class Locate(Base):
    def test_long_query_without_a_place_phrase_is_not_a_place(self):
        self.assertIsNone(places.locate("a photo of an old castle"))

    def test_bare_name_is_looked_up_without_the_model(self):
        with with_geocoder(item("Country", "Vietnam", "VN")), with_model("{}") as model:
            what, areas, bare = places.locate("Vietnam")
            self.assertEqual((what, bare, next(areas)["filter"]), ("Vietnam", True, {"country": {"$in": ["VN"]}}))
            self.assertEqual(list(areas), [])
        model.assert_not_called()

    def test_bare_capitalized_word_is_not_sent_to_the_model(self):
        with with_geocoder(item("District", "Sunset", "US")), with_model("{}") as model:
            self.assertEqual(list(places.locate("Sunset")[1]), [])
        model.assert_not_called()

    def test_what_and_lazy_areas(self):
        with mock.patch.object(places._client, "geocode", side_effect=AssertionError("must wait for the first use")):
            what, areas, bare = places.locate("a castle in Japan")
        self.assertEqual((what, bare), ("a castle", False))
        with with_geocoder(item("Country", "Japan", "JP")):
            self.assertEqual(next(areas)["title"], "Japan")


if __name__ == "__main__":
    unittest.main()
