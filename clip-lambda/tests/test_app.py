"""The HTTP side of the search (app.lambda_handler): what leaves the service. No AWS calls."""

import json
import unittest
from unittest import mock

import support

app = support.import_app()


class Handler(unittest.TestCase):
    def test_coordinates_in_the_public_answer_are_rounded_to_three_decimals(self):
        found = app.service.SearchResult([{"image": "a.jpg", "similarity": 0.5, "place": "Paris", "lat": 48.858222, "lon": 2.2945}],
                                         "index", True, "", False)
        with mock.patch.object(app.service, "search", return_value=found), mock.patch.object(app, "presign", return_value="u"):
            reply = app.lambda_handler({"body": json.dumps({"query": "paris"})}, None)
        [result] = json.loads(reply["body"])["results"]
        self.assertEqual((result["lat"], result["lon"]), (48.858, 2.295))


if __name__ == "__main__":
    unittest.main()
