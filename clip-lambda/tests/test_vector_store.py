"""Search results built from the index (vector_store.query). No AWS calls."""

import unittest
from unittest import mock

import support  # noqa: F401
from botocore.exceptions import ClientError

from common import aws, image_store, vector_store


def query(vectors):
    with mock.patch.object(vector_store._client, "query_vectors", return_value={"vectors": vectors}):
        return vector_store.query([0.0] * 512)


class Query(unittest.TestCase):
    def test_place_and_rounded_coordinates(self):
        [result] = query([{"key": "a.jpg", "distance": 0.25,
                           "metadata": {"place": "Paris, France", "lat": 48.858222, "lon": 2.2945}}])
        self.assertEqual(result, {"image": "a.jpg", "similarity": 0.75, "place": "Paris, France",
                                  "lat": 48.858, "lon": 2.295})

    def test_country_is_returned_and_filter_is_passed_on(self):
        flt = {"country": {"$in": ["KH"]}}
        with mock.patch.object(vector_store._client, "query_vectors", return_value={"vectors": [
                {"key": "a.jpg", "distance": 0.1, "metadata": {"country": "KH"}}]}) as call:
            [result] = vector_store.query([0.0] * 512, 5, flt)
        self.assertEqual(call.call_args.kwargs["filter"], flt)
        self.assertEqual(result["country"], "KH")

    def test_no_filter_when_none_given(self):
        with mock.patch.object(vector_store._client, "query_vectors", return_value={"vectors": []}) as call:
            vector_store.query([0.0] * 512)
        self.assertNotIn("filter", call.call_args.kwargs)

    def test_photo_without_place_has_no_coordinates(self):
        [result] = query([{"key": "a.jpg", "distance": 0.5, "metadata": {"folder": "1"}}])
        self.assertEqual(result, {"image": "a.jpg", "similarity": 0.5, "place": ""})


class Listing(unittest.TestCase):
    """Listings go page by page through the client, so a credentials retry also covers the next pages."""

    def expired_on_second_page(self, client, first_page, second_page):
        old, new = mock.Mock(), mock.Mock()
        error = ClientError({"Error": {"Code": "ExpiredTokenException", "Message": "x"}}, "Op")
        method = "list_vectors" if client is vector_store._client else "list_objects_v2"
        getattr(old, method).side_effect = [first_page, error]
        getattr(new, method).return_value = second_page
        for patcher in (mock.patch.object(client, "_current", side_effect=[old, old, new]),
                        mock.patch.object(aws, "load_dotenv")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(aws.Aws().initialize)   # the retry bumped the generation of the shared object

    def test_existing_keys_follow_the_pages_and_survive_expired_credentials(self):
        self.expired_on_second_page(vector_store._client, {"vectors": [{"key": "a.jpg"}], "nextToken": "t"},
                                    {"vectors": [{"key": "b.jpg"}]})
        self.assertEqual(vector_store.existing_keys(), {"a.jpg", "b.jpg"})

    def test_image_keys_follow_the_pages_and_survive_expired_credentials(self):
        self.expired_on_second_page(
            image_store._s3, {"Contents": [{"Key": "a.jpg"}, {"Key": "notes.txt"}], "IsTruncated": True, "NextContinuationToken": "t"},
            {"Contents": [{"Key": "b.PNG"}], "IsTruncated": False})
        self.assertEqual(list(image_store.list_image_keys("bucket")), ["a.jpg", "b.PNG"])


if __name__ == "__main__":
    unittest.main()
