"""Listing the index and the image bucket: page by page, with a retry on expired credentials. No AWS calls."""

import unittest
from unittest import mock

import support  # noqa: F401
from botocore.exceptions import ClientError

from common import aws, credentials, image_store, vector_store


class Listing(unittest.TestCase):
    """Listings go page by page through the client, so a credentials retry also covers the next pages."""

    def expired_on_second_page(self, client, first_page, second_page):
        old, new = mock.Mock(), mock.Mock()
        error = ClientError({"Error": {"Code": "ExpiredTokenException", "Message": "x"}}, "Op")
        method = "list_vectors" if client is vector_store._client else "list_objects_v2"
        getattr(old, method).side_effect = [first_page, error]
        getattr(new, method).return_value = second_page
        for patcher in (mock.patch.object(client, "_current", side_effect=[old, old, new]),
                        mock.patch.object(credentials, "load_dotenv")):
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
