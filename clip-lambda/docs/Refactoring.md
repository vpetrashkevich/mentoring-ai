# Refactoring list

Open items only. Finished work (query split into what/where, the search service, SOLID) is in the git history: commits `refactor stage 1-3`, `solid A` to `solid F`.

| # | Where | What and why | Status |
|---|---|---|---|
| 3 | Geocoding in [indexing/geotag.py](../indexing/geotag.py) and [search/places.py](../search/places.py) | Cut the cost of geocoding and find a way to reuse the data already obtained. Now every new photo with GPS or a landmark name costs one Location Service call with `IntendedUse=Storage` (0.004 USD), and a search for a place calls the geocoder with `SingleUse`; the only caches are `lru_cache` inside one Lambda instance and the static table `geo/dataset_places.json`. Ideas to check: a persistent cache of place name to area and of rounded coordinates to place (S3 or DynamoDB, so all instances share it), reuse of the stored place fields of already indexed photos, deduplication of equal landmark names before the call. Check first what the `SingleUse` licence allows to store | Open |
