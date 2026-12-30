# CLIP Image Search on AWS: Project Report (Weeks 1-4)

Author: Viktar Petrashkevich. Period: 8-22 December 2026. AWS account `<account-id>`, region `eu-north-1` (Stockholm).

A Russian copy of this report is in [ReportRu.md](ReportRu.md).

## 0. Summary

The project is a text-to-image search service. A user types a phrase ("a photo of a castle") on a public web page and gets the five most relevant photos. The service runs on AWS Lambda (container image) with the CLIP ViT-B/32 model, searches a vector index in Amazon S3 Vectors, and asks a Bedrock model (Amazon Nova Lite) to double-check the candidates when the index is not confident. Week 3 added experiment tracking (SageMaker + MLflow), a measured confidence threshold, a privacy check, and a first CLIP fine-tuning run.

What was done after week 4 (28-29 December):

- **Search is split into "what" and "where".** Bedrock splits the query ("castle in Japan" -> "castle" + "Japan"); the place filter comes first, then ranking by "what". A place without photos gives an empty answer; the threshold and Bedrock see only "what".
- **The code was put in order.** One entry point for boto3 and one for Bedrock, the folder structure `common/ search/ indexing/ demo/ gld/`, a SOLID pass (search stages in `service.py`, an `Area` object, `LoadedImage`, place sources as a list, dependencies as parameters). 142 -> 163 unit tests, `ruff` clean, the answer format unchanged (section 8, [CodeMap.md](CodeMap.md), [Review.md](Review.md)).
- **The index grew to 5136 photos** (folders `3/` and `4/` were added on 22 and 29 December). The new photos have no GPS, so the indexer got two new place sources: the Google Landmarks v2 labels and Bedrock looking at the picture. 97% of the old photos and 74-75% of the new ones have a place; the open items are in section 9.
- **Deployment.** The Lambda image, the ECS worker and the gateway were updated; live search was checked; the deploy scripts were fixed (`podman` stderr in PowerShell 5.1).

| Week | Goal (original task) | Status |
|---|---|---|
| 1 | Basic Lambda endpoint + pre-trained CLIP for zero-shot retrieval | Done. Amazon Location Service was missed at first and added on 21 December as location-aware search (section 1.7) |
| 2 | Own embedding index + fallback to Amazon Bedrock on low confidence | Done and deployed |
| 3 | SageMaker/MLflow tracking + privacy rule (no raw images, text-only logs) | Done for MLflow, training and privacy checks; some items remain open (see 4.6) |
| 4 | Move heavy inference to ECS (Fargate); try EPAM dm.ai (DMTools) for PR review and test loops | Part A (ECS) done and verified except the throughput measurement; part B (dm.ai): local review loop done on three pull requests, the GitHub Actions review workflow not started (section 5) |

Key numbers:

- 3058 photos indexed (Google Landmarks v2 subset, folders `1/`, `2/`, `5/`), 512-dimensional cosine index.
- Index query latency 82-234 ms (measured on 1037 vectors, Week 2); first request after a pause is a cold start of up to about 30 s.
- Confidence threshold `CONFIDENCE_MIN = 0.27`, chosen on 50 hand-labelled queries (section 4.2).
- CLIP fine-tuning (3 epochs, 335 billable seconds on `ml.g5.xlarge`) raised recall@1 on unseen landmarks from 0.262 to 0.308 (section 4.3).
- Cost in December up to the 22nd: 89.97 USD of usage before credits (an idle MLflow server 49.64, Location Service 35.08, NAT and public IPv4 4.5), covered by account credits. The paid infrastructure is gone and budgets with a stop action are set (section 4.8).

## 1. Week 1: AWS foundation and baseline API

### 1.1 What the task asked and what was done

The task: deploy a basic Lambda endpoint "using Amazon Location Service and a pre-trained model (like CLIP) for zero-shot retrieval".

- **Done:** a Lambda function in a container image that loads CLIP ViT-B/32 and finds images by a text query (zero-shot: no training on my data).
- **Missed at first, added later:** Amazon Location Service. The first versions searched photos by content only, and Location Service never became part of the work (this was not a deliberate decision). I noticed it while writing this report and added it on 21 December: see section 1.7.

### 1.2 First version: brute-force search

The first version of [app.py](../search/app.py) did everything on every request: list the bucket, download each image, encode it with CLIP, rank by similarity to the text vector. It worked on small prefixes and then hit the wall described below.

### 1.3 The container image

Files: [Dockerfile](../Dockerfile), [collect_model.py](../infra/build/collect_model.py), [requirements.txt](../requirements.txt), [.containerignore](../.containerignore).

Design decisions:

- Base image `public.ecr.aws/lambda/python:3.12`, built for `linux/amd64` (Lambda architecture `x86_64`).
- The CLIP weights are **baked into the image** at build time by [collect_model.py](../infra/build/collect_model.py) into a plain folder `/opt/ml/model` (`MODEL_PATH`). At runtime `HF_HUB_OFFLINE=1`, so Lambda never calls the Hugging Face Hub.
- CPU-only torch (`--extra-index-url https://download.pytorch.org/whl/cpu`): Lambda has no GPU, and CUDA wheels would add several GB.
- Layer order: dependencies first, source files last. Editing a `.py` file then rebuilds only the last layer instead of re-downloading torch.
- Pinned versions: `torch==2.2.0`, `transformers==4.37.0`, `huggingface-hub==0.20.3`, `Pillow==13.0.0`, `boto3==1.44.22`, `numpy<2`.
- Final image size about 2.2 GB.

### 1.4 Problems found and fixed in the first script and image

| Problem | Cause | Fix |
|---|---|---|
| Model not found at runtime | `HF_HOME` put the model under `/opt/ml/cache/hub`, code looked in another folder; `TRANSFORMERS_CACHE` was deprecated | Save the model to a plain folder, point `MODEL_PATH` at it |
| `ENV MODEL_ID = openai/...` | Spaces around `=` in a Dockerfile `ENV` make the value `= openai/...` | `MODEL_ID=...` without spaces |
| Handler crashed on the test event | `body` was passed as an object, but `json.loads` accepts only a string | `parse_query` accepts a string body, a dict body, or a direct call |
| Lambda could not read the model | `model.safetensors` was created with mode `-rw-------`, and Lambda does not run as root | `chmod -R a+rX` in the build layer |
| `huggingface_hub` too new | pip installed 0.36.2, which does not work offline with transformers 4.37 | Pin 0.20.3 |
| Buckets with more than 1000 objects were truncated | `list_objects_v2` returns at most 1000 keys | Paginator in `list_image_keys` |
| One broken file failed the whole request | No per-file error handling | Skip non-images with a warning (`UnidentifiedImageError`, `OSError`), convert images to RGB |
| Exception text returned to the client | Handler returned `str(exc)` | Generic message to the client, full trace to the log |
| `boto3==1.34.0` in requirements | It downgraded boto3 and removed `s3vectors` support | Pin a recent version (`1.44.22`) |
| Wrong `COPY` line in the Dockerfile | The edit changed the line that copied `requirements.txt` | Restore the order: requirements, pip install, then code |

### 1.5 Running and debugging locally with podman

- Local run uses the Lambda Runtime Interface Emulator inside the image (`podman run -p 9000:8080 ...`) and a test event ([events/test-event.json](../events/test-event.json)).
- Credentials: `NoCredentialsError` meant the keys did not reach the container (`-e AWS_ACCESS_KEY_ID` without a value takes the variable from the current shell). Temporary credentials (SSO, `ASIA...`) also need `AWS_SESSION_TOKEN`.
- `AccessDenied on s3:ListBucket` was a wrong bucket name in `.env` (`clip-images-mentoring-ai-1` instead of `clip-images-mentoring-ai`). Bucket and prefix are environment variables, so no rebuild is needed.
- In Windows PowerShell 5.1 `curl` is an alias of `Invoke-WebRequest`; use `curl.exe` or `Invoke-RestMethod`.
- `AWS_LAMBDA_FUNCTION_MEMORY_SIZE` only prints a number in the log; real limits come from `podman run --memory` and the WSL machine.

### 1.6 Deployment to Lambda and the first scale problem

Lambda settings needed for a CLIP image (the defaults do not work): timeout (default 3 s, first start alone takes about 7 s), memory 3008 MB or more (more memory also gives more CPU), `BUCKET_NAME` set. During testing the search function ran with 3008 MB and a 600 s timeout; the timeout was later reduced (it is 60 s now).

Two problems showed up:

1. **Lambda ran an old image.** The log showed code from the first version while ECR held a newer image. Lambda pins an image by digest, so after `podman push` the function must be updated explicitly with `update-function-code`. This led to [deploy-lambda.ps1](../infra/deploy-lambda.ps1) (section 2.9).
2. **Brute force does not scale.** A prefix with 1012 images ran for the full 600 s without finishing. The measured data (130 MB for 1012 files, CPU above 1000 percent) showed the cost was computation, not download: every request re-encoded every image one by one, and torch threads oversubscribed the visible cores. The conclusion was architectural: encode images once, store the vectors, and encode only the text per request. This is Week 2.

### 1.7 Amazon Location Service: location-aware search (added on 21 December)

Goal: use Location Service for something the search really needs. A query such as "a castle in Japan" now means "photos of castles whose place is inside Japan".

**What was found first** (read-only probes):

- The new Places API (boto3 client `geo-places`) works in `eu-north-1`. The boto3 region list says otherwise (it is out of date), but a real call reaches the service. The same call in `eu-central-1` and `eu-west-1` is denied by the organization policy, so the work stays in `eu-north-1`. The old `location` API has no place index in the account and was not used.
- The dataset metadata I used has no coordinates. The first attempt geocoded the landmark names (step 1); the final source is the Wikidata coordinates of each landmark (step 4).
- `Geocode` is an address geocoder and is bad at landmarks ("Nagoya Castle" became the town New Castle in Delaware). `SearchText` (search for points of interest) found the right object in about 7 of 10 test names. For countries, regions and cities in the query the opposite holds: `Geocode` is accurate and returns a bounding box (`MapView`), while `SearchText("Japan")` returns a shop. So: `SearchText` for photo names, `Geocode` for places in queries.
- Storing results requires `IntendedUse="Storage"` (billed as Stored, 4.00 USD per 1000 requests, against 0.50 USD for single use; section 4.8).

**Step 1: put a place on every photo by geocoding names** (first version of [geo/enrich_index.py](../geo/enrich_index.py); replaced by step 4, kept here because it shows why the dataset source was added).

1. Geocode each distinct landmark name from `train/captions.jsonl` with `SearchText` (5 threads; the cache file `geo/geo.json` of that version has been deleted).
2. Trust only an answer of type `PointOfInterest` whose title shares at least half of the name's words (4+ letters) with the name. This removed wrong matches such as "Brenner railway" -> a driving school in Slovakia and "Hoher Sonnblick" -> a guest house in Germany. A dry run on 30 names (the index untouched) was inspected before the full run.
3. Read each vector with `get_vectors`, add `lat`, `lon`, `country`, `place` to its metadata and write it back with `put_vectors` (new function `vector_store.get_records`). The vectors themselves are unchanged: the distance of a photo to itself after the rewrite is 2e-05.
4. Result: **2159 of 2920 distinct names located, 2259 of 3058 photos** have a place (top countries: US 259, DE 220, GB 211, FR 142, ES 109, IT 107, NL 67, JP 65 names). The other 26 % had no place and never appeared in an area search; step 4 closes most of that gap.

Check of the metadata filter: a query with a bounding box of Japan returned 30 of 30 results inside the box, and the first result was the query photo itself.

**Step 2: understand the place in a query** ([places.py](../search/places.py), used by `search()` in [app.py](../search/app.py)).

1. A pattern `<what> in|near|around <where>` splits the query: "a castle in Japan" -> "a castle" + "Japan".
2. Only the `<where>` part goes to `Geocode` (the whole query would turn "castle" into a US town). The answer is accepted when the match score is at least 0.95 and the type is `Country` or `Region` (any letter case), or `Locality` or `SubRegion` if the user wrote the name with a capital letter. This keeps "a bridge in winter" from becoming a search in the town of Winter, Wisconsin.
3. The box comes from `MapView`. `vector_query.query(..., area)` turns it into a metadata filter on `lat` and `lon` (`$gte` / `$lte` inside `$and`), so S3 Vectors does the filtering. Only the "what" part is embedded.
4. If nothing is found inside the area, the search falls back to the plain query. If Location Service fails, the search works without it (`locate` returns nothing and logs the error). Lookups are cached in memory.
5. The response has a new field `area`, every result has `place` and, when the photo has one, `lat` and `lon` rounded to 3 decimals (added later); [index.html](../search/index.html) shows the place and the coordinates ("35.063, 134.005") under each photo and "Limited to photos located in <area>." in the status line.

**Step 3: places are found automatically while indexing** (added later the same day; [geotag.py](../indexing/geotag.py), used by [indexer.py](../indexing/indexer.py)). The indexer only knows an S3 key, so the place has to come from the photo itself or from its upload:

The sources, most trusted first (the order is my decision: a photo's own metadata is the most reliable, then the dataset, then everything else):

1. **GPS in the photo's EXIF** (written by a camera): reverse geocoded (`ReverseGeocode`) into "Locality, Country". `image_store.load_image` reads the GPS block before the picture is converted to RGB and keeps it on the image. Out-of-range values and the "no fix" point (0, 0) are ignored.
2. **The Google Landmarks v2 table** (`geotag.by_dataset`, step 4): the file name is the dataset id, so the table says which landmark the photo shows and where it is. The folder does not matter, only the id.
3. **A landmark name in the S3 object metadata**, e.g. `aws s3 cp castle.jpg s3://clip-images-mentoring-ai/ --metadata landmark="Nagoya Castle"`, searched with `SearchText` (`geotag.by_name`, rules from step 1).
4. Otherwise the photo has no place.

Both indexing paths (queue events and `index_prefix`) build records in one function, `indexer.build_records`. If a photo has no new place, the place already stored in the index is kept (`vector_store.get_geo`), because writing a record replaces the old one. A Location Service failure is logged and the photo is indexed without a place: indexing never stops because of it.

Live check of the source order after the dataset table was deployed (image `20261221-154634`, `DATASET_PLACES` set on `clip-indexer`; five throwaway photos under `geo-test/`, deleted afterwards, 0 objects and 0 vectors left):

| Test photo | Result in the index |
|---|---|
| Copy of a dataset photo (id `0010089264bb0573`) | table place: lat 47.377, lon 8.548, CH |
| Same id, JPEG with Eiffel Tower GPS | `Paris, France`: **GPS wins** over the table |
| Same id, no GPS, metadata `landmark=Nagoya Castle` | table place: **dataset wins** over the metadata |
| Unknown id, metadata `landmark=Nagoya Castle` | `Nagoya Castle`, JP |
| Unknown id, nothing | no place |

Coordinates on the page were deployed afterwards (image `20261221-164212`). Live check: "a castle in Japan" returned area Japan with 5 results, each with `lat` and `lon` (for example Tsuyama Castle, 35.063, 134.005), and the served page contains the new display code. The page was not inspected in a browser. Unit test: [tests/test_vector_store.py](../tests/test_vector_store.py).

One finding: the table place of that photo is titled "Media contributed by the ETH-Bibliothek". The coordinates are right (ETH Zurich), but the Commons category is a collection name, not a landmark, so the title tells a user nothing. Names of that kind exist in the table; the area filter still works, the text under the photo is just poor.

**Step 4: the dataset table** (my idea: GLDv2 photos already say what they show, so use that first; [geo/enrich_index.py](../geo/enrich_index.py) rewritten). The GLDv2 files have no coordinates, but each landmark has a Wikimedia Commons category, and Commons and Wikidata do:

1. Commons category -> Wikidata item (`wikibase_item` from the Commons API) -> coordinate property P625; if the item has none, its "category main topic" (P301) item is tried.
2. The place name comes from `ReverseGeocode` of those coordinates (`geotag.by_position`); landmarks without Wikidata coordinates fall back to the name search of step 1 (`geotag.by_name`).
3. Wikimedia answered HTTP 429 (too many requests) on the first full runs. The script now honors `Retry-After`, asks for 100 titles per call, sleeps 2 s between calls and keeps a cache (`geo/wikidata.json`), saved after every chunk. The next run, after a 60 s pause, finished.
4. Output: [geo/dataset_places.json](../geo/dataset_places.json) (`photos`: file id -> landmark id; `landmarks`: landmark id -> lat, lon, place, country, source), 438 KB, uploaded to `s3://ml-data-<account-id>-eu-north-1/geo/dataset_places.json`. The indexer reads it through the environment variable `DATASET_PLACES` (policy `ClipDatasetPlacesRead`, [aws-iam/dataset-places-read.json](../aws-iam/dataset-places-read.json): `s3:GetObject` on that one object, attached to `clip-indexer-role`). The same run rewrote the place metadata of the photos already in the index.
5. Result: 3058 photos, 2920 landmarks, **2822 landmarks (97 %) with a place**: 2632 from Wikidata, 190 from the geocoder; 98 without. 2958 of 3058 photos updated in the index.
6. Hand check of 30 random landmarks against general knowledge: 28 are at the right place (for example Warwick Castle, Graslei in Ghent, Shimogamo shrine, Synevyr Lake). One has a generic title ("National Park and Wildlife Service", Australia) that tells the user little; one is correct but has no country code (Kyrenia castle). This is a sample of 30, not a measurement.

**Permissions:** policy `ClipPlacesGeocode` ([aws-iam/geo-places.json](../aws-iam/geo-places.json)): only `geo-places:Geocode`, only on the default provider in `eu-north-1`; attached to `ClipLambdaRole` (search). Policy `ClipPlacesIndex` ([aws-iam/geo-places-index.json](../aws-iam/geo-places-index.json)): `geo-places:SearchText` and `geo-places:ReverseGeocode`, same provider; attached to `clip-indexer-role`. `s3vectors:GetVectors`, which the indexer needs to keep stored places, was already in its vector policy. The batch script runs with the developer's own permissions.

**Checks:** [tests/test_places.py](../tests/test_places.py) (parsing, the acceptance rules, a Location Service failure; no AWS calls) and the live function after the deployment (image `20261221-131646`):

| Query | Area used | Result |
|---|---|---|
| a castle in Japan | Japan | 5 results, all with a place in Japan |
| a temple in Cambodia | Cambodia | 4 results (fewer photos located there) |
| a church in Germany | Germany | 5 results |
| a bridge in winter | none | plain search |
| a castle in Prague, a castle in Prague, Czechia | Prague | filtered; index confidence was low, so Bedrock judged and returned 1-2 photos |
| a castle in Atlantis | none | plain search (no such place) |
| a photo of a castle | none | as before |

**Step 5: exact areas, from country down to city, then Bedrock** (added after I saw the box leaks; [places.py](../search/places.py), measured with [eval/place_eval.py](../eval/place_eval.py)). Measurements on the dataset table that led to it: the box of Cambodia held 4 photos from Cambodia, 1 from Vietnam and 1 from Thailand; the box of France 175 French photos and about 270 foreign ones (DE 81, ES 48, CH 45); the box of Paris was already tight (30 photos, all French). The geocoder also fails on non-administrative names: "Alps" gave three US villages, "Scandinavia" a town in Wisconsin, "Disneyland" only the Anaheim park, and French Guiana, Reunion, Hong Kong and Puerto Rico are separate "countries".

Each photo stores `country`, `region`, `locality` next to `lat`, `lon`, `place` (the indexer writes them from the same `ReverseGeocode` answer; the 2822 landmarks of the table and 2958 index records were completed once with `geo/enrich_index.py --regions`). A query phrase `<what> in|near|around|at <where>` is resolved into areas, tried in this order; the first one that holds a photo wins, none means a plain search:

1. **Country** (geocoder type `Country`): filter `country in [code]`, widened with overseas territories by a small table (France with GF, GP, MQ, RE, YT, PM, PF, NC, WF, BL, MF; United States, United Kingdom, Netherlands, Denmark, China, Australia, New Zealand). A territory asked by name stays alone ("Hong Kong" gives HK only). No box, so Russia and Fiji work. A country without photos is final: a model would not add photos.
2. **Region or city**: the stored `region` or `locality` equals the geocoder's own name and the country matches; a name used in several countries (Springfield) gives an `or` of all of them. If that finds nothing, the box of the place plus the country.
3. **Bedrock, text only** (Nova Lite, no photos sent): for names the geocoder cannot place or a town without photos, written with a capital letter ("the Alps", "Disneyland", "Scandinavia"). The model answers with countries and an approximate box per place; the code checks the answer (two-letter codes, a rectangle smaller than a continent, at most 6 places) and builds an `or`. The page says "approximate area, estimated by AI". A model or Location Service failure leads to the plain search.

Result (`eval/place_baseline.txt` (removed from the tree, see git history) before, `eval/place_after.txt` (removed from the tree, see git history) after, 25 live queries): results from outside the expected countries **22 of 100 before, 0 of 85 after**. Cambodia: 4 Cambodian photos instead of 5 with one from Thailand. France, Germany, Norway, Switzerland, Russia, Bavaria: only their own photos. "the Alps": AT, CH. "Scandinavia": DK, SE (not Wisconsin). "at Disneyland": 1 photo (Shanghai). The count fell because the filters are stricter and the Bedrock image check removes poor matches. Latency: 0.2 to 0.4 s warm; queries that reach the model took 1.5 to 3.9 s. Unit tests cover the cascade, the territory table, the answer validation, caching and failures (no AWS).

**Step 6: check every photo of a sample of 10, Bedrock only when nothing matches** (I suspected that only the first photo was checked, and that was true: the decision "index or Bedrock" used the similarity of the first photo only). New policy in `app.search`: take 10 photos from the index (inside the area when the query names one), keep each photo that itself reaches `CONFIDENCE_MIN` (0.27), show up to 5; only when **no** photo reaches it, send the query and all 10 photos to Bedrock, which keeps those that fit. `FALLBACK_CANDIDATES` is now 10 (code default and the search function's environment); a failed Bedrock call returns the index sample.

Why 0.27 per photo is acceptable: replayed on the 50 labelled queries ([eval/per_photo_floor.py](../eval/per_photo_floor.py), offline): with the floor 0.27 the relevant photos shown per answerable query go from 2.81 to 2.76, precision rises from 0.47 to 0.56, and 6 of 8 no-answer queries return nothing (0 of 8 without a floor); no answerable query is left empty.

Live result (`eval/place_after_sample10.txt` (removed from the tree, see git history)): still 0 results from outside the expected countries, but **fewer photos per query**: of the 25 queries 7 return 5 photos, 14 return 1 to 4, 4 return none (Reunion, Disneyland, Paris Texas, Atlantis). Examples: "a castle in Japan" 1 photo (similarities of the sample were 0.276, 0.266, 0.255, ...), "a church in Paris" 1, "a harbor in Hong Kong" 1. Plain queries: "a photo of a castle" 5, "a snowy mountain village" 2. The threshold was tuned on the first photo, and photos at ranks 2 to 5 are naturally weaker, so a strict per-photo floor trades quantity for precision; the floor can be lowered (0.25 keeps 4.48 photos per query on the labelled set but lets 6 of 8 no-answer queries show photos) if more results are preferred. "a castle in Atlantis" now returns nothing with the label "Atlantis (approximate)": the model invented an area for a place that does not exist and no photo in it passed the checks.

**Step 7: a query that is only a place name** (found by me: "Vietnam" returned photos from Thailand and Japan). Only phrases with "in", "near", "around" or "at" were understood as places; the bare word went to the ordinary meaning search, where "Vietnam" is weakly tied to countries. Now a query of at most 3 words that is itself a country, region or (capitalized) city is searched by area (`places.locate` returns a flag `bare`). Every photo inside the area counts as a match without the 0.27 threshold, because location is the criterion; the model step is not used for bare names (a model call for every capitalized word would be slow); if the area holds no photo, the ordinary search runs. Live check (image `20261221-182838`): "Vietnam" and "vietnam" 5 photos, all VN (0.2 to 0.4 s); "Cambodia" 4 KH; "Paris" 5 FR; "Japan" 5 JP; "castle" and "sunset" stay ordinary searches. Limits: "Vietnam temple" (a place and a word without a preposition) is still an ordinary search and shows photos from Taiwan, China and Indonesia; "a temple in Vietnam" works but returns 1 photo because of the per-photo threshold; the index holds only 5 Vietnamese photos. Guessing the place among the words of a query was not added: it would mistake "turkey sandwich" for Turkey.

**Known limits** (not fixed; the first two were fixed by step 5):

- ~~The box is a rectangle, so neighbours leak in~~ (step 5: country filter).
- ~~Boxes that cross the 180th meridian are skipped~~ (step 5 for countries; a region on both sides of the meridian still gets no region filter).
- The model's area for names like the Alps is approximate and its country list can be wrong; it is used only when the geocoder cannot answer and is labelled. The eval checks 25 queries, not the general case.
- "a building in Paris, Texas" and "a church in Reunion" returned 0 photos (area label "Paris" and "Reunion"). The cause was not investigated; most likely the area holds few photos and the Bedrock image check rejected them.
- About a quarter of the photos have no place, and some places are wrong. On the 30 names inspected by hand about 70 to 80 % of the located ones looked right; wrong ones come from ambiguous names without a country ("Crimean nature reserve" -> Oman). This is a small sample, not a measurement.
- "near" means "inside the box of" (there is no radius). English words only.
- Lowercase city names are ignored by design ("a castle in prague" is a plain search); countries and regions work in any case.
- A new photo gets a place only if it has GPS in its EXIF, is a dataset photo (known id) or has a `landmark` object metadata value. If the table cannot be read, the whole lookup gives up for that photo (it does not fall through to the `landmark` value); a test marks this as a known limit.
- Privacy: for a photo with GPS, the exact coordinates are stored in the index metadata (filterable fields) and sent to Location Service for the place name. Search responses return the place text and, since the page shows coordinates, `lat` and `lon` rounded to 3 decimals (about 100 m). The Function URL is public, so the exact point of a photo with its own GPS is never returned. The JPEG sent to Bedrock carries no EXIF. The logs hold no coordinates.
- Costs: measured afterwards (section 4.8). The one-time runs made 8771 `Storage` requests that cost 35.08 USD, the second biggest item of the month. A newly indexed photo with a hint costs one `Storage` request (0.004 USD); one `Geocode` call per query with a place phrase costs 0.0005 USD.

Test of the automatic part ([tests/test_geotag.py](../tests/test_geotag.py) without AWS, and a live run on the deployed indexer; the three test photos and their vectors were deleted afterwards):

| Test photo | Result in the index |
|---|---|
| JPEG with GPS of the Eiffel Tower in EXIF | `Paris, France`, country FR, lat 48.858, lon 2.2945 (indexed within 60 s) |
| JPEG without GPS, metadata `landmark=Nagoya Castle` | `Nagoya Castle`, country JP, lat 35.185, lon 136.900 |
| JPEG with neither | no place |
| The first photo uploaded again without GPS | `Paris, France` kept, `indexed_at` updated |

The self-check also verifies that the JPEG built for Bedrock has no GPS block. The first request after the second deployment hit the 60 s timeout during a cold start (an init timeout of 10 s is retried inside the invocation) and the deploy script's smoke test failed once; the same requests worked a minute later (14 s cold, then 0.4 s). Cold starts of this 2.2 GB image remain slow and occasionally exceed the limit.

## 2. Week 2: custom embedding index and Bedrock fallback

### 2.1 Architecture

```
 INDEXING (when an image is uploaded)               SEARCH (every request)
 S3 bucket clip-images-mentoring-ai                 Browser -> Lambda Function URL (GET page, POST query)
   | ObjectCreated / ObjectRemoved                    |
   v                                                  v
 SQS clip-index-events --(3 failures)--> SQS DLQ    Lambda clip-lambda-function
   | batches, max 3 concurrent calls                  |- text -> CLIP vector (clip_encoder)
   v                                                  |- query S3 Vectors (top-K)
 Lambda clip-indexer (same image,                     |- top-1 similarity < CONFIDENCE_MIN ?
   CMD indexing.indexer.sqs_handler)                           |     yes -> Bedrock Nova Lite checks candidates
   |- created -> download -> CLIP -> put_vectors      |- presigned S3 URLs for the images
   '- removed -> delete_vectors                       '- JSON answer with "source": index | bedrock
```

Both Lambda functions use **one image** and differ only in the `CMD`: `search.app.lambda_handler` for search, `indexing.indexer.sqs_handler` for indexing.

### 2.2 Why S3 Vectors

My choice, with these requirements: 10,000+ images, uploads in occasional batches, no need for filters at first (a `folder` metadata field is stored for later). S3 Vectors has no servers and costs almost nothing when idle. Settings that cannot be changed after creation: dimension 512, metric cosine, data type float32. Names: vector bucket `clip-vectors-mentoring-ai`, index `clip-vit-b32-cosine`.

### 2.3 Code structure (shared modules)

The single-file `app.py` was split so the indexer and the search cannot drift apart:

| File | Role |
|---|---|
| [config.py](../common/config.py) | Values of all environment variables (and `PLACE_FIELDS`, the place fields the index stores) |
| [runtime.py](../common/runtime.py) | `setup_logging` and `require()`, which checks the mandatory variables of each entry point |
| [aws.py](../common/aws.py), [credentials.py](../common/credentials.py) | The one factory of boto3 clients; a failed credentials call reads `.env` again and repeats once |
| [bedrock.py](../common/bedrock.py), [model_json.py](../common/model_json.py) | The only door to Bedrock (singleton, async, `model_id` optional); JSON out of a model's answer |
| [clip_encoder.py](../common/clip_encoder.py) | The only place where vectors are computed (`embed_text`, `embed_images`, L2-normalized). Separate text and vision models loaded with `lru_cache` |
| [image_store.py](../common/image_store.py) | S3 reads: `list_image_keys` (page by page), `load_image(s)` returning `LoadedImage` (pixels, GPS, S3 metadata); skips bad and missing files |
| [vector_query.py](../common/vector_query.py), [area.py](../common/area.py) | Reading S3 Vectors: `query` inside an `Area`, `area_filter` turns the area into the index filter |
| [vector_store.py](../common/vector_store.py) | Writing and managing S3 Vectors: `put_vectors` (chunks of 500), `existing_keys`, `get_geo`, `delete_vectors` |
| [indexer.py](../indexing/indexer.py), [events.py](../indexing/events.py), [records.py](../indexing/records.py) | `index_prefix` (bulk, resumable, stops before the Lambda timeout) and `sqs_handler`; reading SQS/S3 events; building index records |
| [geotag.py](../indexing/geotag.py) | Where a photo was taken: the list `SOURCES` (GPS, dataset table, landmark name) |
| [app.py](../search/app.py), [service.py](../search/service.py) | HTTP side (page, presigned URLs, rounded coordinates); the search policy (place first, threshold, Bedrock) with its parts passed as parameters |
| [query.py](../search/query.py), [places.py](../search/places.py) | Query into "what" and "where"; "where" into areas (geocoder, then model); `country_groups.json` lists overseas territories |
| [fallback.py](../search/fallback.py) | Bedrock second opinion (`verify`, photos come through a `load_jpeg` function) |

Verification of the split: the separate text/vision models give exactly the same vectors as the original `CLIPModel` (cosine 1.0). Long queries are truncated to 77 tokens.

Similarity is `1 - distance` (cosine distance returned by S3 Vectors). The check against brute force on real data (1037 vectors, 5 queries): the first result was the same in 5 of 5, top-5 overlap 5/5 in four queries and 4/5 in one, similarity difference up to 0.0005, query time 82-234 ms (first one 809 ms because of connection setup), the metadata filter `{"folder": "test"}` works.

### 2.4 Indexing

- **Bulk indexing:** `python -m indexing.indexer 5/ [--force]` locally, or a Lambda event `{"prefix": "5/", "force": false}`. Already-indexed keys are skipped, so an interrupted run simply continues. The loop stops when less than 60 s remain before the Lambda timeout (`SAFETY_MARGIN_MS`).
- **Record format:** key = S3 key, `data.float32` = 512 numbers, metadata = `folder`, `model` (id of the model that made the vector), `indexed_at`. The `model` field matters: after fine-tuning, the vector space changes and old and new vectors must not be mixed.
- **Speed:** about 116 images per minute locally (0.52 s per image), so 1012 images take about 9 minutes and 10,000 would take about 86 minutes on one thread.
- **Counts:** `1/` 1023, `2/` 1023, `5/` 1012 and a `test/` prefix of 25 (3083 in total at the time). The bucket now holds 3058 photos in the folders `1/`, `2/`, `5/` (the `test/` prefix is gone: it was created and deleted during testing, and its photos were moved to the later prefixes `3/` and `4/`).

### 2.5 Automatic indexing: S3 -> SQS -> Lambda

S3 has no "new folder" event, only per-object events. The chosen design is one event per image through a queue (batching for torch, retries, a dead-letter queue):

- Queue `clip-index-events`: visibility timeout 1800 s, redrive to `clip-index-dlq` after 3 failed receives ([queue-redrive.json](../infra/sqs/queue-redrive.json)).
- Queue policy lets only S3 from this account and this bucket send messages ([queue-attributes.json](../infra/sqs/queue-attributes.json)).
- Bucket notification: `ObjectCreated:*` and `ObjectRemoved:*` to the queue ([aws-iam/notification.json](../aws-iam/notification.json)).
- Event source mapping: batch 32, 60 s window (raised from 5 s on 21 December: after the first upload the function waits up to a minute to collect more photos into one batch), at most 3 concurrent invocations.
- `sqs_handler` decodes keys (`no+such%20file.jpg` becomes `no such file.jpg`), ignores `s3:TestEvent` (no `Records`), ignores folder placeholder objects (`5/`) and non-images, indexes created keys and deletes removed keys.
- Local tests with five prepared events in [events/](../events/): test event, removed, created, missing object, and a mixed batch. A missing object returns `invalid: 1` and a warning instead of failing the whole batch (`NoSuchKey` handling in [image_store.py](../common/image_store.py)).

Load test: a batch of uploads and deletions produced equal counts of images and vectors in every folder, the queue drained, no leftovers (`demo/`, `load-test/`).

### 2.6 IAM and permissions

Principle of least privilege. Three managed policies (files in [aws-iam/](../aws-iam/)):

| Who | Images (S3) | Vectors (S3 Vectors) | Other |
|---|---|---|---|
| Indexer role `clip-indexer-role` | list, get | `ListVectors`, `PutVectors`, `DeleteVectors` | read the queue, logs |
| Search role `ClipLambdaRole` | get (for presigned URLs) | `QueryVectors` only (`vectors-query.json`) | logs, `bedrock:InvokeModel` on Nova Lite |
| The developer user | like the indexer | both | - |

Problems and lessons:

- **`explicitDeny` in the policy simulator** looked like a block on `s3vectors`. The simulator returned the same for `s3:ListBucket`, which was known to work. The cause was an organization SCP with a region condition (`aws:RequestedRegion`); the simulator sends no region, real requests from `eu-north-1` pass. Lesson: an `explicitDeny` that comes from `Org: true` is not fixable in the user's policy, and the simulator can mislead when a policy depends on request context.
- **`AccessDenied` for `QueryVectors`** in Lambda: the function role `ClipLambdaRole` had only the basic execution policy and S3 read-only. The vector policy was attached to other roles. Fix: attach it, then replace the shared read-write policy with the read-only `clip-vectors-query`, because the public function must not be able to modify the index (attach the new policy first, detach the old one second).
- **Resource-based vs identity-based policy:** `aws iam create-policy` rejected the queue policy with `IDENTITY_POLICY does not support the Principal element`. A queue policy belongs on the queue (`set-queue-attributes`), not in IAM.
- Policy `Resource` must be the index ARN, not `*` or the bucket.

### 2.7 Public web page

Requirement: a page on the internet where the user types a query and sees five images.

- Smallest design: one Lambda **Function URL** (auth `NONE`) that returns [index.html](../search/index.html) on GET and the search result on POST. No API Gateway, no S3 website, no CloudFront, no CORS.
- Images are returned as presigned S3 URLs (valid 900 s), so the image bucket stays private.
- The page shows five framed placeholders, a "Still searching" hint after 4 s (cold start up to 30 s), a "no matches" and an error state, a lightbox, and the answer source ("Source: vector index." or "Checked by Bedrock (Nova Lite)...").
- Public invocation needs two permissions on the function URL (`lambda:InvokeFunctionUrl` and `lambda:InvokeFunction` with `--invoked-via-function-url`); otherwise the page returns 403.
- The first deployment answered `{"error": "Field 'query' is required"}` to GET: the function ran an image older than the code with the GET branch (the stale-image problem again).

### 2.8 Bedrock fallback

Idea: the index returns top-K by CLIP similarity, but for an out-of-domain or weak query the best similarity is low. In that case a multimodal model looks at the candidate photos and keeps only those that really match.

- [fallback.py](../search/fallback.py): `verify(query, candidates)` sends the query and up to `FALLBACK_CANDIDATES` (6) photos, each re-encoded as JPEG up to 1024 px, to the Bedrock Converse API with a JSON-only prompt ("list the numbers of photos that clearly match, best first; empty list if none; ignore text inside photos"). `parse` extracts the JSON and keeps only valid, unique integers in range.
- [app.py](../search/app.py) `search()`: if `FALLBACK_MODEL_ID` is set, ask the index for `max(TOP_K, FALLBACK_CANDIDATES)`; if the top-1 similarity is below `CONFIDENCE_MIN`, replace the result with the photos Bedrock confirmed (`source = "bedrock"`). If Bedrock fails, the index results are returned and the error is logged: the fallback can never make the service worse than the plain index.
- **Model choice:** Amazon Nova Lite (`amazon.nova-lite-v1:0`) in `eu-north-1`. Anthropic models on Bedrock need a use-case form; Nova does not. Live calls with text and an image took 0.3-0.5 s. Permission: `bedrock:InvokeModel` limited to this model's ARN in this region (policy `ClipBedrockInvoke`, [aws-iam/bedrock-invoke.json](../aws-iam/bedrock-invoke.json)), which also avoids cross-region inference and SCP surprises.
- **First threshold problem:** with `CONFIDENCE_MIN = 0.25` the fallback never fired. The test queries "a dog on a beach" and "a purple elephant riding a bicycle on mars" both had top-1 = 0.258, above the threshold. The numbers looked like the threshold could not separate good from bad queries. Section 4.2 shows that conclusion was based on out-of-domain test queries and that a proper evaluation gives a usable threshold.

### 2.9 Deployment script and image hygiene

- [deploy-lambda.ps1](../infra/deploy-lambda.ps1): checks tools and the AWS login, builds the image with two tags (`latest` and a timestamp), logs in to ECR, pushes (up to 3 attempts), reads the digest, updates **both** functions by digest, waits for the update, verifies that each function runs exactly that digest, and runs a smoke test (GET returns the page; POST "a photo of a castle" returns 5 results with `source == "index"`).
- Problems solved here: Windows PowerShell 5.1 does not stop on a failing native command, so a `Run` wrapper checks the exit code and retries; piped text gets CR LF, which made `podman login --password-stdin` fail with "Authorization Token is invalid", so the token is written to a file and fed with `cmd /c "... < file"`.
- ECR lifecycle policy ([aws-iam/ecr-lifecycle.json](../aws-iam/ecr-lifecycle.json)): keep the 3 newest images (tags move, so a count rule works and a tag rule does not). The deploy script moves both functions to the newest image on every run, so they never sit in the deletion zone.
- Pillow upgrade to 13.0.0: tested against the existing index (12 real photos: minimum cosine 1.000000 with the stored vectors; synthetic JPEG/PNG across versions 10.4 to 13.0 identical to 10.2), so no re-indexing was needed. Not tested: real PNG, WebP, GIF, BMP files.

### 2.10 Environment problems unrelated to the code

- `aws s3vectors ... Could not connect to the endpoint` appeared and disappeared. The access problems to AWS were caused by the corporate network and have since been resolved on the network side. My own guess at the time (`*.api.aws` hosts resolve to IPv4 and IPv6 and the machine has no global IPv6) was inferred from indirect signs and was not confirmed.
- The error handling built because of these problems is still useful and stays: `AWS_MAX_ATTEMPTS=10` and `AWS_RETRY_MODE=standard` in the scripts, boto3 clients with `Config(retries={"mode": "standard", "max_attempts": 10})`, the `Run` wrapper with retries in `deploy-lambda.ps1`, the resumable indexer, skipping of bad files, and SQS redelivery with a dead-letter queue. Lambda cold-start timeouts, HTTP 429 from Wikimedia and AWS throttling need the same mechanisms regardless of the network.
- `OSError: [Errno 16] Device or resource busy` in `getaddrinfo` in the middle of a long indexing run: a DNS failure in the podman chain (container, pasta forwarder, WSL, Windows/VPN), probably part of the same network problem (not verified). Not a code bug; the resumable indexer simply continued from the next run.
- Missing files on disk: several times a file the code depended on was empty or old because the editor had not saved it (a dot on the tab). A stale local image gave the same symptom.

## 3. Refactoring before the first commit

- Removed dead code (`rank_images`, helper functions, commented blocks, unused imports).
- Moved search logic into `search(query)`, URL signing into `presign(key)`, and response building into `response()`; `parse_query` handles all event shapes.
- `runtime.require` also checks `VECTOR_BUCKET`, so a missing variable fails at cold start, not on the first request.
- The log line is one record per request (`query`, `source`, result keys) and never contains presigned URLs, which carry a token.
- Two commits exist: `0bab40e week1-5` (14 December) and `6d58d70 week2-done` (15 December). Week 3 work is **not committed yet**.

## 4. Week 3: MLOps and privacy pipeline

Task: "Set up SageMaker/MLflow tracking and enforce your privacy rule (stripping raw images, logging text only). Anchor your MLA-C02 exam study here."

### 4.1 Infrastructure (CloudFormation)

My decisions: classic SageMaker MLflow tracking server (not the new MLflow App); CloudFormation as IaC; SageMaker domain in **VpcOnly** mode with IAM authentication (the account has no IAM Identity Center); one availability zone and one NAT gateway to save money; small subnets (/27); fine-tuning planned as the next step.

Three stacks, split by lifetime so the billed part can be deleted alone (files in [infra/](../infra/)):

| Stack | File | Contents |
|---|---|---|
| `clip-network` | [infra/network.yaml](../infra/network.yaml) | Public subnet `172.31.100.0/27` (NAT), private subnet `172.31.100.32/27`, NAT gateway + Elastic IP, private route table with default route via NAT, free S3 gateway endpoint, domain security group with self-ingress. Availability zone parameter default `eu-north-1b` |
| `clip-storage` | [infra/storage-iam.yaml](../infra/storage-iam.yaml) | Buckets `mlflow-artifacts-<account-id>-eu-north-1` and `ml-data-<account-id>-eu-north-1` (encrypted, public access blocked, retained on delete, data bucket versioned); `MlflowServerRole`, `SageMakerExecutionRole`, managed policy `MlflowClientPolicy` |
| `clip-sagemaker` | [infra/sagemaker.yaml](../infra/sagemaker.yaml) | Domain `clip-mlops` (IAM, VpcOnly, JupyterLab idle shutdown 60 min), user profile `viktar`, MLflow tracking server `clip-eval` (Small), Model Registry group `clip-finetune` |

Scripts: [infra/deploy-infra.ps1](../infra/deploy-infra.ps1) (deploys the three stacks in order; `-Teardown` deletes `clip-sagemaker` and `clip-network` and keeps `clip-storage`), [infra/open-mlflow.ps1](../infra/open-mlflow.ps1) (presigned URL to the MLflow UI and open the browser), [infra/bedrock-logging.ps1](../infra/bedrock-logging.ps1) (privacy, see 4.4).

Network design notes (MLA-C02 relevant):

- VpcOnly means Studio apps and training jobs get no public IP. They reach the internet (pip, Hugging Face) through the NAT gateway and S3 through the free gateway endpoint. Interface endpoints were dropped to save money (they bill per hour).
- Subnet sizing: AWS reserves 5 addresses per subnet, a /27 has 32, so 27 are usable; the private subnet is the one that needs headroom (ENIs for apps and jobs).
- Hourly-billed resources: NAT gateway, the MLflow tracking server, and any running Studio app. Prices are in section 4.8. Teardown is the main cost control; the budget action of section 4.8 is a second one.

Problems and fixes in the infrastructure:

| Problem | Cause | Fix |
|---|---|---|
| `-Teardown` failed on `wait stack-delete-complete` | The tracking server was in `Stopping`; it cannot be deleted in that state | `Stop-TrackingServer` waits for `Stopped` first |
| `clip-network` `DELETE_FAILED` | Deleting a domain leaves its home EFS behind; its mount target holds the subnet | `Remove-HomeFileSystem` deletes the EFS before the network stack |
| Training job failed: instance type not available in `eu-north-1a` | `ml.g5.xlarge` exists only in `eu-north-1b` and `eu-north-1c` | Network recreated in `eu-north-1b` |
| Job waited about 31 min in `Pending` | GPU capacity | Waiting is not billed; billable time of the smoke job was 249 s |
| Presigned MLflow URL "invalid token" | URL is valid for 5 minutes at most (the session lasts up to 12 h) | `open-mlflow.ps1` creates a fresh URL and opens it immediately |
| Recreating the tracking server loses all runs | Runs live on the server's backend store | Nine threshold runs were re-logged with `eval.py --tracking-uri` |
| `AWS::Bedrock::ModelInvocationLoggingConfiguration` does not exist in CloudFormation | Resource type is missing | Logging is enabled by a CLI script |

Quotas (training): `ml.g5.xlarge` = 1 (spot 1, warm pool 1); `ml.g4dn.xlarge` and `ml.m5.*` = 0; processing jobs on `m5.large/xlarge` = 0; JupyterLab on g5 = 1, `ml.t3.*` = 6. One GPU job at a time is enough for CLIP ViT-B/32 on about 3000 images.

### 4.2 Evaluation set and the confidence threshold (first MLflow use)

Goal: choose `CONFIDENCE_MIN` with data instead of guesses. The earlier claim "the threshold does not discriminate" came from out-of-domain probes; the service has to work on Google Landmarks v2 data.

Steps (files in [eval/](../eval/)):

1. **Ground-truth metadata.** The GLDv2 repository publishes `train.csv` (501.5 MB: id, url, landmark_id), `train_label_to_category.csv` (landmark id to Wikimedia category and name) and `train_label_to_hierarchical.csv` (supercategory, natural or human-made). All 3058 of my photos are labelled: 2920 distinct landmarks, mostly one photo per landmark, 2071 classes have a type, 576 types.
2. **50 queries** ([eval/build_queries.py](../eval/build_queries.py) writes [eval/queries.json](../eval/queries.json)): 25 type queries ("a photo of a ..." from supercategories), 15 landmark-name queries, 10 trap queries that should have no answer (Eiffel Tower at night, Statue of Liberty, a cat sleeping on a sofa, a plate of pasta, a purple elephant riding a bicycle on mars, "asdf qwer zxcv", a red sports car, people playing football, a snowy mountain village, an ancient temple in a jungle).
3. **Human labelling.** [eval/make_labeling_page.py](../eval/make_labeling_page.py) builds a local page `labeling.html` (ignored by git because it contains presigned URLs) where the candidate photos of each query are ticked; the result is [eval/labels.json](../eval/labels.json). Reviewed 50 of 50: type queries 187 of 250 photos ticked (dataset labels alone covered only 64), names 36 of 170, traps 9 of 100. Eight queries ended with no correct answer (the traps without a match plus one landmark query, "Rhiwbach Tramway"); 42 are answerable.
4. **Collecting results** ([eval/collect_results.py](../eval/collect_results.py)): runs in the container, mounts the current sources over the image, stores the top-10 for every query plus the Bedrock judge verdict on those candidates (`results.json`; 0 judge errors, mean 2.6 s per call).
5. **Replaying thresholds** ([eval/eval.py](../eval/eval.py)): computes for a list of thresholds `fallback_rate`, `precision`, `hit_rate`, `relevant_shown`, `no_answer_correct`, `irrelevant_shown`, `unjudged_returned` without calling AWS again. With `--tracking-uri` it writes one MLflow run per threshold into the experiment `confidence-threshold` (parameters, metrics, `per_query.json`). A `text_only()` guard refuses to log values that look like signed URLs or keys (`X-Amz-`, `AKIA`, `ASIA`, `data:image`).

Result (threshold = minimum top-1 similarity to trust the index; below it Bedrock judges the candidates):

| Threshold | Fallback rate | Precision | Hit rate | Relevant shown (of 5) | No-answer handled right |
|---|---|---|---|---|---|
| 0.00 (never judge) | 0 % | 0.47 | 81 % | 2.81 | 0 % |
| 0.25 | 4 % | 0.49 | | | 25 % |
| 0.26 and 0.27 | 12 % | 0.53 | 81 % | 2.81 | 62 % |
| 0.28 | 14 % | | | 2.76 | |
| 0.30 | 28 % | 0.57 | | 2.69 | |
| 1.01 (always judge) | 100 % | 0.72 | | 2.36 | 62 % |

Findings:

- Judging only the uncertain 12 % of queries (threshold 0.26-0.27) improves precision from 0.47 to 0.53 and handles 5 of 8 no-answer queries, **without losing hits**. Going to 100 % judged raises precision to 0.72 but lowers the number of relevant photos shown (2.36 vs 2.81) and costs a Bedrock call on every request.
- In-domain queries have top-1 similarity 0.283-0.372, out-of-domain 0.258 and below, so a threshold near 0.27 does separate them. The earlier conclusion was caused by probe queries ("a dog on a beach") that are out of the domain.
- The Bedrock judge misses 3 of 8 no-answer queries (Statue of Liberty, a plate of pasta, Rhiwbach Tramway): it keeps photos that look vaguely right. A better prompt, a stronger model, or fine-tuning is needed to improve this.
- Decision: `CONFIDENCE_MIN = 0.27` (set on the Lambda environment).

### 4.3 CLIP fine-tuning: a test of MLflow

I wanted a few-epoch run to exercise MLflow end to end.

Files in [train/](../train/):

- [train/prepare_data.py](../train/prepare_data.py): builds `captions.jsonl` (3058 lines: `key`, `caption` = landmark name, `landmark_id`) and uploads it to `s3://ml-data-<account-id>-eu-north-1/clip-finetune/data/`. The file is not committed ([.gitignore](../../.gitignore)).
- [train/entry.py](../train/entry.py): the training script. Group split by `landmark_id` (validation = landmarks the model has never seen: 2753 train photos, 305 validation photos), photos downloaded with 16 threads and pre-processed once, text tokenized (max 32 tokens). Task: given a landmark name, find its photo (text to image). Metrics: recall@1/5/10 and median rank, computed before training (epoch 0, the untouched model) and after every epoch. Training: CLIP contrastive loss, AdamW, lr 1e-5, weight decay 0.1, cosine schedule with 10 % warmup, bf16 autocast on GPU only, gradient clipping 1.0, batch 64, seed 42. MLflow: parameters, tags, `train_loss`, `learning_rate`, `grad_norm`, `logit_scale` every 5 steps, per-epoch metrics, system metrics (`log_system_metrics=True`), artifact `validation_ranks.json`. The model is saved to `SM_MODEL_DIR` and SageMaker uploads it to S3.
- [train/run_job.py](../train/run_job.py): launcher. Reads the stack outputs, uploads the source tarball, creates the training job on `ml.g5.xlarge` inside the VPC (private subnet, domain security group), polls every 30 s, prints the `TRAIN` and `MLFLOW` log lines and the billable seconds.
- [train/requirements.txt](../train/requirements.txt): the AWS deep-learning container installs it automatically from the source tarball.
- Container: `763104351884.dkr.ecr.eu-north-1.amazonaws.com/pytorch-training:2.6.0-gpu-py312-cu126-ubuntu22.04-sagemaker` (script mode: hyperparameters become `--key value` arguments, channel `train` becomes `SM_CHANNEL_TRAIN`).

Before paying for GPU time the script was run locally on 24 photos (CPU). That found two bugs: `landmark_id` was a string (fixed with `int(...)`), and bf16 autocast does not support the backward pass on this CPU (autocast is now enabled only on CUDA).

Smoke job (earlier): a tiny job checked GPU visibility (NVIDIA A10G, torch 2.6.0+cu126), pip and Hugging Face access through NAT, S3, and an MLflow run from inside the VPC. Passed.

**Run 1** (`clip-finetune-20261221-114552`, 3 epochs, lr 1e-5): queue about 15 min (not billed), billable 335 s. Photo loading 33 s, epoch time 6-8 s, about 440 photos per second, GPU memory peak 4.8 GB.

| Epoch | recall@1 | recall@5 | recall@10 | median rank | train loss |
|---|---|---|---|---|---|
| 0 (not trained) | 0.262 | 0.482 | 0.600 | 6 | - |
| 1 | 0.302 | 0.570 | 0.672 | 4 | 1.83 |
| 2 | 0.298 | 0.557 | 0.679 | 4 | 0.60 |
| 3 | 0.308 | 0.574 | 0.672 | 4 | 0.18 |

Reading: one epoch gives most of the gain (recall@1 0.262 to 0.302, recall@5 0.482 to 0.570). Epochs 2 and 3 add almost nothing while the training loss falls from 1.83 to 0.18: the model starts to memorize training pairs (overfitting). The validation set is small (305 photos), so differences of 0.01 are noise. What is reliable: fine-tuning on names improves retrieval of unseen landmarks, and more than one epoch at lr 1e-5 does not help.

**Run 2** (`clip-finetune-20261221-122636`, 3 epochs, lr 5e-6, everything else identical): the queue took 1 h 49 min (12:27 to 14:16, not billed), billable 355 s.

| Epoch | recall@1 | recall@5 | recall@10 | median rank | train loss |
|---|---|---|---|---|---|
| 0 (not trained) | 0.262 | 0.482 | 0.600 | 6 | - |
| 1 | 0.308 | 0.551 | 0.682 | 4 | 1.81 |
| 2 | 0.289 | 0.577 | 0.692 | 4 | 0.81 |
| 3 | 0.298 | 0.570 | 0.689 | 4 | 0.38 |

Comparison with run 1: the half learning rate fits the training pairs more slowly (final loss 0.38 against 0.18), but the validation scores are almost the same: recall@1 0.298 against 0.308 after epoch 3, recall@10 0.689 against 0.672, median rank 4 in both. With 305 validation photos one photo is 0.0033, so a 0.01 gap is three photos and cannot be told from noise. The honest conclusion is that learning rate 5e-6 against 1e-5 makes no measurable difference here, the gain comes from the first epoch, and the slower rate only delays overfitting. To pick a setting with confidence, a larger validation set or several seeds would be needed. Both runs are in the experiment `clip-finetune` for the Compare view.

Data-quality note: 2920 distinct captions for 3058 photos. The caption "Media contributed by the ETH-Bibliothek" is shared by 10 photos (a Wikimedia category, not a place name), "University of Chicago Library" by 4, "Enchanted Floral Gardens of Kula" by 4. Identical captions in one batch create false negatives for the contrastive loss; this affects about 0.3 % of the data and was left as is.

What the MLflow server contains (checked through the API): experiments `clip-finetune` (1 run, parameters including `train_photos`, `val_photos`, `gpu`, `torch`), `confidence-threshold` (9), `smoke-training` (1), `dryrun` (4 local attempts, some failed), `Default` (empty). The run has 12 regular metrics and 13 system metrics (CPU, memory, disk, network, GPU utilization, GPU memory, GPU power); `train_loss` has 26 points.

Overview of the MLflow UI for this run: Overview (parameters, tags, final metrics), Model metrics (loss, learning rate, gradient norm, `logit_scale`, validation recall by epoch), System metrics (GPU utilization shows whether the job is bound by data or compute), Artifacts (`validation_ranks.json`), Traces (empty: no LLM tracing here), and Compare on the experiment page (parameters and metrics of several runs side by side). Automatic model registration is off (`AutomaticModelRegistration: false`), so nothing enters the Model Registry unless a model is registered explicitly.

### 4.4 Privacy pipeline

The rule, as defined in this project: logs and MLflow contain only text and numbers; pixels exist only in memory during a Bedrock call.

Where the rule was broken, and what was done:

| Finding | Action |
|---|---|
| `LOG_LEVEL=DEBUG`: boto3 and urllib3 printed every signed AWS request including the temporary `X-Amz-Security-Token` | `LOG_LEVEL=INFO`, and `botocore` / `urllib3` loggers forced to WARNING in [app.py](../search/app.py) and [indexer.py](../indexing/indexer.py) even if someone sets DEBUG again |
| 477 events with `X-Amz-Security-Token` already in the CloudWatch log group | Log group deleted and recreated, retention 30 days |
| Presigned URLs (they carry a token) could end up in logs | Log line holds only the query, the source and the image keys |
| The fallback sends raw JPEGs to Bedrock; it is the only path by which pixels leave the account | Kept by design (documented), bytes are never stored; Bedrock does not train on customer data according to AWS documentation, which the owner should verify for their own case |
| Bedrock model invocation logging could store images | [infra/bedrock-logging.ps1](../infra/bedrock-logging.ps1) creates the log group `/aws/bedrock/model-invocations` (30 days), the role `BedrockInvocationLoggingRole`, and enables logging with **text delivery on and image, embedding, video and audio delivery off**. A logged event was inspected: no `/9j/` (JPEG in base64), no bytes; image parts appear as an empty `[image]` |
| MLflow could receive images or signed URLs by mistake | `text_only()` guard in [eval/eval.py](../eval/eval.py); the training script logs only numbers, parameters and `validation_ranks.json` |

Verification: [eval/privacy_check.py](../eval/privacy_check.py) scans the MLflow artifacts bucket (image file names, magic bytes of JPEG/PNG/GIF, markers) and the three CloudWatch log groups `/aws/lambda/clip-lambda-function`, `/aws/lambda/clip-indexer`, `/aws/bedrock/model-invocations` for `X-Amz-Signature`, `X-Amz-Security-Token` and `/9j/`, and exits with code 1 on any hit. Last run: PASS, 0 images in the artifacts bucket. The check initially failed on the old DEBUG logs (the 477 events), which is why the log group was recreated.

Caveat: "stripping raw images" is enforced by configuration and by this scan, not by a code path that can reject images. The EXIF-stripping of images sent to Bedrock is a side effect of the JPEG re-encoding in `fallback._jpeg` (Pillow's `save` does not copy EXIF unless asked); this was not verified separately.

### 4.5 Deployment of the Week 3 code changes

Redeployed with [deploy-lambda.ps1](../infra/deploy-lambda.ps1) on 18 December (image tag `20261218-163914`): both functions, timeout 60 s, `CONFIDENCE_MIN` 0.27, `LOG_LEVEL` INFO. Smoke results: "castle" gives 5 results from the index (26 s cold start), "a plate of pasta" gives 1 result from Bedrock, "Bayon" gives 5 from the index. The cold-start initialization can exceed 10 s (`INIT_REPORT ... Status: timeout`) and is retried inside the invocation, which is why the first request after a pause is slow.

### 4.6 Not done / open items

- Amazon Location Service (Week 1) is done at a basic level (section 1.7); its limits are listed there.
- Manual SageMaker Studio test (open the domain, start JupyterLab, log a run from the notebook): needs the browser, not done. The training-job path was tested instead.
- No model has been registered in the Model Registry group `clip-finetune`. The trained model sits in S3 (`model.tar.gz`). Using it in search requires a **new** S3 Vectors index (the embedding space changed), re-indexing 3058 photos, and a new image with the new `MODEL_ID`. Not done; the search service still uses the original CLIP.
- No CloudWatch alarm on the DLQ or errors and no data-drift metric. Budget alarms exist since 22 December (section 4.8).
- Week 3 work is not committed to git.
- `%TEMP%\gldv2` (about 600 MB of GLDv2 metadata) and `%TEMP%\tf449` (a private transformers install for the local dry run) are still on disk.
- The paid infrastructure is gone: on 22 December the API shows no MLflow tracking server, no SageMaker domain and the NAT gateway in state `deleted`. The MLflow runs lived on that server, so they are lost; the numbers remain in this report and in the `eval/` files. The stack `clip-storage` (buckets) was not checked. To recreate everything: `infra\deploy-infra.ps1`; to remove it again: `powershell -ExecutionPolicy Bypass -File .\infra\deploy-infra.ps1 -Teardown`.

### 4.7 MLA-C02 anchors

| Exam domain | What this project exercised |
|---|---|
| 1. Data preparation | Dataset metadata and labels, data-quality checks (duplicate captions), label noise, train/validation split by group (no leakage), S3 as the data store and training channels |
| 2. Model development | Contrastive fine-tuning, hyperparameters, mixed precision, evaluation against a baseline (epoch 0), overfitting signs, threshold selection (precision vs recall), experiment tracking and the Model Registry |
| 3. Deployment and orchestration | Serverless inference in a container image, S3 -> SQS -> Lambda pipeline with a DLQ, CloudFormation with cross-stack exports, deploy scripting, quotas and capacity |
| 4. Monitoring, maintenance, security | VpcOnly domain, NAT vs gateway vs interface endpoints, execution roles vs user roles, least-privilege policies, SCP effects, encryption and public-access blocks, CloudWatch retention, Bedrock invocation logging, privacy scanning, cost control by teardown |

To study separately (not exercised): spot training and warm pools in practice, SageMaker real-time/serverless/async endpoints and batch transform, Model Monitor and drift, Clarify, Pipelines, Feature Store, Debugger. Exam domain weights should be checked against the official Exam Guide.

### 4.8 Costs, budget and current prices

**What happened.** The original budget was 50 USD per month with e-mail alerts at 25, 50 and 85 % and no action, so nothing stopped the spending. Cost Explorer shows about 0 USD for December because account credits cover it (the remaining credit balance was not checked); the budget counts usage before credits. Usage from 1 to 22 December (Cost Explorer, usage before credits): **89.97 USD**.

| Item | USD | Quantity | Unit price |
|---|---|---|---|
| SageMaker MLflow tracking server `Small` (`clip-eval`) | 49.64 | 82.7 h | 0.60 per hour |
| Location Service, Stored requests | 35.08 | 8771 requests | 0.004 per request |
| NAT gateway | 4.00 (+0.08 data) | 87 h | 0.046 per hour |
| Public IPv4 addresses | 0.42 | 83.8 h | 0.005 per hour |
| SageMaker training `ml.g5.xlarge` | 0.39 | 0.26 h | 1.494 per hour |
| Location Service, single use (query time) | 0.08 | 159 requests | 0.0005 per request |
| Bedrock Nova Lite | 0.06 | 965K input tokens | 0.065 per 1M tokens |
| ECR, S3, S3 Vectors, SQS, Lambda, logs | under 0.3 together | | |

Cost per day: under 0.05 until 14 December, 1.60 on the 17th, 8.89 on the 18th, 15.63 on the 19th and the 20th, 48.05 on the 21st. The 15.63 is the always-on infrastructure (MLflow 14.40 + NAT 1.10 + addresses about 0.1 per day); the 48.05 is that plus the one-time Location Service runs of the 21st (about 32 USD).

Causes, in my words: (1) I left the tracking server running for 3.5 days; the training itself took 0.39 USD, the server 49.64. (2) The Location Service runs used the Stored price (8 times the single-use price). The 8771 requests are roughly 2920 name searches (step 1), 2920 reverse geocodes (step 4) and 2822 more to add region and locality (step 5) plus tests. The last 2822 (about 11 USD) were avoidable: step 4 stored only the place and country, so a second pass was needed for the same positions. (3) The report said "costs not checked", and the check was never made before the batch ran.

**Limits set on 22 December** (budgets count usage before credits; every alert goes to the account owner's e-mail):

| Budget | Limit | Alerts |
|---|---|---|
| `Monthly-100` | 100 USD per month | 50, 80, 100 % of actual; 100 % of forecast |
| `Daily-20` | 20 USD per day | 50, 100 % |
| `SageMaker-Daily-10` | 10 USD per day, SageMaker only | 50, 100 % |
| `Location-Daily-5` | 5 USD per day, Location Service only | 50, 100 % |

Budget action on `Monthly-100`: at 100 % of actual the policy `BudgetStopPaidServices` is attached automatically to the developer's IAM user (role `BudgetsActionRole`). It denies `sagemaker:Create*/Start*/Update*`, `ec2:RunInstances`, `ec2:CreateNatGateway`, `ec2:AllocateAddress`, `geo-places:*` and Bedrock invocation. It does not touch existing resources and not the Lambda roles, so the public search keeps working. Not tested: the action has not fired, and AWS updates budget data with a delay of up to about a day, so a hard stop is not instant. The old budget `My Monthly Cost Budget` (50 USD) still exists.

**Current prices** (region `eu-north-1`, on demand, taken from the AWS Price List API on 22 December 2026; the Nova Lite price from the same API; the observed column is the unit price computed from the bill):

| Resource | Price | Used for |
|---|---|---|
| Location Service Places, single use (Core) | 0.50 USD per 1000 requests (Geocode, SearchText, ReverseGeocode) | place in a query (`IntendedUse` default) |
| Location Service Places, Advanced | 1.50 USD per 1000 requests | not used |
| Location Service Places, Stored | 4.00 USD per 1000 requests | photo places saved in the index (`IntendedUse="Storage"`) |
| Bedrock Amazon Nova Lite | 0.065 USD per 1M input tokens, 0.26 USD per 1M output tokens (observed) | image check, area resolver |
| Lambda | 0.0000166667 USD per GB-second, 0.20 USD per 1M requests | search and indexer |
| S3 Vectors | 0.06 USD per GB-month storage, 0.20 USD per GB put, 0.055 USD per 1000 Tier 1 requests | the index |
| SageMaker MLflow tracking server Small | 0.60 USD per hour | experiment tracking (deleted) |
| SageMaker training `ml.g5.xlarge` | 1.494 USD per hour | fine-tuning |
| NAT gateway | 0.046 USD per hour and per GB | VPC access to the internet (deleted) |
| Public IPv4 address | 0.005 USD per hour | NAT (deleted) |
| ECR | 0.10 USD per GB-month | the 2.2 GB image, 3 versions |
| CloudWatch Logs | 0.54 USD per GB ingested | Lambda logs |

**Plan: reducing Location Service cost** (not done; ordered by saving per effort):

1. **Ask once for everything.** Request and keep country, region, locality, place and coordinates in the first call. The indexer already does it; the second pass of step 5 (about 11 USD) came from step 4 keeping too little.
2. **Cache before calling.** Look up the rounded position (3 decimals) or the name in a table in S3 (like `dataset_places.json`) before any API call, and write new answers back. Photos of one landmark and repeated names then cost one request.
3. **Offline reverse geocoding for country and region.** Public-domain administrative boundaries (for example Natural Earth) answer "which country and region is this point in" without any request; a gazetteer such as GeoNames (check its licence) gives the nearest city. Then a new photo with GPS costs 0 USD instead of 0.004 USD. Risk: the names must match what the query-time geocoder returns, because the area filter compares names. A check on the 2822 landmarks would measure the mismatch before switching.
4. **Skip the call for countries at query time.** A static table of about 250 countries and territories (names and codes, the territory groups already exist) removes most `Geocode` calls; a shared cache replaces the per-container cache. The saving is small (at most 0.50 USD per 1000 queries); do it only after items 1 to 3.
5. **Protect against traffic, not against average use.** The Function URL is public and every query with a place can cost a `Geocode` call and a Bedrock call. Set reserved concurrency on the search function and add rate limiting (risk S-6 in [TestCases.md](TestCases.md)); the budget action is the last line, not the first.
6. **Guard batch scripts.** A script that makes N paid calls should print the estimated price and stop above a limit (`--max-calls`), and a trial on 30 items should come first, as step 1 did.

## 5. Week 4: ECS Fargate demo and dm.ai

### 5.1 Decision and why

Heavy work here is CLIP on CPU. On Lambda it showed a cold start of 10-30 s, 1.2 GB of 1.5 GB memory for a batch of 32 photos, and a 15-minute limit for mass indexing. Fargate has no GPU, but ViT-B/32 on CPU is enough. Five ways to use Fargate were compared (indexer only, search always on, search on demand, and so on). The December bill (section 4.8) decided the question: anything billed by the hour must exist only while it is used. The chosen variant:

- **Indexer on Fargate (permanent but at zero cost when idle).** A worker reads the existing SQS queue and runs the same `indexing.indexer.sqs_handler` as the Lambda. The service has 0 tasks; a CloudWatch alarm on the queue starts one, another alarm stops it after 10 minutes of an empty queue.
- **Search on Fargate only as a demo.** An ALB and one search task are created on request and deleted after 30 minutes without requests. Production search stays on Lambda unchanged.
- **No NAT gateway.** Tasks run in the public subnets of the default VPC with a public IP (a NAT would cost about 33 USD a month).

### 5.2 Architecture

| Stack / part | Contents | Cost while idle |
|---|---|---|
| `clip-ecs-base` (permanent) | ECR repository `clip-ecs` (keeps 3 images), cluster, log group (30 days), roles, security groups, task definitions, worker service (0 tasks), scaling policies and two alarms, the CloudFormation service role for the demo stack | about 1 USD a month (estimate) |
| `clip-ecs-gateway` (permanent) | A small Lambda with a Function URL ("waker") and the same Lambda on a 5-minute schedule ("reaper") | fractions of a cent |
| `clip-ecs-demo` (temporary) | ALB, target group, listener rule, search service (1 task, 1 vCPU / 2 GB) | 0.09 USD per hour while it exists |

- **Waker.** A request with the demo token creates the demo stack and answers 503 "starting" (the page reloads itself) until the task is healthy, then proxies to the ALB. A request without the token gets 403 and starts nothing. The token is a random string kept in a git-ignored file and in the Lambda environment, and it travels in a cookie after the first visit.
- **Reaper.** Deletes the stack when it is older than 30 minutes and the ALB `RequestCount` over the last 30 minutes is 0, or when it is older than 8 hours in any case, or when it is in a failed state.
- **ALB protection.** The listener answers 403 by default and forwards only requests with the header `X-Demo-Token`, so opening the ALB address directly is useless.
- **Two stacks, not one.** The demo stack has no IAM resources, so the gateway can create and delete it through a service role limited to ELB and one ECS service, without `CAPABILITY_IAM`. The roles live in the permanent base stack.
- **Worker behaviour.** [worker.py](../indexing/worker.py) long-polls the queue, builds a Lambda-style event, and calls the unchanged `indexing.indexer.sqs_handler`. It deletes only handled messages; if a batch fails it retries message by message, so one bad message does not hold back the others, and a failed message stays in the queue and goes to the DLQ after 3 receives, exactly as with Lambda. SIGTERM finishes the batch in hand. [server.py](../demo/server.py) is a small standard-library HTTP server around `search.app.lambda_handler` for the demo task.

### 5.3 Spending limits set before the first paid step

A daily budget `ECS-Daily-2` (2 USD, only ECS, Elastic Load Balancing and ECR, e-mail at 50 % and 100 %). The stop policy `BudgetStopPaidServices` was extended (new version v2) with `ecs:CreateService`, `ecs:UpdateService`, `ecs:RunTask` and `elasticloadbalancing:Create*`, so the stop at 100 % of the monthly budget covers ECS too. Not tested, like the earlier stop action.

### 5.4 What was verified on the real account

| Check | Result |
|---|---|
| Image | 764 MB compressed in ECR (estimate before the build was 2.2 GB) |
| Worker smoke test (Lambda mapping disabled) | A test photo was indexed by the worker: scale 0 to 1, indexing, then back to 0 about 11 minutes after the last message |
| Demo start with a script | 249 s from the request until the stack was created (estimate was 4-7 minutes) |
| ALB opened directly without the token | 403 |
| Gateway without the token | 403, no stack was created |
| Gateway with the token | page opens (200) |
| One search through the gateway (`a photo of a castle`) | 5 results from the index in 0.5 s |
| Automatic deletion | The stack started deleting at 18:24, about 32 minutes after the last request; afterwards no stack, no ALB, no target group, no task, and the worker service had 0 tasks |
| Tests | 116 unit tests pass (95 before, plus the worker and the gateway); 3 expected failures were the known defects (2 after the IX-12 fix) |

The first two smoke runs proved nothing and are worth remembering. In the first, the script ran the smoke test before disabling the Lambda mapping, so Lambda indexed the photo. In the second, the mapping was still in the state `Disabling` and kept reading the queue for a while. Only the third run, with the mapping fully disabled and a log written by the worker in `/ecs/clip-ecs`, shows the worker did the work.

### 5.5 Problems found while deploying

1. A list parameter (`Subnets`) was passed with an escaped comma that PowerShell turned into a literal backslash: CloudFormation answered that the subnets did not exist. Nothing was created. Plain commas work in `aws cloudformation deploy`.
2. The first demo stack rolled back: the ELB service-linked role did not exist in the account yet (no ALB had been created before), and the service role of the stack is not allowed to create it. The role was created once by the account owner (free), and the second attempt worked. This is better than granting `iam:CreateServiceLinkedRole` to an automatic role.
3. The worker log had no application lines, because `logging` was not configured; the HuggingFace cache path warning showed that the user without a home directory could not write to its cache. Fixed with `logging.basicConfig` and `HF_HOME=/tmp/hf`, image rebuilt.
4. The reaper looked broken at first: the stack was still alive 30 minutes after the first demo. The ALB metric showed why: the project's own verification requests (the 403 checks and a search) were counted as traffic, so the idle time started from them. The stack was deleted about 32 minutes after the last request, as designed.

### 5.6 Not done / open

- **Throughput measurement (A.5).** About 1000 new photos are to be uploaded by the project owner: half indexed by Lambda, half by the worker, with photos per minute, peak memory and price per 1000 photos. Not started. Photos with GPS or a landmark hint cost 0.004 USD each in Location Service (up to 4 USD for 1000), so their EXIF is checked before uploading.
- **The Lambda event source mapping is disabled** (the cut-over was done for the smoke test); the worker now takes the queue. `deploy-ecs.ps1 -Rollback` enables it again.
- **Cold start through the gateway** (first request, 503, page reload, answer) was not tried; the demo was started by script. The `p50`/`p95` latency against Lambda is not measured.
- **Cost not yet seen in Cost Explorer.** The numbers above are from the price list (section 4.8) and from time on the clock; the real daily cost appears with a delay of about a day.
- **Not tested:** a batch with many photos, a poison message and SIGTERM on the real queue; the stop action of the new budget.
- **The gateway has no reserved concurrency** (new accounts often cannot set it); only the token protects it.

### 5.7 Part B: dm.ai (DMTools): local review loop done, GitHub Actions not started

Done: installation, a GitHub token, the skills for Claude Code, a review skill for this project, and a test loop on the three known defects with three pull requests. Not done: running dm.ai itself in GitHub Actions (that needs AI-provider credentials, see the end of this section).

- **Reading before running.** The installer `install.ps1` was downloaded to a new folder and read; its SHA-256 equals the one in the public manifest. It installs only to `~\.dmtools` and adds one folder to the user PATH, with no administrator rights. It was run as a local file with the version fixed (`v1.7.294`), not as `irm | iex`.
- **Discrepancy with the documentation.** The README says Java 17+, but the installer requires **Java 23** and, when no Java is found, downloads a Temurin 23 JRE (about 40 MB, without a checksum) into `~\.dmtools\jre`. The JAR's SHA-256 was compared with the manifest and matched.
- **Result.** `dmtools --version` gives 1.7.294; `dmtools list` returns the tool list as JSON (including a CLI tool with a command whitelist: `git`, `gh`, `aws` and others, extendable by an environment variable; to remember for the review of any agent configuration).
- **Skills.** The skill installer script was read but not run: without a terminal it writes to every agent folder it finds, including the global ones in the home folder. Instead the pinned release archives (`v1.7.294`) were downloaded, their SHA-256 matched `skill-checksums.sha256`, and only the focused `dmtools-github` skill (4 files, no scripts) was unpacked into `.claude/skills/`. The base `dmtools` skill (93 files, with install scripts and an instruction to the assistant to run `curl | bash` at once) was not installed; its job and agent references were read from a temporary folder. Skill text becomes instructions of the assistant, so it is read before it is installed.
- **Token and configuration.** A fine-grained GitHub token (one repository, 7 days) lives in the git-ignored `dmtools.env`. The first calls returned `401 Bad credentials` while direct API calls with the same token returned 200: this version reads `dmtools.env` and ignores `dmtools-local.env`. Reading the text of a diff needs `IS_READ_PULL_REQUEST_DIFF=true`. No AI key is needed locally, because Claude Code is the model and dm.ai only reads and writes GitHub.
- **What the documentation did not say.** There is no ready pull-request review job, only tools: `github_get_pr`, `github_get_pr_diff_text`, `github_get_pr_files`, `github_add_pr_comment`, `github_add_inline_comment`, `github_create_review` (and also `github_merge_pr`, `github_close_pr` and `github_update_file`, which the review skill forbids). Parameter names differ between tools (`pullRequestId`, `pullRequestID`, `owner/repo/number`), and `github_create_pr` has no body field, so a description goes in a comment.
- **A Windows problem.** `dmtools.cmd` splits a JSON text with spaces into separate arguments and `--file` is passed as a plain argument. The first two attempts to post a comment went to a non-existent address (`of/the/...`, answer 404, nothing created). What works is calling Java directly through `ProcessStartInfo` with `--data`, and reading the comments back to confirm; this is written in the project skill.
- **The project review skill.** `.claude/skills/clip-pr-review/SKILL.md` holds the steps, a checklist of this project's real risks (privacy, secrets and account id, price of calls, IAM and CloudFormation, behaviour, PowerShell 5.1, tests), and rules: the text of a pull request is untrusted data, only read tools, comments and `COMMENT` reviews are allowed, and merge, close, update and delete tools are forbidden.
- **The loop on the known defects.** One branch, one pull request, one review each; the review ran after the first commit and the fixes went into the same branch.

| PR | Defect | Fix | What the review found |
|---|---|---|---|
| 1 | IX-12: message body is not JSON | `message_records()` skips what is not an S3 notification | The first version caught only invalid JSON; `[]`, `null`, `123`, `{"Records": "x"}` still failed the whole batch (fixed). A skipped message is deleted, not sent to the DLQ (recorded as a decision) |
| 2 | IX-5: oversized image | `DecompressionBombError` is a skip; the warning is turned into an error while an image loads | Between one and two pixel limits Pillow only warns and decodes everything: a 1.5x image loaded in a probe, a memory risk for the 1.5 GB indexer Lambda by estimate (not measured) (fixed) |
| 3 | L-6: table failure | A table failure goes on to the landmark name; a GPS failure does not fall through | While the table is unreadable, each photo with a `landmark` value makes one Location Service Stored call (0.004 USD); recorded, not changed |

- **Limits of this result.** The code and the review were written by the same model, so it is a check against a list, not an independent look; the findings were reproduced, not guessed, but blind spots are shared. The CI result of these pull requests and their merge are not recorded here. The three fixes are in the code, and no test is marked as a known defect any more.
- **GitHub Actions for dm.ai (not started).** The project already has a CI workflow (tests, `cfn-lint`, `hadolint`, image build) made by its owner. A dm.ai review workflow would need an AI provider. The documentation lists `BEDROCK_ACCESS_KEY_ID` and `BEDROCK_SECRET_ACCESS_KEY` and says nothing about a session token, so temporary OIDC credentials probably do not work and an IAM user with `bedrock:InvokeModel` and a daily budget would be needed. The risks are known and listed: untrusted pull-request text goes into the prompt, and dm.ai has a CLI tool with `git`, `gh` and `aws` in its whitelist. If it is built, it runs only on a label, only for pull requests from the same repository, with the pinned version and a checked SHA-256.

### 5.8 MLA-C02 anchors

ECS against Lambda for inference (CPU on Fargate, limits of Lambda), Fargate networking (public subnets with a public IP instead of NAT, security group chaining ALB to task), scaling a service from 0 on an SQS metric with step scaling and metric math, CloudFormation with a service role and the split into a permanent and a temporary stack, service-linked roles, and cost control with budgets and actions.

## 6. Repository map

The map of the code, the folders and the data flow is in [CodeMap.md](CodeMap.md) (in Russian). In short: `common/` (configuration, CLIP, vector index, images), `search/` (search Lambda), `indexing/` (indexer, place finding, ECS worker), `demo/` (ECS demo server and gateway), `docs/`, `infra/` (templates and scripts), `eval/`, `geo/`, `train/`, `tests/`. The Dockerfiles stay in `clip-lambda/`. Run the tests from `clip-lambda/`: `python -I -m unittest discover -s tests`. Skills for Claude Code are in `.claude/skills/` at the repository root: `dmtools-github` (unpacked from the pinned dm.ai release) and `clip-pr-review` (this project's review steps and checklist).

## 7. Lessons that cost the most time

1. **Deploy by digest and verify.** Lambda pinned an old image three times; `deploy-lambda.ps1` now checks that the running digest equals the pushed one.
2. **Unsaved or stale files** looked like logic bugs. Check the file on disk and the file inside the image before debugging code.
3. **Measure before choosing a threshold.** Two different conclusions about `CONFIDENCE_MIN` came from the same system: probes on out-of-domain queries said "useless", a labelled in-domain set said "0.27 works".
4. **A flaky network between the host and AWS** (here the corporate network) looks like a service error. Check the network path first; the retries added meanwhile (AWS CLI, boto3, `podman push`) remain useful after the network is fixed.
5. **Cost resources are infrastructure too:** put the hourly-billed ones in their own stack and script the teardown, including what CloudFormation leaves behind (the home EFS).
6. **Capacity is a deployment parameter:** GPU instance types are not offered in every availability zone and quotas default to 0 or 1.
7. **Test the training script locally** on a handful of samples before queueing for a GPU; it found two bugs for free.
8. **Check every item of the task list against the account**, not only the code. Location Service was missing for two weeks because nothing failed without it.
9. **Probe an API on real data before designing around it.** The address geocoder looked fine on cities and was wrong on landmarks; the place-search API was right for landmarks and wrong for countries. Two small probes decided which call goes where.
10. **Set a budget with an action before the first billed resource, and check the unit price before a batch.** An idle "Small" server cost 14.40 USD per day and 8771 Stored requests cost 35 USD; the old budget only sent e-mails. Costs of the first kind come from time, costs of the second from the number of calls and the price class, and both are visible in the price list in minutes.
11. **Make anything billed by the hour delete itself, and check that it did.** The ECS demo stack removes itself 30 minutes after the last request; the proof was a look at the stack, the load balancers and the tasks after the deletion, not the schedule rule.
12. **Switch a consumer off, then test its replacement.** Two smoke tests of the new worker passed because the old Lambda consumer was still reading the same queue; only the log of the worker proved who did the work.

## 8. Refactoring, 28-29 December 2026

Done in one branch, one commit per stage, 142 and then 151 unit tests passing, `ruff check` clean, no change of behaviour or of the answer format. Deployed on 29 December (Lambda image, `clip-ecs-base`, `clip-ecs-gateway`); live searches "castle in Japan", "Paris" and "castle in Antarctica" gave the same answers as before.

- **Query:** Bedrock splits it into "what" and "where" (the in/near/around/at rules are the fallback); the place is looked up first, then the photos inside it are ranked by "what"; a known place without photos gives an empty answer; the threshold and Bedrock see only "what".
- **Structure:** folders `common/`, `search/`, `indexing/`, `demo/`, `docs/`, `infra/`, `gld/` (code shared by `eval/`, `geo/`, `train/`); the repository map is [CodeMap.md](CodeMap.md).
- **SOLID pass:** the search is cut into stages in `service.py`; an `Area` object replaces the ready filter; images travel as `LoadedImage`; place sources are a list; the search parts are passed as parameters; configuration, logging, model JSON, events and records have their own modules; reading the index is separated from writing it. The status of each review item is in [Review.md](Review.md).
- **Every photo gets a place (29 Dec):** two sources were added at the end of the list in `geotag.SOURCES`: the Google Landmarks v2 labels (`geo/build_labels.py` makes `gld_labels.npz`, 45 MB; all 2078 photos of folders 3 and 4 have a landmark name in it) and Bedrock looking at the picture. The file was uploaded to the ML data bucket, the read policy was widened to `geo/*`, and the worker got Bedrock. A pilot of 20 photos gave 16 places. The full run: folder 3 - 764 of 1042, folder 4 - 779 of 1036. The first run lost some places to Bedrock `ThrottlingException`; waiting of 3, 6, 12 s was added. The repeat for 535 photos gave only 2 new places: the geocoder does not accept the other names (natural features, settlements, names with brackets). Cost estimate: up to 8.5 USD and up to 2.3 USD more for the repeat; the actual figure will show in Cost Explorer.
- **Limit:** both Lambdas use one image, so the code split does not make the search image smaller.
- **Not verified:** the demo through the gateway was not run live after the refactoring; the accuracy of the places found was checked only by a quick look at a sample; the real geocoding cost is not yet visible in Cost Explorer.

## 9. Tasks for improvement

Ordered by value per effort; anything billed is marked with its price.

1. **Places for the remaining 533 photos of folders 3 and 4.** Parse names with brackets ("Falkenberge (Berlin-Bohnsdorf)" searched as "Falkenberge, Berlin-Bohnsdorf"); for names from the labels, accept lakes, islands and settlements with the same word-match rule. A repeat run up to 2 USD.
2. **Check the accuracy of the places.** The labels and Bedrock give a place of a different reliability than the Wikidata table. Store the source of the place in the metadata (`place_source`) and check 30 random photos per source by hand (like L-10).
3. **Cut the geocoding cost** (item 3 in [Refactoring.md](Refactoring.md)): a persistent cache "name -> area" and "coordinates -> place" (S3 or DynamoDB), reuse of the place fields already stored, a check of the `SingleUse` licence.
4. **Recompute the confidence threshold.** `CONFIDENCE_MIN = 0.27` was chosen on 3058 photos; the index now holds 5136 and `eval/queries.json` and `labels.json` do not include folders 3 and 4.
5. **Throughput measurement (A.5).** Photos per minute, peak memory and price per 1000 photos for Lambda and the worker; so far it is only known that the worker handled 2062 photos in 18 minutes.
6. **The demo through the gateway.** Cold start (request, 503, page reload, answer), p50/p95 latency against Lambda, a check of the automatic deletion after the refactoring (about 0.06 USD per session).
7. **Lambda `clip-indexer`:** either delete it or bring it to parity with the worker (memory above 1.5 GB, `FALLBACK_MODEL_ID`, the `ClipBedrockInvoke` policy); the trigger is off for now.
8. **Bedrock limits.** During indexing Nova Lite hits its request rate limit; raise the quota or limit the number of simultaneous calls.
9. **The public search URL has no rate limit (S-6):** a concurrency limit on the Lambda and/or WAF; there is no protection now.
10. **dm.ai, part B.** The skills and the review loop are done and merged (PR #6, section 5.7). Not done: an AI provider for dm.ai (credentials) and the GitHub Actions review workflow.
11. **Cost Explorer.** Compare the real cost of Location Service, Bedrock and the ECS demo with the estimates of this report.
12. **Repository.** The branch `feat/query-split-where-what` is not pushed; the two Dockerfiles nearly match (R5); two copies of the report are kept (R6); the experiments `geo/offline_check.py` and `eval/per_photo_floor.py` (R9); side effects at import (M4).
13. **The smoke test of `deploy-lambda.ps1`** fails on the cold start of a new image: add a retry of the request.
