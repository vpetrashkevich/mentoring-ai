# Refactoring list

Items to refactor, with their status.

| # | Where | What and why | Status |
|---|---|---|---|
| 1 | [places.py](../search/places.py) | Split the module. Parsing the query (`split_place`, `is_usable`, `locate`) is mixed with resolving a place name to an area (geocoder, model, `areas`, `box_filter`). The line between "what the user asked" and "where it is" is unclear; split into a query parser and a place resolver, keep `locate` as the thin entry point. Tests in `tests/` must pass unchanged | Done 28 Dec 2026: the query is split into what/where by Bedrock (`split_query`, with the rules as a fallback); `locate` returns the two parts. Both stay in one file, not split into two modules |
| 2 | Incoming request handling (starting at [app.py](../search/app.py)) | Rewrite the search service around one idea: separate the entities "what to search" (the image content, the CLIP text query) and "where to search" (the place, the area filter). The request is parsed once into these two parts, each is handled by its own component, and the search combines them. Related to item 1 (places.py); do them together | Done 28 Dec 2026: `app.search` filters by "where" first, then ranks by "what"; an empty part skips its stage; a known place without photos gives an empty answer; the threshold and Bedrock see only "what". Deployed |
