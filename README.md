# mentoring-ai

CLIP image search on AWS (eu-north-1): a text query such as "a castle in Japan" returns the best matching photos from S3.
Photos are indexed with CLIP into S3 Vectors together with the place where they were taken; Bedrock (Nova Lite) helps
when the index is not sure and splits the query into "what" and "where". The code is in `clip-lambda/`.

- Code map, folders and data flow: [clip-lambda/docs/CodeMap.md](clip-lambda/docs/CodeMap.md).
- Reports: [English](clip-lambda/docs/ReportEn.md), [Russian](clip-lambda/docs/ReportRu.md).
- Tests (no AWS, network blocked), from `clip-lambda/`: `python -I -m unittest discover -s tests`.
- Deploy scripts (they change AWS and cost money): `clip-lambda/infra/deploy-lambda.ps1`, `clip-lambda/infra/deploy-ecs.ps1`.
- Rules for working in this repository: [CLAUDE.md](CLAUDE.md).
