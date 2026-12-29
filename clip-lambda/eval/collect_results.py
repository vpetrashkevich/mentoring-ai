"""Run the real search path once for every evaluation query and save the raw results to eval/results.json.

For each query it stores the top 10 of the vector index (image key + similarity) and what the Bedrock judge keeps from
the first FALLBACK_CANDIDATES photos (with the time of the call). eval.py replays different CONFIDENCE_MIN values on this
file, so the slow and paid part (CLIP, Bedrock) runs only once. Only text is saved: queries, S3 keys and numbers.

Run inside the project image (CLIP model, S3 Vectors, S3, Bedrock):
  podman run --rm --env-file .env --env-file <aws creds env file> -e AWS_DEFAULT_REGION=eu-north-1 -e AWS_REGION=eu-north-1 \
      -e FALLBACK_MODEL_ID=amazon.nova-lite-v1:0 -e PYTHONPATH=/var/task -v <project>/eval:/work \
      --entrypoint python3 localhost/clip-lambda:latest /work/collect_results.py
"""

import argparse
import json
import time
from pathlib import Path

from common import clip_encoder, config, runtime, vector_query
from search import fallback
from search.service import load_jpeg

POOL = 10   # same pool size as the labeling page


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, default=here / "queries.json")
    parser.add_argument("--out", type=Path, default=here / "results.json")
    args = parser.parse_args()
    runtime.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX", "FALLBACK_MODEL_ID")

    rows = []
    for q in json.loads(args.queries.read_text(encoding="utf-8")):
        top = vector_query.query(clip_encoder.embed_text(q["query"]), POOL)
        judge = {}
        started = time.perf_counter()
        try:
            judge["keep"] = fallback.verify(q["query"], top[: config.FALLBACK_CANDIDATES], load_jpeg)
        except Exception as exc:   # noqa: BLE001  a failed call is a result too: the app would then return the index results
            judge["error"] = repr(exc)[:200]
        judge["seconds"] = round(time.perf_counter() - started, 2)
        rows.append({"id": q["id"], "query": q["query"], "top": top, "judge": judge})
        print(f"{q['id']} top1={top[0]['similarity']:.3f} judge_keeps={len(judge.get('keep', []))}"
              f"{' ERROR ' + judge['error'] if 'error' in judge else ''} {judge['seconds']}s  {q['query']!r}")

    meta = {"judge_model": config.FALLBACK_MODEL_ID, "candidates": config.FALLBACK_CANDIDATES,
            "vector_index": config.VECTOR_INDEX, "clip_model": config.MODEL_ID}
    args.out.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
