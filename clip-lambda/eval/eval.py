"""Replay the search policy on the labeled queries for several CONFIDENCE_MIN values and, optionally, log it to MLflow.

Policy (same as app.py): if the top-1 similarity of the index is at least the threshold, return the top 5 of the index;
otherwise return what the Bedrock judge keeps (a failed judge call falls back to the index results).

Inputs (in this folder): labels.json (your labels from the labeling page) and results.json (collect_results.py).
Threshold 0.0 means "never ask Bedrock", 1.01 means "always ask Bedrock".

Metrics, per threshold:
  fallback_rate          share of queries sent to the judge
  precision              relevant photos / returned photos (queries that returned nothing are skipped)
  hit_rate               share of answerable queries with at least one relevant photo returned
  relevant_shown         mean number of relevant photos returned per answerable query
  no_answer_correct      share of queries without any relevant photo that returned an empty list
  irrelevant_shown       mean number of irrelevant photos returned per query (all queries)
Only photos that you judged count as relevant, so the numbers are a lower bound for anything outside the top 10.

Usage:
  python eval/eval.py                                  # table only
  python eval/eval.py --tracking-uri <tracking server ARN>   # also one MLflow run per threshold
"""

import argparse
import json
import sys
from pathlib import Path

DEFAULT_THRESHOLDS = [0.0, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 1.01]


FORBIDDEN_IN_LOGS = ("X-Amz-", "AKIA", "ASIA", "data:image")   # signed links, access keys, inline image data


def text_only(data: dict) -> dict:
    """Privacy rule: only text and numbers go to MLflow. Refuse anything that looks like a signed link, a key or image data."""
    text = json.dumps(data, ensure_ascii=False)
    found = [marker for marker in FORBIDDEN_IN_LOGS if marker in text]
    if found:
        raise ValueError(f"Refusing to log: the data contains {found}")
    return data


def replay(rows: list[dict], labels: dict, threshold: float, top_k: int) -> tuple[dict, list[dict]]:
    per_query, unjudged = [], 0
    for row in rows:
        label = labels[row["id"]]
        relevant, judged = set(label["relevant"]), set(label["judged"])
        index_keys = [t["image"] for t in row["top"][:top_k]]
        confident = row["top"][0]["similarity"] >= threshold
        if confident:
            returned, source = index_keys, "index"
        elif "keep" in row["judge"]:
            returned, source = row["judge"]["keep"][:top_k], "bedrock"
        else:
            returned, source = index_keys, "index (judge failed)"
        unjudged += sum(k not in judged for k in returned)
        per_query.append({"id": row["id"], "query": row["query"], "kind": label["kind"], "source": source,
                          "top1": round(row["top"][0]["similarity"], 4), "returned": returned,
                          "relevant_returned": [k for k in returned if k in relevant], "answerable": bool(relevant)})

    answerable = [q for q in per_query if q["answerable"]]
    no_answer = [q for q in per_query if not q["answerable"]]
    returned_total = sum(len(q["returned"]) for q in per_query)
    metrics = {
        "fallback_rate": sum(q["source"] != "index" for q in per_query) / len(per_query),
        "precision": sum(len(q["relevant_returned"]) for q in per_query) / returned_total if returned_total else 0.0,
        "hit_rate": sum(bool(q["relevant_returned"]) for q in answerable) / len(answerable),
        "relevant_shown": sum(len(q["relevant_returned"]) for q in answerable) / len(answerable),
        "no_answer_correct": sum(not q["returned"] for q in no_answer) / len(no_answer) if no_answer else 0.0,
        "irrelevant_shown": sum(len(q["returned"]) - len(q["relevant_returned"]) for q in per_query) / len(per_query),
        "unjudged_returned": unjudged,
    }
    return metrics, per_query


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--tracking-uri", help="MLflow tracking server ARN; without it nothing is logged")
    parser.add_argument("--experiment", default="confidence-threshold")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    labels = {l["id"]: l for l in json.loads((here / "labels.json").read_text(encoding="utf-8"))}
    results = json.loads((here / "results.json").read_text(encoding="utf-8"))
    rows, meta = results["rows"], results["meta"]
    missing = [r["id"] for r in rows if r["id"] not in labels]
    assert not missing, f"queries without labels: {missing}"

    all_metrics = {t: replay(rows, labels, t, args.top_k) for t in args.thresholds}
    if 0.0 in all_metrics:
        assert all_metrics[0.0][0]["fallback_rate"] == 0, "threshold 0.0 must never use the judge"
    errors = sum("error" in r["judge"] for r in rows)
    print(f"{len(rows)} queries ({sum(bool(labels[r['id']]['relevant']) for r in rows)} answerable), "
          f"judge {meta['judge_model']}, {errors} judge errors, mean judge time "
          f"{sum(r['judge']['seconds'] for r in rows) / len(rows):.1f} s\n")
    print(f"{'threshold':>9} {'fallback':>9} {'precision':>10} {'hit_rate':>9} {'relevant':>9} {'no_ans_ok':>10} {'irrelev.':>9}")
    for t, (m, _) in all_metrics.items():
        print(f"{t:>9.2f} {m['fallback_rate']:>9.0%} {m['precision']:>10.2f} {m['hit_rate']:>9.0%} "
              f"{m['relevant_shown']:>9.2f} {m['no_answer_correct']:>10.0%} {m['irrelevant_shown']:>9.2f}")

    if args.tracking_uri:
        import mlflow   # imported here so the table works on a machine without MLflow
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(args.experiment)
        for t, (m, per_query) in all_metrics.items():
            with mlflow.start_run(run_name=f"threshold={t:.2f}"):
                mlflow.log_params({"confidence_min": t, "top_k": args.top_k, "queries": len(rows),
                                   "judge_model": meta["judge_model"], "candidates": meta["candidates"],
                                   "vector_index": meta["vector_index"], "clip_model": meta["clip_model"]})
                mlflow.log_metrics(m)
                mlflow.log_dict(text_only({"per_query": per_query}), "per_query.json")
        print(f"\nlogged {len(all_metrics)} runs to experiment '{args.experiment}'")


if __name__ == "__main__":
    main()
