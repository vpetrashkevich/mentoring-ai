"""Precision of "<what> in <where>" queries on the live function.

Each query in place_queries.json lists the country codes its results may come from ("allow"; empty = no area expected).
The country of a result is read from the response (field "country") or, when missing, from the dataset table.
Run: python -I eval/place_eval.py <function URL>      Read-only: it only sends search queries.
"""

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = sys.argv[1] if len(sys.argv) > 1 else sys.exit("usage: python -I eval/place_eval.py <function URL>")

table = json.loads((ROOT / "geo" / "dataset_places.json").read_text(encoding="utf-8"))


def table_country(key: str) -> str:
    landmark = table["landmarks"].get(table["photos"].get(Path(key).stem))
    return landmark["country"] if landmark else ""


def search(query: str) -> dict:
    request = urllib.request.Request(URL, json.dumps({"query": query}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as reply:
        return json.load(reply)


def main() -> None:
    queries = json.loads((Path(__file__).parent / "place_queries.json").read_text(encoding="utf-8"))
    total = leaks = 0
    print(f"{'query':34} {'area':14} {'n':>2} {'ms':>5}  countries (leaks marked *)")
    for item in queries:
        import time
        started = time.time()
        reply = search(item["q"])
        ms = int((time.time() - started) * 1000)
        results = reply["results"]
        codes = [r.get("country") or table_country(r["image"]) or "??" for r in results]
        allow = set(item["allow"])
        bad = [c for c in codes if allow and c not in allow]
        total += len(codes) if allow else 0
        leaks += len(bad)
        shown = " ".join(c + ("*" if allow and c not in allow else "") for c in codes)
        area = (reply.get("area") or "-") + ("~" if reply.get("approximate") else "")
        print(f"{item['q']:34} {area[:14]:14} {len(results):>2} {ms:>5}  {shown}")
    print(f"\nresults checked: {total}, from outside the allowed countries: {leaks}")


if __name__ == "__main__":
    main()
