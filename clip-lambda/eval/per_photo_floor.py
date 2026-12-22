"""Replay "every photo of the top 10 must reach the similarity floor" on the labelled queries (results.json, labels.json).
Shows how many photos stay, how precise they are and how many no-answer queries come back empty, per floor.
Run: python -I eval/per_photo_floor.py        (offline, no AWS)
"""

import json
from pathlib import Path

here = Path(__file__).parent
rows = json.loads((here / "results.json").read_text(encoding="utf-8"))["rows"]
labels = {label["id"]: label for label in json.loads((here / "labels.json").read_text(encoding="utf-8"))}

print("floor | shown/query | precision | relevant shown | answerable queries left empty | no-answer queries left empty")
for floor in (0.0, 0.22, 0.24, 0.25, 0.26, 0.27):
    shown = relevant_shown = judged_shown = 0
    answerable = answerable_empty = no_answer = no_answer_empty = relevant_in_answerable = 0
    for row in rows:
        label = labels[row["id"]]
        relevant, judged = set(label["relevant"]), set(label["judged"])
        kept = [t for t in row["top"][:10] if t["similarity"] >= floor][:5]
        shown += len(kept)
        judged_shown += sum(t["image"] in judged for t in kept)
        relevant_shown += sum(t["image"] in relevant for t in kept)
        if relevant:
            answerable += 1
            answerable_empty += not kept
            relevant_in_answerable += sum(t["image"] in relevant for t in kept)
        else:
            no_answer += 1
            no_answer_empty += not kept
    print(f"{floor:.2f}  | {shown / len(rows):.2f} | {relevant_shown / max(judged_shown, 1):.2f} | "
          f"{relevant_in_answerable / answerable:.2f} | {answerable_empty}/{answerable} | {no_answer_empty}/{no_answer}")
