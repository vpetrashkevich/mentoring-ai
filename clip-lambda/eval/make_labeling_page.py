"""Build eval/labeling.html: a page to check the ground-truth labels of the evaluation queries.

For every query in queries.json the page shows up to 10 photos from the vector index (plus the labeled photos when
there are only a few). Photos that the dataset labels mark as relevant are pre-ticked; you untick the wrong ones and tick
the missed ones. The order is shuffled so the rank of the index does not influence you. "Download labels.json" saves
the result; the progress is kept in the browser, so you can close the tab and come back.

The page contains signed S3 links valid for 6 hours and must not be committed (it is in .gitignore).
Run it inside the project image (it needs the CLIP model, S3 Vectors and S3), see eval/README-free usage below:

  podman run --rm --env-file .env --env-file <aws creds env file> -e AWS_REGION=eu-north-1 -e PYTHONPATH=/var/task \
      -v <project>/eval:/work --entrypoint python3 localhost/clip-lambda:latest /work/make_labeling_page.py
"""

import argparse
import json
import random
from pathlib import Path

import boto3
from botocore.config import Config

from common import clip_encoder
from common import config
from common import vector_store

POOL = 10                 # photos taken from the index for each query
SHOW_ALL_UP_TO = 5        # labeled photos are added to the page when a query has this few of them
URL_TTL = 6 * 3600

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label queries</title>
<style>
:root { --bg:#f6f5f2; --panel:#fff; --ink:#1d1d1b; --soft:#6a6a63; --line:#dcdad2; --accent:#1f6f5c; --accent-ink:#fff; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161715; --panel:#1f201d; --ink:#ecebe6; --soft:#9a9a92; --line:#34352f; --accent:#58c4a6; --accent-ink:#0d1f19; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, "Segoe UI", sans-serif; }
.app { display:grid; grid-template-columns:320px 1fr; min-height:100vh; }
nav { border-right:1px solid var(--line); padding:16px 0; max-height:100vh; overflow:auto; position:sticky; top:0; }
nav h1 { font-size:16px; margin:0 16px 4px; }
nav p { margin:0 16px 12px; color:var(--soft); font-size:13px; }
nav button.item { display:block; width:100%; text-align:left; background:none; border:0; border-left:3px solid transparent;
  padding:8px 16px; color:inherit; font:inherit; cursor:pointer; }
nav button.item:hover { background:var(--panel); }
nav button.item[aria-current="true"] { border-left-color:var(--accent); background:var(--panel); }
nav .meta { color:var(--soft); font-size:12px; }
nav .done .meta::after { content:" - reviewed"; color:var(--accent); }
main { padding:24px 28px 64px; max-width:1200px; }
h2 { margin:0 0 4px; font-size:22px; }
.note { color:var(--soft); margin:0 0 16px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(190px, 1fr)); gap:12px; }
.photo { position:relative; padding:0; border:3px solid var(--line); border-radius:6px; background:var(--panel);
  cursor:pointer; overflow:hidden; aspect-ratio:4/3; }
.photo img { width:100%; height:100%; object-fit:cover; display:block; }
.photo[aria-pressed="true"] { border-color:var(--accent); }
.photo[aria-pressed="true"]::after { content:"\\2713"; position:absolute; top:6px; left:6px; width:26px; height:26px;
  border-radius:50%; background:var(--accent); color:var(--accent-ink); font-weight:700; display:grid; place-items:center; }
.open { position:absolute; right:6px; bottom:6px; background:rgba(0,0,0,.65); color:#fff; padding:2px 8px; border-radius:4px;
  font-size:12px; text-decoration:none; }
.bar { display:flex; gap:10px; align-items:center; margin:20px 0 0; flex-wrap:wrap; }
button.act { font:inherit; padding:8px 16px; border-radius:6px; border:1px solid var(--line); background:var(--panel);
  color:inherit; cursor:pointer; }
button.primary { background:var(--accent); color:var(--accent-ink); border-color:var(--accent); }
:focus-visible { outline:3px solid var(--accent); outline-offset:2px; }
@media (max-width: 800px) { .app { grid-template-columns:1fr; } nav { position:static; max-height:240px; border-right:0;
  border-bottom:1px solid var(--line); } main { padding:16px; } }
</style></head><body>
<div class="app">
  <nav><h1>Label the queries</h1><p id="progress"></p><div id="list"></div></nav>
  <main>
    <h2 id="title"></h2><p class="note" id="note"></p>
    <p class="note">Tick the photos that show what the query describes. Photos ticked at the start come from the dataset
    labels: untick the wrong ones and tick the ones it missed. For a query that should find nothing, tick nothing.</p>
    <div class="grid" id="grid"></div>
    <div class="bar">
      <button class="act" id="prev">Previous</button>
      <button class="act primary" id="reviewed"></button>
      <button class="act" id="next">Next</button>
      <span style="flex:1"></span>
      <button class="act" id="export">Download labels.json</button>
    </div>
  </main>
</div>
<script>
const DATA = __DATA__;
const STORE = 'labeling-v1';
let saved = {};
try { saved = JSON.parse(localStorage.getItem(STORE) || '{}'); } catch (e) {}
saved.checked = saved.checked || {};
saved.reviewed = saved.reviewed || {};
let current = Math.max(0, DATA.findIndex(q => !saved.reviewed[q.id]));

const save = () => { try { localStorage.setItem(STORE, JSON.stringify(saved)); } catch (e) {} };
const ticked = q => {
  if (!saved.checked[q.id]) saved.checked[q.id] = q.candidates.filter(c => c.checked).map(c => c.key);
  return new Set(saved.checked[q.id]);
};

function renderList() {
  const list = document.getElementById('list');
  list.replaceChildren(...DATA.map((q, i) => {
    const b = document.createElement('button');
    b.className = 'item' + (saved.reviewed[q.id] ? ' done' : '');
    if (i === current) b.setAttribute('aria-current', 'true');
    const t = document.createElement('div'); t.textContent = q.id + '  ' + q.query;
    const m = document.createElement('div'); m.className = 'meta'; m.textContent = q.kind + ', ' + ticked(q).size + ' ticked';
    b.append(t, m);
    b.onclick = () => { current = i; render(); };
    return b;
  }));
  const done = DATA.filter(q => saved.reviewed[q.id]).length;
  document.getElementById('progress').textContent = done + ' of ' + DATA.length + ' queries reviewed';
}

function render() {
  const q = DATA[current], set = ticked(q);
  document.getElementById('title').textContent = q.id + '  "' + q.query + '"';
  document.getElementById('note').textContent = q.kind + ' query, ' + q.note + ', ' + q.dataset_relevant + ' photos match in the dataset';
  document.getElementById('grid').replaceChildren(...q.candidates.map(c => {
    const b = document.createElement('button');
    b.className = 'photo'; b.setAttribute('aria-pressed', set.has(c.key));
    const img = document.createElement('img'); img.src = c.url; img.loading = 'lazy'; img.alt = 'Candidate photo';
    const a = document.createElement('a'); a.className = 'open'; a.href = c.url; a.target = '_blank'; a.rel = 'noopener'; a.textContent = 'open';
    a.onclick = e => e.stopPropagation();
    b.append(img, a);
    b.onclick = () => {
      set.has(c.key) ? set.delete(c.key) : set.add(c.key);
      saved.checked[q.id] = [...set]; save();
      b.setAttribute('aria-pressed', set.has(c.key)); renderList();
    };
    return b;
  }));
  const r = document.getElementById('reviewed');
  r.textContent = saved.reviewed[q.id] ? 'Reviewed (click to undo)' : 'Mark as reviewed';
  renderList();
}

document.getElementById('reviewed').onclick = () => {
  const q = DATA[current];
  saved.reviewed[q.id] = !saved.reviewed[q.id]; save();
  if (saved.reviewed[q.id] && current < DATA.length - 1) current++;
  render();
};
document.getElementById('prev').onclick = () => { current = Math.max(0, current - 1); render(); };
document.getElementById('next').onclick = () => { current = Math.min(DATA.length - 1, current + 1); render(); };
document.getElementById('export').onclick = () => {
  const out = DATA.map(q => ({ id: q.id, query: q.query, kind: q.kind, note: q.note, reviewed: !!saved.reviewed[q.id],
    judged: q.candidates.map(c => c.key), relevant: [...ticked(q)], dataset_relevant: q.dataset_relevant }));
  const url = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: 'application/json' }));
  const a = document.createElement('a'); a.href = url; a.download = 'labels.json'; a.click(); URL.revokeObjectURL(url);
};
render();
</script></body></html>
"""


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, default=here / "queries.json")
    parser.add_argument("--out", type=Path, default=here / "labeling.html")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config.require("BUCKET_NAME", "VECTOR_BUCKET", "VECTOR_INDEX")

    # A link signed for the wrong region is rejected by S3, so sign for the region the bucket really lives in.
    region = boto3.client("s3").head_bucket(Bucket=config.BUCKET_NAME)["ResponseMetadata"]["HTTPHeaders"]["x-amz-bucket-region"]
    s3 = boto3.client("s3", region_name=region,
                      config=Config(signature_version="s3v4", retries={"mode": "standard", "max_attempts": 10}))
    items = []
    for number, q in enumerate(json.loads(args.queries.read_text(encoding="utf-8"))):
        found = vector_store.query(clip_encoder.embed_text(q["query"]), POOL)
        rank_of = {r["image"]: rank for rank, r in enumerate(found, 1)}
        keys = list(rank_of)
        if len(q["relevant"]) <= SHOW_ALL_UP_TO:
            keys += [k for k in q["relevant"] if k not in rank_of]
        random.Random(args.seed + number).shuffle(keys)    # hide the rank of the index from the person who labels
        relevant = set(q["relevant"])
        items.append({
            "id": q["id"], "kind": q["kind"], "query": q["query"], "note": q["note"], "dataset_relevant": len(relevant),
            "candidates": [{"key": k, "checked": k in relevant, "url": s3.generate_presigned_url(
                "get_object", Params={"Bucket": config.BUCKET_NAME, "Key": k}, ExpiresIn=URL_TTL)} for k in keys],
        })
        print(f"{q['id']} {q['kind']:<5} top1={found[0]['similarity']:.3f} in_top10={sum(k in relevant for k in rank_of)}"
              f"/{len(relevant)} {q['query']!r}")

    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    args.out.write_text(PAGE.replace("__DATA__", data), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
