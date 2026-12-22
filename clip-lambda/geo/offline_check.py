"""Measure how well an offline gazetteer (GeoNames cities1000, nearest city) reproduces the Location Service
answers stored in geo/dataset_places.json. Usage: python -I geo/offline_check.py <folder with cities1000.txt, admin1.txt>
Only reads local files, makes no AWS calls."""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

data = Path(sys.argv[1])
rows = [line.split("\t") for line in (data / "cities1000.txt").read_text(encoding="utf-8").splitlines()]
admin1 = {}
for line in (data / "admin1.txt").read_text(encoding="utf-8").splitlines():
    code, name, ascii_name, _ = line.split("\t")
    admin1[code] = ascii_name or name
lat = np.radians(np.array([float(r[4]) for r in rows]))
lon = np.radians(np.array([float(r[5]) for r in rows]))
names = [r[2] for r in rows]                       # ASCII name
country = [r[8] for r in rows]
region = [admin1.get(f"{r[8]}.{r[10]}", "") for r in rows]


def nearest(la, lo):
    la, lo = np.radians(la), np.radians(lo)
    a = np.sin((lat - la) / 2) ** 2 + np.cos(la) * np.cos(lat) * np.sin((lon - lo) / 2) ** 2
    i = int(np.argmin(a))
    return i, 6371 * 2 * np.arcsin(np.sqrt(a[i]))


def plain(s):
    return unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode().strip()


table = json.loads(Path(__file__).with_name("dataset_places.json").read_text(encoding="utf-8"))["landmarks"]
total = c_ok = r_ok = l_ok = r_have = l_have = 0
by_dist = {}
bad = []
for place in filter(None, table.values()):
    if place.get("source") != "wikidata" or not place.get("country"):
        continue
    i, km = nearest(place["lat"], place["lon"])
    total += 1
    ok = country[i] == place["country"]
    c_ok += ok
    bucket = "<5km" if km < 5 else "<20km" if km < 20 else "<50km" if km < 50 else ">=50km"
    hit = by_dist.setdefault(bucket, [0, 0])
    hit[0] += 1
    hit[1] += ok
    if not ok and len(bad) < 8:
        bad.append((place["place"], place["country"], country[i], round(km)))
    if place.get("region"):
        r_have += 1
        r_ok += plain(place["region"]) == plain(region[i])
    if place.get("locality"):
        l_have += 1
        l_ok += plain(place["locality"]) == plain(names[i])

print(f"landmarks with Wikidata coordinates: {total}")
print(f"country equal: {c_ok} ({c_ok / total:.1%})")
print(f"region name equal: {r_ok} of {r_have} ({r_ok / max(r_have, 1):.1%})")
print(f"locality name equal: {l_ok} of {l_have} ({l_ok / max(l_have, 1):.1%})")
for bucket, (n, ok) in sorted(by_dist.items()):
    print(f"  nearest city {bucket}: {n} landmarks, country right {ok / n:.1%}")
print("country mismatches (api place, api country, offline country, km):")
for row in bad:
    print("  ", ascii(row))
