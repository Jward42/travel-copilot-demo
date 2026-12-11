"""Refresh the bundled airport list from OurAirports data (public domain).

Download airports.csv and countries.csv from https://davidmegginson.github.io/ourairports-data/
into an empty folder, then:

    python3 -I scripts/build_airports.py <that folder> services/planner/data

Keeps airports with scheduled passenger service and an IATA code, their ISO 3166-2 region
(US-HI for Hawaii), and the countries they are in.
"""
import csv
import re
import sys
from pathlib import Path

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SIZES = {"large_airport": "large", "medium_airport": "medium", "small_airport": "small"}

rows = []
with open(raw / "airports.csv", newline="", encoding="utf-8") as f:
    for item in csv.DictReader(f):
        code = (item["iata_code"] or "").strip()
        if item["scheduled_service"] == "yes" and item["type"] in SIZES and re.fullmatch(r"[A-Z]{3}", code):
            rows.append([code, item["name"].strip(), (item["municipality"] or "").strip(), item["iso_country"],
                         SIZES[item["type"]], (item["iso_region"] or "").strip()])
rows.sort()
seen, unique = set(), []
for row in rows:  # a handful of codes appear twice; keep the larger airport
    if row[0] in seen:
        continue
    same = [r for r in rows if r[0] == row[0]]
    unique.append(min(same, key=lambda r: ["large", "medium", "small"].index(r[4])))
    seen.add(row[0])
countries_used = {row[3] for row in unique}
with open(out / "airports.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["iata", "name", "city", "country", "size", "region"])
    writer.writerows(unique)

with open(raw / "countries.csv", newline="", encoding="utf-8") as f:
    countries = [[item["code"], item["name"].strip(), (item["keywords"] or "").strip()]
                 for item in csv.DictReader(f) if item["code"] in countries_used]
with open(out / "countries.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["code", "name", "keywords"])
    writer.writerows(sorted(countries))
print(len(unique), "airports;", len(countries), "countries")
