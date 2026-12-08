"""
Step 2a: official crime rates for every police agency in Orange County, FL.

    python code/crime_official.py

Source: FBI Crime Data Explorer (cde.ucr.cjis.gov), the public summarized-offense service the
CDE website itself uses: monthly violent (V) and property (P) offense counts and the agency's
covered population. Raw responses are cached in data/external/crime_official/raw/.

Florida's switch to incident-based reporting (FIBRS) left gaps in FBI data from 2021 on
(Orlando PD has no FBI counts after 2022, Ocoee/Winter Garden/Windermere/Belle Isle none
after 2020). So every agency uses the same year: the latest year in which all of them
reported 12 months, or CRIME_YEAR if set.

Writes data/external/crime_by_agency.csv and, for data/listings.csv, data/external/listing_agency.csv.
"""
import collections
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from enrich import EXT, HEADERS, assign_agency  # noqa: E402

RAW = EXT / "crime_official" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
CDE = "https://cde.ucr.cjis.gov/LATEST/summarized/agency/{ori}/{off}"
FIRST_YEAR = int(os.getenv("CRIME_FIRST_YEAR", "2018"))   # earliest year downloaded
LAST_YEAR = int(os.getenv("CRIME_LAST_YEAR", "2025"))     # latest year downloaded
CRIME_YEAR = os.getenv("CRIME_YEAR")                       # unset: latest year all agencies report
REQUEST_PAUSE_S = float(os.getenv("CDE_REQUEST_PAUSE_S", "1.0"))
TIMEOUT_S = float(os.getenv("CDE_TIMEOUT_S", "60"))

# Every municipal police department in Orange County plus the sheriff (FBI ORI codes).
AGENCIES = {
    "FL0480000": "Orange County Sheriff's Office",
    "FL0480100": "Apopka Police Department",
    "FL0480200": "Maitland Police Department",
    "FL0480300": "Ocoee Police Department",
    "FL0480400": "Orlando Police Department",
    "FL0480500": "Winter Garden Police Department",
    "FL0480600": "Winter Park Police Department",
    "FL0480700": "Eatonville Police Department",
    "FL0480800": "Oakland Police Department",
    "FL0480900": "Windermere Police Department",
    "FL0481000": "Edgewood Police Department",
    "FL0489300": "Belle Isle Police Department",
}


def fetch(ori, off):
    path = RAW / f"cde_{ori}_{off}_{FIRST_YEAR}_{LAST_YEAR}.json"
    url = CDE.format(ori=ori, off=off)
    params = {"from": f"01-{FIRST_YEAR}", "to": f"12-{LAST_YEAR}", "type": "counts"}
    if not path.exists():
        r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT_S)
        r.raise_for_status()
        path.write_text(r.text)
        time.sleep(REQUEST_PAUSE_S)
    d = json.loads(path.read_text())
    counts = next(v for k, v in d["offenses"]["actuals"].items()
                  if k.endswith(" Offenses") and not k.startswith(("Florida", "United States")))
    pop = next(v for k, v in d["populations"]["population"].items()
               if k not in ("Florida", "United States"))
    total, months = collections.Counter(), collections.Counter()
    for month, n in counts.items():
        if n is not None:
            total[int(month[-4:])] += n
            months[int(month[-4:])] += 1
    pops = {int(k[-4:]): v for k, v in pop.items() if k.startswith("01-")}
    return total, months, pops, f"{url}?from={params['from']}&to={params['to']}&type=counts"


def main():
    rows = []
    for ori, name in AGENCIES.items():
        v, vm, pops, v_url = fetch(ori, "V")
        p, pm, _, p_url = fetch(ori, "P")
        for y in range(FIRST_YEAR, LAST_YEAR + 1):
            rows.append({"agency": name, "ori": ori, "year": y, "population": pops.get(y),
                         "violent": v.get(y), "property": p.get(y),
                         "complete": vm.get(y) == 12 and pm.get(y) == 12 and v.get(y, 0) + p.get(y, 0) > 0,
                         "source_url": f"{v_url} ; {p_url}"})
    allyears = pd.DataFrame(rows)
    allyears.to_csv(EXT / "crime_official" / "all_years.csv", index=False)
    full = allyears.groupby("year").complete.all()
    year = int(CRIME_YEAR) if CRIME_YEAR else int(full[full].index.max())
    print("years where every agency reported 12 months:", list(full[full].index), "-> using", year)

    t = allyears[allyears.year == year].drop(columns="complete").copy()
    t["violent_per_1000"] = (t.violent / t.population * 1000).round(2)
    t["property_per_1000"] = (t.property / t.population * 1000).round(2)
    t = t[["agency", "ori", "year", "population", "violent", "property",
           "violent_per_1000", "property_per_1000", "source_url"]]
    t.to_csv(EXT / "crime_by_agency.csv", index=False)
    print(t.drop(columns="source_url").to_string(index=False))

    listings = pd.read_csv("data/listings.csv", dtype={"zip": str})
    listings = listings[listings.lat.notna()]
    listings["agency"] = assign_agency(listings.lat, listings.lon)
    listings[["listing_id", "agency"]].to_csv(EXT / "listing_agency.csv", index=False)
    print(listings.agency.value_counts().to_string())


if __name__ == "__main__":
    main()
