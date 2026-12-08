"""
Data engineering step: clean the collected listings before enrichment and modeling.

    python code/clean_listings.py            # data/listings.csv -> data/listings_clean.csv
    python code/clean_listings.py --test     # data/test.csv     -> data/test_clean.csv
                                             #   (uses the thresholds learned from training)

Runs after collect_rentcast.py (which already dropped out-of-county, missing/impossible
values and duplicates) and before enrich.py. Rows are never deleted: each removed row gets
its rule in `exclude_reason`, so every removal can be counted and audited.

Rules (applied in this order, only to rows still usable):
  C1 stale listing       listed more than STALE_DAYS days before the pull date. Very old
                         active ads tend to carry outdated or placeholder asking rents.
  C2 luxury out of scope rent >= RENT_CAP. A handful of estate homes and placeholder prices
                         ($9,990, $10,000) that the model cannot learn from.
  C3 price/size outlier  log(rent per sqft) more than MAD_K robust standard deviations
                         (1.4826 x MAD) from the median of its property type. Catches
                         per-room prices, typos in rent or sqft. Median/MAD come from the
                         training data and are reused unchanged for the test pull.
  C4 too small per bed   sqft / max(beds, 1) < MIN_SQFT_PER_BED (data-entry errors).

Writes data/cleaning_report[_test].md (rules, counts per rule, before/after statistics) and
data/cleaning_params.json (thresholds, saved on the training run).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STALE_DAYS = 365
RENT_CAP = 8000
MAD_K = 3.5
MIN_SQFT_PER_BED = 150
DATA = Path("data")
PARAMS = DATA / "cleaning_params.json"


def stats(d):
    s = {"rows": len(d), "properties": d.group.nunique(), "ZIPs": d.zip.nunique()}
    q = d.rent.quantile([0, .05, .25, .5, .75, .95, 1]).round(0)
    s.update({f"rent p{int(k * 100)}": f"${v:,.0f}" for k, v in q.items()})
    s["median $/sqft"] = f"${(d.rent / d.sqft).median():.2f}"
    s["median listing age (days)"] = int(d.age.median())
    return s


def main(test=False):
    src, out = (DATA / "test.csv", DATA / "test_clean.csv") if test else (DATA / "listings.csv", DATA / "listings_clean.csv")
    df = pd.read_csv(src, dtype={"zip": str})
    df["exclude_reason"] = df.exclude_reason.fillna("")
    pulled = pd.to_datetime(df.collected, errors="coerce")
    df["age"] = (pulled - pd.to_datetime(df.listed_date, errors="coerce").dt.tz_localize(None)).dt.days
    lppsf = np.log(df.rent / df.sqft)

    if test:
        if not PARAMS.exists():
            sys.exit("run the training cleaning first (it saves data/cleaning_params.json)")
        p = json.loads(PARAMS.read_text())
    else:
        ok = df.exclude_reason.eq("")
        p = {"STALE_DAYS": STALE_DAYS, "RENT_CAP": RENT_CAP, "MAD_K": MAD_K,
             "MIN_SQFT_PER_BED": MIN_SQFT_PER_BED, "log_ppsf": {}}
        for t, g in lppsf[ok].groupby(df.property_type[ok]):
            g = g.dropna(); med = g.median()
            p["log_ppsf"][t] = {"median": med, "sd": 1.4826 * (g - med).abs().median()}
        PARAMS.write_text(json.dumps(p, indent=2))

    before = df[df.exclude_reason.eq("")]
    med = df.property_type.map({t: v["median"] for t, v in p["log_ppsf"].items()})
    sd = df.property_type.map({t: v["sd"] for t, v in p["log_ppsf"].items()})
    rules = [
        ("C1 stale listing", df.age > p["STALE_DAYS"]),
        ("C2 luxury out of scope", df.rent >= p["RENT_CAP"]),
        ("C3 price/size outlier", (lppsf - med).abs() > p["MAD_K"] * sd),
        ("C4 too small per bed", df.sqft / df.beds.clip(lower=1) < p["MIN_SQFT_PER_BED"]),
    ]
    removed = {}
    for name, mask in rules:
        hit = mask.fillna(False) & df.exclude_reason.eq("")
        df.loc[hit, "exclude_reason"] = name
        removed[name] = int(hit.sum())
    after = df[df.exclude_reason.eq("")]

    df.drop(columns="age").to_csv(out, index=False)
    table = pd.DataFrame({"before": stats(before), "after": stats(after)})
    lines = [f"# Data engineering step: cleaning ({src} -> {out})", "",
             "Applied after collection (county filter, impossible values, duplicates) and before "
             "enrichment. Rows are flagged in `exclude_reason`, never deleted.", "",
             "| rule | definition | rows removed |", "|---|---|---|",
             f"| C1 stale listing | listed > {p['STALE_DAYS']} days before the pull | {removed['C1 stale listing']} |",
             f"| C2 luxury out of scope | rent >= ${p['RENT_CAP']:,} | {removed['C2 luxury out of scope']} |",
             f"| C3 price/size outlier | log(rent/sqft) > {p['MAD_K']} robust SD from its property type's median | {removed['C3 price/size outlier']} |",
             f"| C4 too small per bed | sqft per bedroom < {p['MIN_SQFT_PER_BED']} | {removed['C4 too small per bed']} |",
             f"| **total** | | **{sum(removed.values())}** |", "",
             "Typical rent per sqft used by C3 (from the training pull): " + ", ".join(
                 f"{t} ${np.exp(v['median']):.2f} (kept ${np.exp(v['median'] - p['MAD_K'] * v['sd']):.2f}-"
                 f"${np.exp(v['median'] + p['MAD_K'] * v['sd']):.2f})" for t, v in p["log_ppsf"].items()), "",
             "## Before and after", "", "| | before | after |", "|---|---|---|",
             *[f"| {k} | {r.before} | {r.after} |" for k, r in table.iterrows()], "",
             "## Usable rows by property type", "", "| type | before | after |", "|---|---|---|",
             *[f"| {t} | {n} | {(after.property_type == t).sum()} |"
               for t, n in before.property_type.value_counts().items()]]
    rep = DATA / f"cleaning_report{'_test' if test else ''}.md"
    rep.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[4:11]))
    print(f"{len(before)} -> {len(after)} usable rows; saved {out} and {rep}")


if __name__ == "__main__":
    main(test="--test" in sys.argv)
