# Data collection and curation (Orlando rent predictor)

Fully automated: one script pulls live rental listings from the **RentCast API**, saves every
raw response, cleans the rows and writes the dataset. No saving pages, no scraping, no typing.

Run every command from the project folder (the one that holds `code/` and `data/`).

## 0. One-time setup (5 minutes)

1. Create a free account at https://app.rentcast.io and choose the **Developer (free) API plan**:
   50 requests a month, and one request returns up to 500 listings.
2. Copy your API key into `data/rentcast/api_key.txt`. Keep it out of the code and data you
   submit: delete that file, or leave it out, before you zip or upload the data folder.
3. `pip install -r code/requirements.txt`

RentCast bills automatically past 50 requests, so the script logs every call in
`data/rentcast/request_log.csv` and **stops at 40 calls per billing period** (`RENTCAST_REQUEST_BUDGET`;
the period starts on `RENTCAST_BILLING_DAY`, the 8th by default, in UTC). The log only sees calls made
from this computer: the monthly refresh on GitHub uses about 16 more.
Only one run can execute at a time. Every tunable value is an environment variable listed in
`.env.example` in the project folder.

## 1. Training pull (done Mon Dec 7, 23:58)

```bash
python code/collect_rentcast.py            # -> data/listings.csv + data/collection_log.md
```
It requests every **active long-term rental within 25 miles of downtown Orlando**, 500 at a
time (at most 25 calls), saves each response untouched to `data/rentcast/raw/`, and keeps
rows whose county is **Orange**.

The Dec 7 pull was exhaustive: 16 pages returned 7,573 listings, and the last page held only 73
(fewer than 500), so the API had no more active listings in the 25-mile radius.

Fields per listing: rent, beds, baths, sqft, property type, year built, lot size, ZIP,
latitude/longitude, listed date, days on market.

Cleaning (each dropped row keeps its reason in `exclude_reason`, so the report can count them):

| Rule | Why |
|---|---|
| county is not Orange | study area |
| Manufactured or unknown property type | not comparable |
| rent missing or outside $400-$10,000 | errors, rooms, luxury outliers |
| beds/baths missing or over 6; sqft outside 150-6,000 | errors |
| rent per sqft under $0.40 or over $6 | usually a room for rent or a typo |
| same address + unit + beds + baths + sqft listed twice | relisted unit, keep the newest |

It also adds `group` (one id per building), so cross-validation never scores a model on a
building it trained on.

## 1b. Data engineering: cleaning

```bash
python code/clean_listings.py              # data/listings.csv -> data/listings_clean.csv
```
A second cleaning pass, separate from the collection rules above, that removes rows that are
valid records but out of scope or implausible for modelling. Rows are flagged in
`exclude_reason`, never deleted.

| Rule | Definition |
|---|---|
| C1 stale | listed more than 365 days before the pull |
| C2 luxury out of scope | rent >= $8,000 |
| C3 price/size outlier | log(rent/sqft) more than 3.5 robust SD from its property type's median; thresholds learned on the training pull (`data/cleaning_params.json`) and reused for the test pull |
| C4 too small per bed | sqft per bedroom < 150 |

Training pull: 4,066 -> 3,543 usable rows. Counts per rule and before/after distributions:
[data/cleaning_report.md](../data/cleaning_report.md).

## 2. Add location and crime features

```bash
python code/enrich.py data/listings_clean.csv data/listings_enriched.csv
```
This step is automatic. It adds the distance to UCF, downtown and the nearest supermarket,
using supermarket locations from OpenStreetMap.

Crime comes from official FBI Crime Data Explorer counts per police agency
(`code/crime_official.py`, 2020, the latest year every Orange County agency reported). Each
listing takes the rates of the agency that polices its location, by Census TIGER place
boundaries; details in `data/external/crime_official/README.md`.

## 3. Test pull (done Thu Dec 10)

```bash
python code/collect_rentcast.py --test     # -> data/test.csv (only NEW listings and buildings)
python code/clean_listings.py --test       # -> data/test_clean.csv (training thresholds)
python code/enrich.py data/test_clean.csv data/test_enriched.csv
python code/model.py
```
The test pull asks RentCast only for recently listed rentals (`RENTCAST_TEST_DAYS_OLD`), so it
normally needs 1-2 calls. It keeps only listings that are new since the training pull. Any
listing or building already in the training data is removed. So the test set is collected later
and covers properties the model has never seen.

The Dec 10 pull used 2 calls and returned 832 listings: 384 outside Orange County, 347 already
in the training pull and 2 with bad beds/baths were dropped, leaving 99 rows from 99 properties
in 32 ZIPs. Cleaning with the training thresholds removed 1 more (rent >= $8,000), so the test
set has **98 rows**. Houses make up about 55% of it, against 37% of the training pull.

If fewer than about 80 usable test rows come back, use the most recently listed 20% of the
training pull as the test set instead, and say so in the report.

To rebuild the CSVs from the saved JSON without spending requests:
`python code/collect_rentcast.py --offline`, with or without `--test`.

## 4. What changes in the project

- **You gain:** thousands of listings instead of hundreds, a reproducible pipeline, and a
  raw-data archive for the "link to data" deliverable.
- **You lose:** the 13 amenities and the fees / total-monthly-cost target. RentCast doesn't
  provide them. `model.py` now detects which inputs exist and skips the amenity-premium and
  fee sections.
- **What the models compare:** baseline, ridge, random forest and gradient boosting, plus
  ablations on how much each input helps: unit only, + distances, + ZIP, + latitude/longitude,
  and + crime. Every comparison uses a paired Wilcoxon test with bootstrap CIs, on the test pull.

## 5. Report data section (numbers come from collection_log.md)

- **Collection:** active long-term rental listings in Orange County, FL. Retrieved by the author
  with a Python script from the RentCast listings API on Dec 7, 2026 (training) and Dec 10, 2026
  (test). Raw API responses are archived unchanged.
- **Self-collected, not a curated dataset:** live listing records that the author queried,
  filtered, cleaned and joined with OpenStreetMap and crime data. It isn't a benchmark or Kaggle
  dataset. If in doubt, confirm this with the instructor.
- **Unit of data:** one active listing, giving N usable rows from M buildings in K ZIPs. The
  exclusion table comes from the log.
- **Limitations:** these are asking rents, not signed leases. The data has no amenities and no
  fees. It covers only listings RentCast aggregates, as of early December 2026.
