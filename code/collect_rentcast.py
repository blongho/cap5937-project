"""
Step 1 (automated): collect Orange County, FL rental listings from the RentCast API and
organize them into data/listings.csv (training) or data/test.csv (fresh test batch).

    # put your free Developer plan key (app.rentcast.io) in data/rentcast/api_key.txt
    python code/collect_rentcast.py                  # training pull  -> data/listings.csv
    python code/collect_rentcast.py --test           # 1-2 days later -> data/test.csv
                                                     #   (only listings not in the training pull)
    python code/collect_rentcast.py --offline        # rebuild the CSV from saved JSON, no API calls

Every API response is saved untouched to data/rentcast/raw/ (your raw data for the "link to
data" deliverable), and every call is logged in data/rentcast/request_log.csv. The free plan
has 50 requests a month and RentCast bills overages automatically, so this script refuses to
go past RENTCAST_REQUEST_BUDGET calls in a calendar month. One call returns up to 500 listings.
Only one run may execute at a time (data/rentcast/run.lock), so the budget can't be spent twice.

Tunable values come from environment variables (see .env.example in the project folder).
"""
import calendar
import json
import os
import re
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

URL = "https://api.rentcast.io/v1/listings/rental/long-term"
REQUEST_BUDGET = int(os.environ.get("RENTCAST_REQUEST_BUDGET", 40))   # free plan: 50 per billing period
# Day of the month RentCast's billing period starts (UTC); see the plan's billing emails.
BILLING_DAY = int(os.environ.get("RENTCAST_BILLING_DAY", 8))
PAGE = int(os.environ.get("RENTCAST_PAGE_SIZE", 500))                 # API maximum is 500
RADIUS_MI = float(os.environ.get("RENTCAST_RADIUS_MI", 25))           # covers Orange County
MAX_CALLS_TRAIN = int(os.environ.get("RENTCAST_MAX_CALLS_TRAIN", 25))
MAX_CALLS_TEST = int(os.environ.get("RENTCAST_MAX_CALLS_TEST", 3))
# days since first listed, "N" or "min:max"; "1:4" = new since the Dec 7 training pull; "0" = off
TEST_DAYS_OLD = os.environ.get("RENTCAST_TEST_DAYS_OLD", "1:4").strip()
TEST_DAYS_OLD = "" if TEST_DAYS_OLD in ("", "0") else TEST_DAYS_OLD
TIMEOUT_S = float(os.environ.get("RENTCAST_TIMEOUT_S", 40))
MIN_YEAR_BUILT = 1850                # earlier values are data-entry errors (e.g. 1111)
CENTER = (28.5383, -81.3792)         # downtown Orlando
COUNTY = "Orange"
DATA = Path("data")
RAW = DATA / "rentcast" / "raw"
LOG = DATA / "rentcast" / "request_log.csv"
TYPES = {"Single Family": "house", "Condo": "condo", "Townhouse": "townhouse",
         "Apartment": "apartment", "Multi-Family": "apartment"}   # Manufactured is dropped
SUFFIX = {"street": "st", "avenue": "ave", "boulevard": "blvd", "drive": "dr", "road": "rd",
          "lane": "ln", "circle": "cir", "court": "ct", "place": "pl", "parkway": "pkwy",
          "trail": "trl", "terrace": "ter"}


# ---------------------------------------------------------------- API calls with a hard budget
def period_start(now=None):
    """Start (UTC) of the RentCast billing period containing now: the latest BILLING_DAY."""
    now = now or datetime.now(timezone.utc)
    y, m = now.year, now.month
    if now.day < BILLING_DAY:
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return datetime(y, m, min(BILLING_DAY, calendar.monthrange(y, m)[1]), tzinfo=timezone.utc)


def _as_utc(stamp):
    t = datetime.fromisoformat(str(stamp).strip())
    return (t if t.tzinfo else t.astimezone()).astimezone(timezone.utc)   # old rows: local time


def _calls_since_start(lines):
    start = period_start()
    n = 0
    for line in lines:
        stamp = line.split(",", 1)[0]
        try:
            n += _as_utc(stamp) >= start
        except ValueError:          # header or a malformed row
            continue
    return n


def calls_this_period():
    if not LOG.exists():
        return 0
    with LOG.open() as f:
        return _calls_since_start(f)


def request_page(params, key):
    """Both collection commands share one local request budget per RentCast billing period."""
    import fcntl
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a+") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        if _calls_since_start(log) >= REQUEST_BUDGET:
            raise ValueError(f"Request budget reached: {REQUEST_BUDGET} calls since "
                             f"{period_start():%Y-%m-%d}, the start of this RentCast billing period.")
        log.seek(0, 2)
        if log.tell() == 0:
            log.write("time,offset,status,rows\n")
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        status, rows = "request failed", 0
        try:
            response = requests.get(URL, params=params,
                                    headers={"X-Api-Key": key, "Accept": "application/json"},
                                    timeout=(8, TIMEOUT_S), allow_redirects=False)
            status = response.status_code
            if status != 200:
                raise ValueError(f"RentCast HTTP {status}: {response.text[:300]!r}. "
                                 "Check the API key or quota before retrying.")
            records = response.json()
            if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
                raise ValueError("Unexpected RentCast response format")
            rows = len(records)
            return response
        finally:
            log.write(f"{timestamp},{params['offset']},{status},{rows}\n")


def fetch_all(tag, max_calls, days_old=0):
    keyfile = DATA / "rentcast" / "api_key.txt"
    key = os.environ.get("RENTCAST_API_KEY") or (keyfile.read_text().strip() if keyfile.exists() else "")
    if not key:
        sys.exit(f"Put your RentCast API key in {keyfile} (or set RENTCAST_API_KEY). "
                 "Free Developer plan key from app.rentcast.io. Don't share or upload that file.")
    RAW.mkdir(parents=True, exist_ok=True)
    offset, total, files = 0, None, []
    while total is None or offset < total:
        used = calls_this_period()
        if used >= REQUEST_BUDGET or len(files) >= max_calls:
            print(f"stopping: {used} calls used since {period_start():%Y-%m-%d} (budget {REQUEST_BUDGET}), "
                  f"{len(files)} this run (max {max_calls})")
            break
        params = {"latitude": CENTER[0], "longitude": CENTER[1], "radius": RADIUS_MI,
                  "status": "Active", "limit": PAGE, "offset": offset, "includeTotalCount": "true"}
        if days_old:
            params["daysOld"] = days_old     # only listings first listed in the last N days
        r = request_page(params, key)
        rows = len(r.json())
        total = int(r.headers.get("X-Total-Count", 0)) or (offset + rows + (PAGE if rows == PAGE else 0))
        out = RAW / f"{tag}_{date.today()}_offset{offset:05d}.json"
        out.write_text(r.text)
        files.append(out)
        print(f"  offset {offset}: {rows} listings (total available {total}) -> {out.name}")
        if rows < PAGE:
            break
        offset += PAGE
        time.sleep(1)
    return files


# ---------------------------------------------------------------- organize into listings rows
def norm_address(a):
    a = str(a or "").lower()
    a = re.split(r",|\s(?:unit|apt|apartment|ste|suite|bldg|#)\b|#", a)[0]
    return " ".join(SUFFIX.get(w, w) for w in re.sub(r"[^a-z0-9 ]", " ", a).split())


def to_rows(files):
    rows = []
    for f in files:
        collected = re.search(r"\d{4}-\d{2}-\d{2}", f.name).group(0)
        for x in json.loads(f.read_text()):
            rows.append({
                "listing_id": f"rentcast_{x.get('id')}", "source": "rentcast", "url": "",
                "collected": collected, "address": x.get("addressLine1"), "unit": x.get("addressLine2"),
                "city": x.get("city"), "zip": str(x.get("zipCode") or "")[:5], "county": x.get("county"),
                "lat": x.get("latitude"), "lon": x.get("longitude"),
                "rent": x.get("price"), "beds": x.get("bedrooms"), "baths": x.get("bathrooms"),
                "sqft": x.get("squareFootage"), "lot_size": x.get("lotSize"),
                "year_built": x.get("yearBuilt"), "rc_type": x.get("propertyType"),
                "property_type": TYPES.get(x.get("propertyType")),
                "listed_date": (x.get("listedDate") or "")[:10], "days_on_market": x.get("daysOnMarket"),
                "fees_shown": 0, "monthly_fees": None,
            })
    return pd.DataFrame(rows)


def clean(df):
    """Mark every row that should not be used, with the reason (kept in the file for the report)."""
    df["exclude_reason"] = ""
    def mark(mask, why):
        df.loc[mask & df.exclude_reason.eq(""), "exclude_reason"] = why
    mark(df.county.ne(COUNTY), "outside Orange County")
    mark(df.property_type.isna(), f"property type not used ({'/'.join(['Manufactured', 'unknown'])})")
    mark(df.rent.isna() | (df.rent < 400) | (df.rent > 10000), "rent missing or outside $400-$10,000")
    mark(df.beds.isna() | (df.beds > 6) | (df.baths > 6), "beds/baths missing or over 6")
    mark((df.sqft < 150) | (df.sqft > 6000), "sqft outside 150-6,000")
    ppsf = df.rent / df.sqft
    mark((ppsf < 0.4) | (ppsf > 6), "rent per sqft implausible (likely a room or typo)")
    df.loc[df.year_built < MIN_YEAR_BUILT, "year_built"] = None   # unknown, not excluded
    df["group"] = df.address.map(norm_address) + " " + df.zip
    # the same unit listed more than once (relisted, or two agents): keep the newest
    df = df.sort_values("listed_date", ascending=False)
    key = [df.group, df.unit.fillna(""), df.beds, df.baths.fillna(-1), df.sqft.fillna(-1)]
    dup = pd.Series(list(zip(*key)), index=df.index).duplicated() & df.exclude_reason.eq("")
    df.loc[dup, "exclude_reason"] = "duplicate listing"
    return df.sort_index()


def counts(s):
    return "\n".join(f"- {k}: {n}" for k, n in s.value_counts().items()) or "- none"


def write_log(df, out, path):
    keep = df[df.exclude_reason.eq("")]
    lines = [f"# Collection log: {out}", "",
             f"- source: RentCast API, active long-term rental listings within {RADIUS_MI} mi of "
             f"downtown Orlando, kept if in {COUNTY} County",
             f"- pulled on: {', '.join(sorted(df.collected.unique()))}",
             f"- listings returned: {len(df)}",
             f"- usable rows: {len(keep)} from {keep.group.nunique()} properties in {keep.zip.nunique()} ZIPs",
             "", "## Excluded by reason", counts(df[df.exclude_reason.ne("")].exclude_reason),
             "", "## Usable rows by property type", counts(keep.property_type),
             "", "## Usable rows by city", counts(keep.city),
             "", "## Rent", keep.rent.describe().round(0).to_string(),
             "", "## Missing values in usable rows",
             keep[["sqft", "baths", "year_built", "lot_size", "lat"]].isna().mean().map("{:.0%}".format).to_string()]
    path.write_text("\n".join(lines))
    print("\n".join(lines[:7]))


def run_lock():
    """Hold an exclusive lock for the whole run; a second concurrent run exits at once."""
    import fcntl
    path = DATA / "rentcast" / "run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another collect_rentcast.py run is in progress; wait for it to finish")
    return handle


def main():
    test = "--test" in sys.argv
    tag, out = ("test", DATA / "test.csv") if test else ("train", DATA / "listings.csv")
    if "--offline" in sys.argv:
        files = sorted(RAW.glob(f"{tag}_*.json"))
    else:
        lock = run_lock()  # noqa: F841 (held until the process exits)
        files = fetch_all(tag, MAX_CALLS_TEST if test else MAX_CALLS_TRAIN,
                          TEST_DAYS_OLD if test else 0)
    if not files:
        sys.exit(f"no {tag} JSON files in {RAW}")
    df = clean(to_rows(files))
    if test:
        train = pd.read_csv(DATA / "listings.csv", dtype={"zip": str, "listing_id": str})
        old = df.listing_id.isin(set(train.listing_id)) | df.group.isin(set(train.group))
        df.loc[old & df.exclude_reason.eq(""), "exclude_reason"] = "already in training pull"
    df.to_csv(out, index=False)
    write_log(df, out, DATA / f"collection_log{'_test' if test else ''}.md")
    print(f"saved {out} (usable rows have an empty exclude_reason); summary in data/collection_log*.md")


if __name__ == "__main__":
    main()
