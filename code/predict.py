"""
Estimate the monthly rent of one unit, or a CSV of units, with the saved model.

    python code/predict.py --address "1 N Orange Ave, Orlando, FL 32801" --beds 2 --baths 2 \
        --sqft 1000 --type apartment [--year-built 2005] [--asking-rent 1850] [--top 6] [--json]
    python code/predict.py --lat 28.54 --lon -81.38 [--zip 32801] --beds 2 --baths 1 --type condo
    python code/predict.py --csv units.csv [--out estimates.csv]

The location is looked up with the free US Census geocoder (no key); units outside Orange
County, FL are refused (exit code 2), since the model only saw Orange County listings. The
feature row is built with the same functions enrich.py uses (distances, nearest supermarket,
police agency and its FBI crime rates), so the model sees the inputs it was trained on.

A web app can import the two functions instead of running the CLI:
    sys.path.insert(0, "code"); from predict import predict_one, predict_many
"""
import argparse
import json
import os
import sys
import time
from datetime import date
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import comparables  # noqa: E402  (similar listings from the training data)
import enrich  # noqa: E402  (distances, supermarkets, agency + crime)
import intervals  # noqa: E402  (calibrated per-estimate ranges)
import rent_models  # noqa: E402,F401  (custom estimators the saved model may use)

ROOT = HERE.parent
MODEL_PATH = ROOT / "models/rent_model.joblib"
META_PATH = ROOT / "models/model_meta.json"
CENSUS = "https://geocoding.geo.census.gov/geocoder/geographies"
LAYERS = "Counties,Incorporated Places,2020 Census ZIP Code Tabulation Areas"
ORANGE_FL = ("12", "095")     # state and county FIPS of Orange County, FL
TYPES = ["apartment", "house", "condo", "townhouse"]

GEOCODE_TIMEOUT_S = float(os.getenv("PREDICT_GEOCODE_TIMEOUT_S", 30))
GEOCODE_PAUSE_S = float(os.getenv("PREDICT_GEOCODE_PAUSE_S", 1.0))
TOP_N = int(os.getenv("PREDICT_TOP_N", 6))
MAX_BEDS = int(os.getenv("PREDICT_MAX_BEDS", 6))
MAX_BATHS = float(os.getenv("PREDICT_MAX_BATHS", 6))
MIN_SQFT = float(os.getenv("PREDICT_MIN_SQFT", 150))
MAX_SQFT = float(os.getenv("PREDICT_MAX_SQFT", 6000))
RANGE_LEVEL = float(os.getenv("PREDICT_RANGE_LEVEL", 0.8))   # share of similar listings inside the range

LABELS = {"beds": "bedrooms", "baths": "bathrooms", "sqft": "living area (sq ft)",
          "sqft_missing": "sq ft not given", "year_built": "year built", "lot_size": "lot size (sq ft)",
          "dist_ucf_km": "distance to UCF", "dist_downtown_km": "distance to downtown Orlando",
          "dist_grocery_km": "distance to nearest supermarket", "lat": "latitude", "lon": "longitude",
          "violent_per_1000": "violent crime per 1,000 (police agency)",
          "property_per_1000": "property crime per 1,000 (police agency)", "zip": "ZIP code"}


KM_PER_MILE = 1.609344


def miles_km(km, digits=1):
    """A distance for people: miles first, km in brackets, e.g. '4.7 mi (7.6 km)'."""
    return f"{km / KM_PER_MILE:.{digits}f} mi ({km:.{digits}f} km)"


class InputError(ValueError):
    """Bad or out-of-scope input: shown to the user as is, exit code 2."""


@lru_cache(maxsize=1)
def load_model():
    meta = json.loads(META_PATH.read_text())
    return joblib.load(MODEL_PATH), meta


@lru_cache(maxsize=1)
def load_interval():
    """Range calibration for the saved model, or None if missing or made for another model."""
    try:
        cal = json.loads(intervals.INTERVAL_PATH.read_text())
    except (OSError, ValueError):
        return None
    return cal if cal.get("model_sha256") == intervals.file_sha256(MODEL_PATH) else None


def rent_range(X, est, meta):
    """(low, high, how) for one row: calibrated if possible, else +/- the CV error."""
    cal = load_interval()
    model, _ = load_model()
    if cal:
        try:
            lo, hi = intervals.interval(model, X, cal, RANGE_LEVEL)
            return float(lo[0]), float(hi[0]), "calibrated"
        except (AttributeError, KeyError, ValueError):   # not a random forest
            pass
    return est - meta["cv_mae"], est + meta["cv_mae"], "cv_mae"


# ---------- location ----------

def _census(endpoint, params):
    params = {**params, "benchmark": "Public_AR_Current", "vintage": "Current_Current",
              "layers": LAYERS, "format": "json"}
    try:
        r = requests.get(f"{CENSUS}/{endpoint}", params=params, headers=enrich.HEADERS,
                         timeout=GEOCODE_TIMEOUT_S)
        r.raise_for_status()
        return r.json()["result"]
    except (requests.RequestException, ValueError, KeyError) as e:
        raise InputError(f"Census geocoder unavailable ({e.__class__.__name__}); try again or use --lat/--lon") from e


def _check_county(geo, where):
    c = (geo.get("Counties") or [{}])[0]
    if (c.get("STATE"), c.get("COUNTY")) != ORANGE_FL:
        name = c.get("NAME", "no county found")
        raise InputError(f"{where} is in {name}, not Orange County, FL. "
                         "The model was trained only on Orange County listings.")
    place = (geo.get("Incorporated Places") or [{}])[0].get("BASENAME")
    zcta = (geo.get("2020 Census ZIP Code Tabulation Areas") or [{}])[0].get("ZCTA5")
    return place, zcta


def locate(address=None, lat=None, lon=None, zip_code=None):
    """Return lat, lon, zip, city and the matched address; raise InputError outside Orange County."""
    if address:
        matches = _census("onelineaddress", {"address": address})["addressMatches"]
        if not matches:
            raise InputError(f"Census geocoder found no match for '{address}'. Check the spelling, "
                             "add the ZIP, or pass --lat/--lon.")
        m = matches[0]
        place, _ = _check_county(m["geographies"], m["matchedAddress"])
        zip_found = m["addressComponents"].get("zip")
        typed = "".join(ch for ch in address.split(",")[-1] if ch.isdigit())[:5]
        if len(typed) == 5 and zip_found and typed != zip_found:
            raise InputError(f"'{address}' was matched to '{m['matchedAddress']}' (ZIP {zip_found}, not "
                             f"{typed}), probably the wrong street. Check the address or pass --lat/--lon.")
        return {"lat": m["coordinates"]["y"], "lon": m["coordinates"]["x"], "zip": zip_found,
                "city": place or m["addressComponents"].get("city", "").title(),
                "matched_address": m["matchedAddress"]}
    if lat is None or lon is None:
        raise InputError("give an address, or both --lat and --lon")
    geo = _census("coordinates", {"x": lon, "y": lat})["geographies"]
    place, zcta = _check_county(geo, f"({lat}, {lon})")
    zip_code = zip_code or zcta
    if not zip_code:
        raise InputError("could not find the ZIP for these coordinates; pass --zip")
    return {"lat": float(lat), "lon": float(lon), "zip": str(zip_code),
            "city": place or "unincorporated Orange County", "matched_address": None}


# ---------- input checks ----------

def _num(unit, key, cast=float):
    v = unit.get(key)
    if v is None or (isinstance(v, float) and np.isnan(v)) or v == "":
        return None
    try:
        return cast(float(v)) if cast is int else cast(v)
    except (TypeError, ValueError):
        raise InputError(f"{key} must be a number, got '{v}'") from None


def validate(unit):
    """Clean one unit dict; raise InputError with a clear message on bad values."""
    t = str(unit.get("type") or unit.get("property_type") or "").strip().lower()
    if t not in TYPES:
        raise InputError(f"type must be one of {', '.join(TYPES)}, got '{t or 'nothing'}'")
    beds, baths = _num(unit, "beds"), _num(unit, "baths")
    sqft, year = _num(unit, "sqft"), _num(unit, "year_built")
    lot, asking = _num(unit, "lot_size"), _num(unit, "asking_rent")
    if beds is None or not (0 <= beds <= MAX_BEDS) or beds != int(beds):
        raise InputError(f"beds must be a whole number from 0 to {MAX_BEDS} (0 = studio), got {beds}")
    if baths is None or not (1 <= baths <= MAX_BATHS) or (baths * 2) != int(baths * 2):
        raise InputError(f"baths must be from 1 to {MAX_BATHS:g} in steps of 0.5, got {baths}")
    if sqft is not None and not (MIN_SQFT <= sqft <= MAX_SQFT):
        raise InputError(f"sqft must be from {MIN_SQFT:g} to {MAX_SQFT:g}, got {sqft:g}")
    if year is not None and not (1850 <= year <= date.today().year + 1):
        raise InputError(f"year_built must be from 1850 to {date.today().year + 1}, got {year:g}")
    if lot is not None and lot <= 0:
        raise InputError(f"lot_size must be positive, got {lot:g}")
    if asking is not None and asking <= 0:
        raise InputError(f"asking_rent must be positive, got {asking:g}")
    lat, lon = _num(unit, "lat"), _num(unit, "lon")
    address = unit.get("address")
    address = None if address is None or pd.isna(address) else (str(address).strip() or None)
    if not address and (lat is None or lon is None):
        raise InputError("each unit needs an address, or both lat and lon")
    z = unit.get("zip")
    z = None if z is None or (isinstance(z, float) and np.isnan(z)) or z == "" else str(z).split(".")[0].zfill(5)
    return {"address": address, "lat": lat, "lon": lon, "zip": z, "type": t, "beds": int(beds),
            "baths": baths, "sqft": sqft, "year_built": year, "lot_size": lot, "asking_rent": asking}


# ---------- prediction ----------

def feature_row(u, loc):
    """One-row DataFrame with exactly the columns the saved model expects."""
    _, meta = load_model()
    row = pd.DataFrame([{"beds": u["beds"], "baths": u["baths"], "sqft": u["sqft"],
                         "sqft_missing": int(u["sqft"] is None), "year_built": u["year_built"],
                         "lot_size": u["lot_size"], "lat": loc["lat"], "lon": loc["lon"],
                         "property_type": u["type"], "zip": loc["zip"]}])
    row = row.astype({c: float for c in ["sqft", "year_built", "lot_size"]})
    row = enrich.location_features(row, verbose=False)
    return row, row[meta["features"]]


def _readable(name, value, row):
    if name.startswith("property_type_"):
        t = name.removeprefix("property_type_")
        return f"type is {'' if value == 1 else 'not '}{t}"
    if name == "zip":
        return f"ZIP code {row.zip.iloc[0]}"
    label = LABELS.get(name, name)
    if name == "sqft_missing":
        return label if value == 1 else "sq ft given"
    shown = row[name].iloc[0] if name in row else value
    if pd.isna(shown):
        return f"{label} = not given (training median used)"
    if name == "year_built":
        return f"{label} = {shown:.0f}"
    if name.startswith("dist_") and name.endswith("_km"):
        return f"{label} = {miles_km(float(shown), 2 if name == 'dist_grocery_km' else 1)}"
    return f"{label} = {shown:,.1f}" if isinstance(shown, float) and shown % 1 else f"{label} = {shown:,.0f}"


def contributions(X, row, estimate, top):
    """SHAP on the fitted tree model, converted to approximate dollars of this estimate."""
    model, _ = load_model()
    try:
        import shap
        pipe = model.regressor_                     # TransformedTargetRegressor -> Pipeline(prep, reg)
        prep, reg = pipe.named_steps["prep"], pipe.named_steps["reg"]
        names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
        Xt = prep.transform(X)
        exp = shap.TreeExplainer(reg)
        sv = exp.shap_values(Xt, check_additivity=False)[0]
        base = float(np.ravel(exp.expected_value)[0])
    except Exception as e:                           # not a tree model, or shap missing
        return None, f"contributions skipped ({e.__class__.__name__}: {e})"
    # log-rent model: the estimate is exp(base + sum of SHAP values), so dropping feature i's
    # effect would multiply it by exp(-s_i); its dollar effect is about estimate * (1 - exp(-s_i)).
    items = [{"feature": _readable(n, v, row), "dollars": round(float(estimate * (1 - np.exp(-s))))}
             for n, v, s in zip(names, Xt[0], sv)]
    items.sort(key=lambda d: -abs(d["dollars"]))
    return {"baseline_rent": round(float(np.exp(base))), "top": items[:top]}, None


def _round5(x):
    return int(5 * round(x / 5))


def predict_one(unit, top=TOP_N, explain=True):
    """Estimate rent for one unit dict (address or lat/lon, beds, baths, type, optional sqft,
    year_built, lot_size, asking_rent, zip). Returns a dict; raises InputError on bad input."""
    u = validate(unit)
    loc = locate(u["address"], u["lat"], u["lon"], u["zip"])
    model, meta = load_model()
    row, X = feature_row(u, loc)
    est = float(model.predict(X)[0])
    lo, hi, how = rent_range(X, est, meta)
    r = row.iloc[0]
    out = {"input": {k: v for k, v in u.items() if v is not None},
           "location": {**loc, "police_agency": r.agency,
                        "violent_per_1000": float(r.violent_per_1000),
                        "property_per_1000": float(r.property_per_1000),
                        "dist_ucf_km": round(float(r.dist_ucf_km), 1),
                        "dist_downtown_km": round(float(r.dist_downtown_km), 1),
                        "dist_grocery_km": round(float(r.dist_grocery_km), 2)},
           "estimate": _round5(est),
           "range": {"low": _round5(lo), "high": _round5(hi), "method": how,
                     "level": RANGE_LEVEL if how == "calibrated" else None},
           "typical_error": {"mae": round(meta["cv_mae"]), "within_10pct": meta["cv_within_10pct"]},
           "model": meta["model"], "trained_on": meta["trained_on"],
           "data_as_of": meta.get("data_as_of") or comparables.data_as_of()}
    if u["asking_rent"] is not None:
        diff = u["asking_rent"] - est
        label = ("well above estimate" if u["asking_rent"] > hi else
                 "well below estimate" if u["asking_rent"] < lo else "in line with estimate")
        out["asking"] = {"asking_rent": u["asking_rent"], "difference": round(diff),
                         "difference_pct": round(100 * diff / est, 1), "label": label}
    comps = comparables.find(u, loc)
    if comps is not None:
        out["comparables"] = comps
    if explain and top > 0:
        out["contributions"], note = contributions(X, row, est, top)
        if note:
            out["contributions_note"] = note
    return out


def predict_many(df, pause=GEOCODE_PAUSE_S):
    """Estimate each row of a DataFrame. Bad rows get an 'error' and no estimate."""
    rows = []
    for i, rec in enumerate(df.to_dict("records")):
        if i:
            time.sleep(pause)                        # one Census request per row, politely spaced
        try:
            p = predict_one(rec, explain=False)
            loc = p["location"]
            rows.append({"lat_used": loc["lat"], "lon_used": loc["lon"], "zip_used": loc["zip"],
                         "city_found": loc["city"], "matched_address": loc["matched_address"],
                         "police_agency": loc["police_agency"], "estimated_rent": p["estimate"],
                         "range_low": p["range"]["low"], "range_high": p["range"]["high"],
                         **({"difference": p["asking"]["difference"],
                             "difference_pct": p["asking"]["difference_pct"],
                             "asking_label": p["asking"]["label"]} if "asking" in p else {}),
                         "error": None})
        except InputError as e:
            rows.append({"estimated_rent": None, "error": str(e)})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# ---------- command line ----------

def show(p):
    u, loc, a = p["input"], p["location"], p.get("asking")
    print(f"Unit: {u['beds']} bd / {u['baths']:g} ba {u['type']}"
          + (f", {u['sqft']:,.0f} sq ft" if "sqft" in u else ", sq ft not given")
          + (f", built {u['year_built']:.0f}" if "year_built" in u else ""))
    if loc["matched_address"]:
        print(f"Matched address: {loc['matched_address']}")
    print(f"Location: {loc['lat']:.5f}, {loc['lon']:.5f} | ZIP {loc['zip']} | {loc['city']}")
    print(f"Police agency: {loc['police_agency']} (violent {loc['violent_per_1000']:.2f}, "
          f"property {loc['property_per_1000']:.2f} per 1,000)")
    print(f"Distances: UCF {miles_km(loc['dist_ucf_km'])}, downtown {miles_km(loc['dist_downtown_km'])}, "
          f"supermarket {miles_km(loc['dist_grocery_km'], 2)}")
    e, rg = p["typical_error"], p["range"]
    print(f"\nEstimated monthly rent: ${p['estimate']:,}")
    if rg["method"] == "calibrated":
        print(f"  likely range ${rg['low']:,}-${rg['high']:,} (about {rg['level']:.0%} of similar "
              "listings fall in a range like this)")
    else:
        print(f"  range ${rg['low']:,}-${rg['high']:,} (± the typical error; run code/intervals.py "
              "for per-estimate ranges)")
    print(f"  typical error ±${e['mae']}; about {e['within_10pct']:.0%} of estimates fall within 10% "
          f"of the asking rent ({p['model']}, cross-validated); listings as of {p['data_as_of']}")
    if a:
        print(f"  asking ${a['asking_rent']:,.0f}: {a['difference']:+,} ({a['difference_pct']:+.1f}%) "
              f"vs estimate, {a['label']}")
    cp = p.get("comparables")
    if cp and cp["listings"]:
        note = ", bedrooms ±1" if cp["beds_relaxed"] else ""
        print(f"\nSimilar listings within {cp['radius_mi']:g} mi{note} (median ${cp['median_rent']:,}):")
        for x in cp["listings"]:
            size = f"{x['sqft']:,} sq ft" if x["sqft"] else "sq ft n/a"
            print(f"  ${x['rent']:>6,}  {x['beds']} bd / {x['baths']:g} ba, {size:<12} "
                  f"{x['dist_mi']:>4} mi  {x['address']}")
    elif cp:
        print(f"\nNo similar listings within {cp['radius_mi']:g} mi.")
    c = p.get("contributions")
    if c:
        print(f"\nTop contributions (approx. $, vs a baseline of ${c['baseline_rent']:,}):")
        w = max(len(t["feature"]) for t in c["top"])
        for t in c["top"]:
            print(f"  {t['feature']:<{w}}  {t['dollars']:+,}")
    elif p.get("contributions_note"):
        print(f"\n({p['contributions_note']})")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Estimate monthly rent for a unit in Orange County, FL.",
                                 epilog="Example: python code/predict.py --address \"1 N Orange Ave, "
                                        "Orlando, FL 32801\" --beds 2 --baths 2 --sqft 1000 --type apartment")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--address", help='full address, e.g. "123 Main St, Orlando, FL 32801"')
    where.add_argument("--lat", type=float, help="latitude (use with --lon)")
    where.add_argument("--csv", type=Path, help="batch file: address or lat/lon, beds, baths, type, "
                                                "optional sqft, year_built, lot_size, asking_rent, zip")
    ap.add_argument("--lon", type=float, help="longitude (with --lat)")
    ap.add_argument("--zip", help="ZIP code (only with --lat/--lon; found automatically if omitted)")
    ap.add_argument("--beds", type=float, help="bedrooms, 0-6 (0 = studio)")
    ap.add_argument("--baths", type=float, help="bathrooms, 1-6, halves allowed")
    ap.add_argument("--sqft", type=float, help="living area in sq ft, 150-6000 (optional)")
    ap.add_argument("--type", choices=TYPES, help="property type")
    ap.add_argument("--year-built", type=float, dest="year_built", help="optional")
    ap.add_argument("--lot-size", type=float, dest="lot_size", help="lot size in sq ft (optional)")
    ap.add_argument("--asking-rent", type=float, dest="asking_rent", help="compare an asking rent")
    ap.add_argument("--top", type=int, default=TOP_N, help=f"contributions to show (default {TOP_N}, 0 = none)")
    ap.add_argument("--out", type=Path, help="output CSV for --csv (default: <input>_estimates.csv)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)
    if args.lat is not None and args.lon is None:
        ap.error("--lat needs --lon")
    if args.csv is None and (args.beds is None or args.baths is None or args.type is None):
        ap.error("--beds, --baths and --type are required for a single unit")
    return args


def main(argv=None):
    a = parse_args(argv)
    try:
        if a.csv:
            df = pd.read_csv(a.csv, dtype={"zip": str})
            res = predict_many(df)
            out = a.out or a.csv.with_name(a.csv.stem + "_estimates.csv")
            res.to_csv(out, index=False)
            if a.json:
                print(res.to_json(orient="records", indent=2))
            else:
                cols = [c for c in ["address", "lat_used", "lon_used", "beds", "type", "estimated_rent",
                                    "asking_label", "error"] if c in res]
                print(res[cols].to_string(index=False))
                print(f"\n{res.estimated_rent.notna().sum()} of {len(res)} rows estimated; saved {out}")
            return 0 if res.estimated_rent.notna().any() else 2
        unit = {k: getattr(a, k) for k in ["address", "lat", "lon", "zip", "beds", "baths", "sqft",
                                           "type", "year_built", "lot_size", "asking_rent"]}
        p = predict_one(unit, top=a.top)
        print(json.dumps(p, indent=2, default=float)) if a.json else show(p)
        return 0
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
