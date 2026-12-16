"""
Comparable listings: real listings from the training data that look most like a unit.

A match has the same property type and bedroom count, bathrooms within COMPS_BATHS_TOL and, if
the unit's size is given, living area within COMPS_SQFT_TOL of it. The search starts within
COMPS_RADIUS_MI and doubles the radius up to COMPS_MAX_RADIUS_MI until COMPS_N buildings are
found. Each building appears once (its floor plan closest in size), nearest first. If still too
few, bedrooms may differ by one, and the result says so.

    from comparables import find
    find({"type": "condo", "beds": 2, "baths": 2, "sqft": 1100}, {"lat": 28.54, "lon": -81.38})
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
POOL_PATH = Path(os.getenv("COMPS_DATA", ROOT / "data/listings_enriched.csv"))
N = int(os.getenv("COMPS_N", 5))                          # comparables to show
RADIUS_MI = float(os.getenv("COMPS_RADIUS_MI", 1))         # first search radius
MAX_RADIUS_MI = float(os.getenv("COMPS_MAX_RADIUS_MI", 8))  # widest radius before relaxing beds
SQFT_TOL = float(os.getenv("COMPS_SQFT_TOL", 0.25))        # +/- share of the unit's sq ft
BATHS_TOL = float(os.getenv("COMPS_BATHS_TOL", 1))         # +/- bathrooms
EARTH_MI = 3958.8


@lru_cache(maxsize=1)
def pool():
    d = pd.read_csv(POOL_PATH, dtype={"zip": str})
    if "exclude_reason" in d:
        d = d[d.exclude_reason.fillna("").eq("")]
    d = d.dropna(subset=["lat", "lon", "rent", "beds", "baths"]).copy()
    if "group" not in d:
        d["group"] = d.address
    return d.reset_index(drop=True)


def data_as_of():
    """Date of the listings pull the model and comparables come from (YYYY-MM-DD) or None."""
    p = pool()
    return str(p.collected.max()) if "collected" in p and p.collected.notna().any() else None


def miles(lat, lon, lats, lons):
    p1, p2 = np.radians(lat), np.radians(lats)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lons - lon) / 2) ** 2)
    return 2 * EARTH_MI * np.arcsin(np.sqrt(a))


def _matches(p, u, bed_tol):
    keep = p.property_type.eq(u["type"]) & (p.beds - u["beds"]).abs().le(bed_tol)
    keep &= (p.baths - u["baths"]).abs().le(BATHS_TOL)
    if u.get("sqft"):
        keep &= p.sqft.between(u["sqft"] * (1 - SQFT_TOL), u["sqft"] * (1 + SQFT_TOL))
    return p[keep]


def _one_per_building(c, sqft):
    c = c.assign(_size_gap=(c.sqft - sqft).abs() if sqft else 0)
    return c.sort_values(["dist_mi", "_size_gap"]).drop_duplicates("group")


def find(u, loc, n=N):
    """Up to n comparables for unit u (type, beds, baths, optional sqft) at loc (lat, lon)."""
    p = pool()
    if n <= 0 or p.empty:
        return None
    p = p.assign(dist_mi=miles(loc["lat"], loc["lon"], p.lat.to_numpy(), p.lon.to_numpy()))
    c, radius, relaxed = p.iloc[:0], RADIUS_MI, False
    for bed_tol in (0, 1):
        radius = RADIUS_MI
        cand = _matches(p, u, bed_tol)
        while True:
            c = _one_per_building(cand[cand.dist_mi <= radius], u.get("sqft"))
            if len(c) >= n or radius >= MAX_RADIUS_MI:
                break
            radius = min(radius * 2, MAX_RADIUS_MI)
        if len(c) >= n or bed_tol == 1:
            relaxed = bed_tol == 1
            break
    if c.empty:
        return {"listings": [], "radius_mi": radius, "beds_relaxed": relaxed, "as_of": data_as_of()}
    c = c.head(n)
    rows = [{"address": f"{r.address}, {r.city}", "rent": int(r.rent), "beds": int(r.beds),
             "baths": float(r.baths), "sqft": None if pd.isna(r.sqft) else int(r.sqft),
             "dist_mi": round(float(r.dist_mi), 1), "listed": None if pd.isna(r.listed_date) else str(r.listed_date),
             "lat": float(r.lat), "lon": float(r.lon)} for r in c.itertuples()]
    rents = c.rent.to_numpy()
    return {"listings": rows, "median_rent": int(np.median(rents)), "min_rent": int(rents.min()),
            "max_rent": int(rents.max()), "radius_mi": radius, "beds_relaxed": relaxed,
            "as_of": data_as_of()}
