"""
Step 2: add location, grocery, crime and year-built features to parsed listings.

    python enrich.py data/listings_clean.csv data/listings_enriched.csv   (default)
    python enrich.py data/test_clean.csv     data/test_enriched.csv

Input is the output of clean_listings.py (data engineering step C1-C4); rows with an
exclude_reason are dropped here.

Inputs it uses (downloaded once, cached in data/external/):
  - supermarkets.json : OpenStreetMap supermarkets in Orange County (auto-downloaded via Overpass)
  - crime_by_agency.csv : official FBI violent and property crime per 1,000 residents for each
                          police agency (built by crime_official.py). Each listing gets the rates
                          of the agency that polices its location (Census TIGER place boundaries:
                          inside a city -> that city's PD, otherwise the Orange County Sheriff).
  - crime_by_zip.csv  : fallback only, used when crime_by_agency.csv is absent: ZIP rates typed in
                        from CrimeGrade ZIP pages (a blank template is created on first run)
  - parcels/          : Orange County Property Appraiser parcel file (optional) for year built
"""
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent   # project folder, so imports work from any directory
EXT = ROOT / "data/external"; EXT.mkdir(parents=True, exist_ok=True)
UCF = (28.6024, -81.2001)
DOWNTOWN = (28.5384, -81.3789)
HEADERS = {"User-Agent": "cap5937-course-project"}
PLACES = Path(os.getenv("TIGER_PLACES", "data/external/crime_official/raw/tiger/tl_2024_12_place.zip"))
PLACES = PLACES if PLACES.is_absolute() else ROOT / PLACES
SHERIFF = "Orange County Sheriff's Office"
# Incorporated places (TIGER NAME) in Orange County with their own police department.
# Bay Lake and Lake Buena Vista are policed by the Sheriff under contract, so they fall
# through to the Sheriff like unincorporated land.
CITY_PD = {"Orlando": "Orlando Police Department", "Apopka": "Apopka Police Department",
           "Maitland": "Maitland Police Department", "Ocoee": "Ocoee Police Department",
           "Winter Garden": "Winter Garden Police Department",
           "Winter Park": "Winter Park Police Department", "Eatonville": "Eatonville Police Department",
           "Oakland": "Oakland Police Department", "Windermere": "Windermere Police Department",
           "Edgewood": "Edgewood Police Department", "Belle Isle": "Belle Isle Police Department"}


def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in km."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def geocode_missing(df):
    """Fill missing lat/lon with the free US Census geocoder."""
    url = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"
    for i in df.index[df.lat.isna() & df.address.notna()]:
        addr = f"{df.at[i, 'address']}, {df.at[i, 'city']}, FL {df.at[i, 'zip']}"
        try:
            r = requests.get(url, params={"address": addr, "benchmark": "Public_AR_Current",
                                          "format": "json"}, headers=HEADERS, timeout=30).json()
            m = r["result"]["addressMatches"]
            if m:
                df.at[i, "lat"], df.at[i, "lon"] = m[0]["coordinates"]["y"], m[0]["coordinates"]["x"]
        except Exception as e:
            print(f"  geocode failed for {addr}: {e}")
        time.sleep(0.5)
    return df


@lru_cache(maxsize=1)
def supermarkets(verbose=True):
    path = EXT / "supermarkets.json"
    if not path.exists():
        # Bounding box of Orange County, FL (south, west, north, east).
        q = """[out:json][timeout:120];
        (node["shop"="supermarket"](28.34,-81.66,28.79,-80.86);
         way["shop"="supermarket"](28.34,-81.66,28.79,-80.86););
        out center;"""
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q},
                          headers=HEADERS, timeout=180)
        r.raise_for_status()
        path.write_text(r.text)
    els = json.loads(path.read_text())["elements"]
    pts = [(e.get("lat") or e["center"]["lat"], e.get("lon") or e["center"]["lon"]) for e in els]
    if verbose:
        print(f"{len(pts)} supermarkets loaded")
    return np.array(pts)


def nearest_km(lat, lon, pts):
    return np.array([haversine_km(a, b, pts[:, 0], pts[:, 1]).min() if pd.notna(a) else np.nan
                     for a, b in zip(lat, lon)])


@lru_cache(maxsize=1)
def city_pd_places():
    """Census TIGER boundaries of the Orange County places with their own police department."""
    import geopandas as gpd
    places = gpd.read_file(f"zip://{PLACES}" if PLACES.suffix == ".zip" else PLACES)
    return places[places.NAME.isin(CITY_PD) & places.CLASSFP.str.startswith("C")]


def assign_agency(lat, lon):
    """Police agency for each point: the city PD if inside one of CITY_PD's places, else the Sheriff."""
    import geopandas as gpd
    places = city_pd_places()
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(places.crs)
    hit = gpd.sjoin(pts, places[["NAME", "geometry"]], how="left", predicate="within")
    hit = hit[~hit.index.duplicated()]
    return hit.NAME.map(CITY_PD).fillna(SHERIFF).to_numpy()


def crime_by_agency(df, verbose=True):
    """Official FBI rates of the agency that polices each listing (crime_by_agency.csv)."""
    c = pd.read_csv(EXT / "crime_by_agency.csv")
    df["agency"] = np.where(df.lat.notna(), assign_agency(df.lat.fillna(0), df.lon.fillna(0)), None)
    if verbose:
        print(f"  crime: {c.year.iloc[0]} FBI rates by agency; listings per agency:")
        print(df.agency.value_counts().to_string())
    return df.merge(c[["agency", "violent_per_1000", "property_per_1000"]], on="agency", how="left")


def crime_by_zip(df):
    """ZIP-level crime rates, typed in by hand from CrimeGrade ZIP pages
    (data/external/crime_by_zip.csv: zip, violent_per_1000, property_per_1000).
    CrimeGrade forbids automated scraping, so this file is filled manually."""
    path = EXT / "crime_by_zip.csv"
    if not path.exists():
        zips = sorted(df.zip.dropna().unique())
        pd.DataFrame({"zip": zips, "violent_per_1000": "", "property_per_1000": ""}).to_csv(path, index=False)
        print(f"  created {path} with {len(zips)} ZIPs: fill in the two rates, then run again")
        df["violent_per_1000"] = df["property_per_1000"] = np.nan
        return df
    c = pd.read_csv(path, dtype={"zip": str})
    missing = sorted(set(df.zip.dropna()) - set(c.dropna().zip))
    if missing:
        print(f"  {len(missing)} ZIPs have no crime rate yet: {', '.join(missing)}")
    return df.merge(c[["zip", "violent_per_1000", "property_per_1000"]], on="zip", how="left")


def parcel_lookup(df):
    """Fill missing year built (and house living area) from the Orange County Property
    Appraiser parcel file, downloaded once from ocpafl.org GIS downloads into
    data/external/parcels/ (shapefile or geopackage). Needs geopandas."""
    files = list((EXT / "parcels").glob("*.shp")) + list((EXT / "parcels").glob("*.gpkg"))
    if not files:
        print("  no parcel file in data/external/parcels/, keeping year built from listings")
        return df
    import geopandas as gpd
    parcels = gpd.read_file(files[0])
    keep = [c for c in ["AYB", "EYB", "LIVING_AREA"] if c in parcels.columns]
    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
    joined = gpd.sjoin(pts.to_crs(parcels.crs), parcels[keep + ["geometry"]], how="left",
                       predicate="within").drop_duplicates(subset="listing_id")
    joined.index = df.index
    yb = joined["AYB"].where(joined["AYB"] > 0, joined.get("EYB")) if "AYB" in keep else joined.get("EYB")
    df["year_built"] = df["year_built"].fillna(yb)
    if "LIVING_AREA" in keep:
        house = df.property_type.eq("house") & df.sqft.isna()
        df.loc[house, "sqft"] = joined.loc[house, "LIVING_AREA"]
    print(f"  parcel join: year built now known for {df.year_built.notna().mean():.0%} of listings")
    return df


def location_features(df, verbose=True):
    """Distances to UCF, downtown and the nearest supermarket, plus the police agency's crime
    rates, for rows that already have lat/lon. Shared by main() and predict.py."""
    df["dist_ucf_km"] = haversine_km(df.lat, df.lon, *UCF)
    df["dist_downtown_km"] = haversine_km(df.lat, df.lon, *DOWNTOWN)
    df["dist_grocery_km"] = nearest_km(df.lat, df.lon, supermarkets(verbose))
    return crime_by_agency(df, verbose) if (EXT / "crime_by_agency.csv").exists() else crime_by_zip(df)


def main(src, dst):
    df = pd.read_csv(src, dtype={"zip": str})
    keep = df["exclude_reason"].fillna("").eq("")
    print(f"{len(df)} rows, keeping {keep.sum()} whole-unit rentals")
    df = df[keep & df.rent.notna()].copy()
    df = geocode_missing(df)
    df = location_features(df)
    df = parcel_lookup(df)
    df["total_monthly_cost"] = np.where(df.fees_shown == 1, df.rent + df.monthly_fees.fillna(0), np.nan)
    df.to_csv(dst, index=False)
    print(f"saved {len(df)} enriched listings to {dst}")
    print(df[["rent", "dist_ucf_km", "dist_grocery_km", "violent_per_1000", "year_built"]].describe().round(1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/listings_clean.csv",
         sys.argv[2] if len(sys.argv) > 2 else "data/listings_enriched.csv")
