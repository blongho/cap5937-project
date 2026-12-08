# Official crime rates by police agency (Orange County, FL)

Built by `code/crime_official.py`; joined to listings by `code/enrich.py` (`crime_by_agency`).

## Source and year

- **FBI Crime Data Explorer** (cde.ucr.cjis.gov), summarized offenses per agency: monthly
  violent (`V`) and property (`P`) offense counts plus the agency's covered population, the
  service the CDE website itself calls. URL pattern (no key needed):
  `https://cde.ucr.cjis.gov/LATEST/summarized/agency/<ORI>/<V|P>?from=01-2018&to=12-2025&type=counts`.
  Raw responses: `raw/cde_<ORI>_<V|P>_2018_2025.json`. Agency list with ORI codes:
  `raw/fl_agencies.json` (api.usa.gov/crime/fbi/cde/agency/byStateAbbr/FL).
- **Year used: 2020**, for every agency. Florida's move to incident-based reporting (FIBRS)
  left gaps in FBI data from 2021: Orlando PD has no FBI counts after 2022; Ocoee, Winter
  Garden, Windermere, Belle Isle and Oakland none after 2020; the Sheriff only part of 2024.
  2018, 2019 and 2020 are the only years in which all 12 agencies reported 12 months, so
  2020 is the latest common year. `all_years.csv` holds every agency-year for reference.
  Agency rates are stable: 2019 vs 2020 violent rates correlate at r = 0.98 (12 agencies).
  Override with `CRIME_YEAR=2019`.
- **Populations** are the FBI's covered population for that agency and year. For the
  Sheriff this is already unincorporated Orange County plus contract areas (905,376 in
  2020), so no Census subtraction was needed.
- Rates: `violent_per_1000 = violent / population * 1000`, same for property.
- **FDLE (fdle.state.fl.us)** was not used: it returns HTTP 403 to automated clients
  (robots.txt included), so its FIBRS reports could not be downloaded from here.

## Mapping listings to agencies

- Boundaries: Census TIGER/Line 2024 places for Florida,
  `https://www2.census.gov/geo/tiger/TIGER2024/PLACE/tl_2024_12_place.zip` (in `raw/tiger/`).
- Point-in-polygon on listing lat/lon. Inside Orlando, Apopka, Maitland, Ocoee, Winter
  Garden, Winter Park, Eatonville, Oakland, Windermere, Edgewood or Belle Isle -> that
  city's police department. Anywhere else -> Orange County Sheriff's Office.
- Bay Lake and Lake Buena Vista (Disney area) are incorporated but have no police
  department of their own; the Sheriff polices them, so they map to the Sheriff.
- UCF police and state agencies (FHP, FDLE) are left out: they do not police residential
  jurisdictions, and their crimes are not counted per resident.
- Listings with a city mailing address (for example "Orlando" or "Winter Garden") but
  outside city limits correctly fall to the Sheriff; ZIP 34787 (Horizon West) is mostly
  unincorporated.
- `../listing_agency.csv`: listing_id -> agency for `data/listings.csv`. Test listings are
  mapped the same way inside `enrich.py`, so the file is only a record.

## Caveats

- One rate per agency: all ~2,100 Sheriff listings share one value, and all ~1,350 Orlando
  listings another. This is coarser than ZIP-level data.
- 2020 is a pandemic year (property crime fell everywhere); relative ranking between
  agencies is what the model uses, and it barely changes between 2019 and 2020.
- Small towns (Windermere, Edgewood, Eatonville) have small populations, so their rates
  are noisy; together they hold under 20 listings.
