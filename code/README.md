# Orlando rent predictor (CAP 5937 final project)

Predicts the monthly asking rent of a house or apartment for rent in Orange County, FL, from
its size, type, location and official FBI crime rates of the police agency covering it.

**Start with [DATA_COLLECTION.md](DATA_COLLECTION.md)**: what to collect, how, and when.
Column definitions are in [schema.md](schema.md).

## Pipeline

| Step | File | Output |
| --- | --- | --- |
| 1. Pull listings from the RentCast API, archive raw JSON, clean, dedupe | `collect_rentcast.py` | `data/listings.csv`, `data/test.csv`, `data/collection_log*.md` |
| 1b. Data engineering: clean (rules C1-C4) | `clean_listings.py` | `data/listings_clean.csv`, `data/test_clean.csv`, `data/cleaning_report.md`, `data/cleaning_params.json` |
| 2a. Official FBI crime rates per police agency, listing -> agency map | `crime_official.py` | `data/external/crime_by_agency.csv` |
| 2. Add distances, nearest supermarket, crime, year built | `enrich.py` | `data/*_enriched.csv` |
| 3. Compare models (nested grouped CV), significance tests, explainability, model card, app demo | `model.py` | `results/`, `models/` |
| 4. Reuse the saved model on one listing | `predict_example.py` | printed prediction |
| 5. Estimate rent for any Orange County unit from the command line | `predict.py` | printed estimate or CSV |

```bash
# run from the project folder (holds code/ and data/)
pip install -r code/requirements.txt
python code/collect_rentcast.py                 # training pull (done Dec 7)
python code/collect_rentcast.py --test          # test pull (done Dec 10): only new listings
python code/collect_rentcast.py --offline       # rebuild CSVs from saved JSON, no API calls
python code/crime_official.py                   # once: FBI crime by agency (cached)
python code/clean_listings.py                   # data engineering: listings.csv -> listings_clean.csv
python code/enrich.py data/listings_clean.csv data/listings_enriched.csv
python code/model.py                            # or open as a notebook

# Test flow (done Dec 10)
python code/collect_rentcast.py --test          # -> data/test.csv
python code/clean_listings.py --test            # -> data/test_clean.csv (training thresholds)
python code/enrich.py data/test_clean.csv data/test_enriched.csv
python code/model.py                            # final scores on the test batch
```

## Model outputs (`model.py`)

- `results/cv_results.csv`, `final_results.csv`: nested grouped CV (random search inside each
  outer fold) or test-batch scores, bootstrap 95% CIs, Wilcoxon p vs the best model.
  Per-fold tuned settings: `nested_cv_params.json`. Includes a ridge + gradient-boosting average.
- `results/target_transform_test.csv`: best tree model trained on log(rent) vs raw rent.
- `results/crime_comparison.csv`: does crime help, with and without other location inputs.
- `results/shap_beeswarm.png`, `shap_bar.png`, `shap_waterfall_1.png`/`_2.png`, `shap_summary.csv`:
  SHAP explanations (log-rent scale) of the best tree model.
- `results/partial_dependence.png` / `.csv`: average predicted rent (USD) vs sqft, distances, crime.
- `results/feature_importance.png`: permutation importance.
- `results/mae_by_group.csv`: MAE with CI by property type, police agency and city.
- `results/MODEL_CARD.md`: model details, intended use, data, metrics, caveats.
- `models/rent_model.joblib` + `models/model_meta.json`: the final pipeline for reuse
  (`python code/predict_example.py`). Custom estimators live in `rent_models.py`.

Runtime settings (folds, random-search draws, bootstrap size) are environment variables listed
in `.env.example` (`MODEL_*`).

## Use the model (`predict.py`)

Estimates the monthly rent of a unit you describe. The address is located with the free US
Census geocoder (no key, no RentCast calls); the script then adds the same distances, nearest
supermarket, police agency and FBI crime rates as `enrich.py` and runs `models/rent_model.joblib`.
Units outside Orange County, FL are refused (exit code 2), as are addresses the geocoder
matches to a different ZIP than the one you typed (usually the wrong street; use `--lat/--lon`).

```bash
# one unit by address (type: apartment, house, condo, townhouse; sqft and year built optional)
.venv/bin/python code/predict.py --address "400 E Robinson St, Orlando, FL 32801" \
    --beds 2 --baths 2 --sqft 1000 --type apartment --asking-rent 2100

# by coordinates (ZIP found automatically, or pass --zip)
.venv/bin/python code/predict.py --lat 28.6024 --lon -81.2001 --beds 1 --baths 1 --sqft 700 --type apartment

# a CSV of units: columns address (or lat, lon), beds, baths, type, optional sqft, year_built,
# lot_size, asking_rent, zip. Writes <name>_estimates.csv; bad rows get an error column instead.
.venv/bin/python code/predict.py --csv units.csv --out estimates.csv

.venv/bin/python code/predict.py --help        # all options; add --json for machine-readable output
```

Output: the matched address and location (ZIP, city, police agency, distances), the estimate
rounded to $5 with the model's typical error (cross-validated MAE, share within 10%), the
difference from `--asking-rent` if given (labelled well above / in line with / well below
the estimate, using the MAE as the band), and the `--top` N features that moved this estimate,
from SHAP values converted to approximate dollars. Example:

```
Estimated monthly rent: $2,125
  typical error ±$255; about 59% of estimates fall within 10% of the asking rent (Random forest, cross-validated)
  asking $2,100: -23 (-1.1%) vs estimate, in line with estimate
```

From Python (e.g. a web app): `sys.path.insert(0, "code"); from predict import predict_one,
predict_many`. `predict_one(dict)` returns a dict and raises `predict.InputError` on bad input;
`predict_many(DataFrame)` returns the rows with estimates. Limits and geocoder timeouts are
`PREDICT_*` variables in `.env.example`.

## Data engineering: cleaning

`clean_listings.py` runs after collection and before enrichment. It flags rows in
`exclude_reason` (never deletes them); `enrich.py` keeps only unflagged rows.

- **C1 stale:** listed more than 365 days before the pull.
- **C2 luxury out of scope:** rent >= $8,000.
- **C3 price/size outlier:** log(rent/sqft) more than 3.5 robust SD from its property
  type's median. Thresholds are learned on the training pull (`data/cleaning_params.json`)
  and reused unchanged for the test pull.
- **C4 too small per bed:** sqft per bedroom < 150.

Training pull: 4,066 -> 3,543 usable rows. Counts per rule and before/after distributions are
in [data/cleaning_report.md](../data/cleaning_report.md).

The API key is read from `RENTCAST_API_KEY` or `data/rentcast/api_key.txt`. Leave that file
out of anything you submit. Tunable settings are listed in `.env.example`.

## Data folders
- `data/rentcast/raw/` (local only, not in the repository): every API response, unchanged.
  It is not published because RentCast includes listing agents' names and contact details.
  `request_log.csv` (also local) counts calls against the monthly budget. The cleaned CSVs in
  `data/` are enough to rerun every step from `clean_listings.py` on.
- `data/external/supermarkets.json`: OpenStreetMap supermarkets (downloaded automatically).
- `data/external/crime_by_agency.csv`: official FBI violent and property crime per 1,000
  residents for each Orange County police agency (2020, the latest year all agencies reported).
  Each listing gets its agency's rates by Census place boundaries; see
  `data/external/crime_official/README.md`. `crime_by_zip.csv` (CrimeGrade, typed by hand) is
  used only if `crime_by_agency.csv` is missing.
- `data/external/parcels/`: optional Orange County Property Appraiser parcel file to fill
  missing year built. Needs `pip install geopandas`.
