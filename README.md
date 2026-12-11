# Orlando rent predictor

CAP 5937 final project. Estimates the monthly asking rent of a whole-unit, long-term rental in
Orange County, Florida, explains each estimate with SHAP, and flags listings that ask well
below the estimate for similar units.

- Data: live listings from the RentCast API (training pull Dec 7, 2026; held-out test pull of
  new properties Dec 10, 2026), joined with OpenStreetMap distances and FBI crime rates.
- Models: baseline, ridge, random forest, gradient boosting and an ensemble, compared with
  nested cross-validation grouped by building, bootstrap intervals and paired Wilcoxon tests.
- Result: the random forest is best, with a mean absolute error of $219 on the 98 test listings
  ($255 in cross-validation). Full tables are in [results/](results/).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt

# from the cleaned data in this repository (no API key needed)
python code/clean_listings.py
python code/enrich.py data/listings_clean.csv data/listings_enriched.csv
python code/clean_listings.py --test
python code/enrich.py data/test_clean.csv data/test_enriched.csv
python code/model.py
```

Collecting new data needs a RentCast API key (`RENTCAST_API_KEY`); see
[code/DATA_COLLECTION.md](code/DATA_COLLECTION.md). Every setting is an environment variable
listed in [.env.example](.env.example).

## Layout

| Path | Contents |
| --- | --- |
| `code/` | pipeline scripts, the command-line predictor and the full documentation ([code/README.md](code/README.md)) |
| `data/` | collected and cleaned listings, collection and cleaning logs, external crime and supermarket data |
| `results/` | model comparison tables, figures and the model card |
| `models/model_meta.json` | settings of the saved model; the model file itself is rebuilt by `model.py` |

The raw API responses are kept out of the repository because they include listing agents'
names and contact details.
