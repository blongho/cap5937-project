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

## Try it online

**[Orlando rent check](https://orlando-rent-estimator.streamlit.app/)**: enter an Orange County address and a unit's
beds, baths and size to get:

- an estimated rent and a **likely range** that is about 80% sure to contain the asking rent of a
  listing like it (wider when the model is less sure; see below);
- **similar listings nearby**: real listings of the same type and size, with their rents, on a map;
- a SHAP breakdown of what drove the estimate;
- if you enter a quoted rent, whether it looks typical.

It's a second opinion, not a verdict. A plain-language overview and FAQ is at
[blongho.github.io/cap5937-project](https://blongho.github.io/cap5937-project/) (`docs/`, with
[`llms.txt`](docs/llms.txt) for AI assistants).

**Likely range.** The random forest's 200 trees disagree more about unusual units. That spread
sets each range's width, scaled by split-conformal calibration on out-of-fold errors
([code/intervals.py](code/intervals.py), saved in `models/interval.json`). On the 98 held-out
test listings the 50%, 80% and 90% ranges contained 52%, 86% and 92% of asking rents; the old
fixed ±$255 range contained 65%. Run `python code/intervals.py --check` to reproduce this.

Run the web app locally:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt

# from the cleaned data in this repository (no API key needed)
python code/clean_listings.py
python code/enrich.py data/listings_clean.csv data/listings_enriched.csv
python code/clean_listings.py --test
python code/enrich.py data/test_clean.csv data/test_enriched.csv
python code/model.py        # also writes models/interval.json (range calibration)
```

Collecting new data needs a RentCast API key (`RENTCAST_API_KEY`); see
[code/DATA_COLLECTION.md](code/DATA_COLLECTION.md). Every setting is an environment variable
listed in [.env.example](.env.example).

## Keeping the model current

[.github/workflows/refresh-model.yml](.github/workflows/refresh-model.yml) runs on the 10th of
each month, two days after RentCast's billing period resets on the 8th, at most once per billing
period: it pulls the listings again (about 16 of the free plan's 50 calls per period), retrains
the random forest with the same settings ([code/refresh.py](code/refresh.py)), and opens a pull
request only if the cross-validated error is within 10% of the current model's. Merging it
updates the live app. It needs the repository secret `RENTCAST_API_KEY` and permission for
Actions to create pull requests. `results/` and the model card keep describing the evaluated
course model; each refresh adds a line to `models/REFRESH_LOG.md`.

Run it locally with `python code/refresh.py` (or `--skip-collect` after a manual pull).

## Layout

| Path | Contents |
| --- | --- |
| `app/` | the Streamlit web app (`streamlit_app.py`), which reuses `code/predict.py` |
| `code/` | pipeline scripts, the command-line predictor and the full documentation ([code/README.md](code/README.md)) |
| `data/` | collected and cleaned listings, collection and cleaning logs, external crime and supermarket data |
| `results/` | model comparison tables, figures and the model card |
| `models/` | the saved random forest (`rent_model.joblib`, used by the web app and `code/predict.py`), its settings and range calibration (`interval.json`); `model.py` rebuilds them, `refresh.py` retrains them on new data |

The raw API responses are kept out of the repository because they include listing agents'
names and contact details.
