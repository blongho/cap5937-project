"""
Per-estimate rent ranges for the saved random forest, calibrated so their coverage holds.

The 200 trees of the forest disagree more on unusual units (big houses, thin areas) than on
common ones. That spread, sigma(x) = standard deviation of the trees' log-rent predictions, sets
how wide each range is. Its scale comes from split-conformal calibration on held-out data:

    score_i = |log(rent_i) - log(estimate_i)| / max(sigma_i, floor)

computed on out-of-fold predictions (grouped by building, so a building never scores itself).
For a coverage level L, q = the conformal L-quantile of the scores, and the range is
exp(log(estimate) +/- q * sigma(x)). About L of listings like the training ones fall inside.

    python code/intervals.py            # calibrate the saved model -> models/interval.json
    python code/intervals.py --check    # also report coverage on data/test_enriched.csv

predict.py reads models/interval.json and uses it only if it matches the saved model file
(by SHA-256), so a retrained model never shows ranges calibrated for an older one.
"""
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rent_models  # noqa: E402,F401  (custom estimators the saved model may use)

INTERVAL_PATH = ROOT / "models/interval.json"
FOLDS = int(os.getenv("INTERVAL_FOLDS", 5))                     # grouped folds for calibration
SIGMA_FLOOR_PCT = float(os.getenv("INTERVAL_SIGMA_FLOOR_PCT", 5))  # sigma floor: this percentile
LEVELS = (0.5, 0.8, 0.9)                                         # reported by --check


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_listings(path):
    """Listings as model.py reads them (sqft_missing added)."""
    d = pd.read_csv(path, dtype={"zip": str})
    if "exclude_reason" in d:
        d = d[d.exclude_reason.fillna("").eq("")].copy()
    d["sqft_missing"] = d.sqft.isna().astype(int)
    return d.reset_index(drop=True)


def log_center_spread(model, X):
    """Log-rent estimate and the trees' standard deviation, for a fitted
    TransformedTargetRegressor(log) -> Pipeline(prep, RandomForestRegressor)."""
    pipe = model.regressor_
    Xt = pipe.named_steps["prep"].transform(X)
    trees = np.stack([t.predict(Xt) for t in pipe.named_steps["reg"].estimators_])
    return trees.mean(axis=0), trees.std(axis=0)


def conformal_q(scores, level):
    """Finite-sample conformal quantile: the ceil((n+1)L)-th smallest score."""
    s = np.sort(np.asarray(scores))
    k = min(len(s), int(np.ceil((len(s) + 1) * level)))
    return float(s[k - 1])


def oof_scores(model, d, features, folds=FOLDS):
    """Out-of-fold |log error|, tree spread and log estimate per listing, grouped by building."""
    y = np.log(d.rent.to_numpy())
    err, sig, cen = np.empty(len(d)), np.empty(len(d)), np.empty(len(d))
    groups = d["group"] if "group" in d else np.arange(len(d))
    for tr, te in GroupKFold(folds).split(d, groups=groups):
        m = clone(model).fit(d.iloc[tr][features], d.rent.iloc[tr])
        c, s = log_center_spread(m, d.iloc[te][features])
        err[te], sig[te], cen[te] = np.abs(y[te] - c), s, c
    return err, sig, cen


def calibration(err, sig, model_path, rows):
    """The models/interval.json content from out-of-fold errors and spreads."""
    floor = float(np.percentile(sig, SIGMA_FLOOR_PCT))
    scores = err / np.maximum(sig, floor)
    return {"method": "split-conformal on out-of-fold |log error| / tree spread",
            "model_sha256": file_sha256(model_path), "calibrated_on": str(date.today()),
            "rows": rows, "folds": FOLDS, "sigma_floor": round(floor, 6),
            "scores": [round(float(v), 5) for v in np.sort(scores)]}


def calibrate(model, d, features, model_path):
    err, sig, _ = oof_scores(model, d, features)
    return calibration(err, sig, model_path, len(d))


def interval(model, X, cal, level):
    """(low, high) arrays in dollars for each row of X."""
    c, s = log_center_spread(model, X)
    q = conformal_q(cal["scores"], level)
    w = q * np.maximum(s, cal["sigma_floor"])
    return np.exp(c - w), np.exp(c + w)


def main():
    import predict  # noqa: E402  (model paths and loader)
    model, meta = predict.load_model()
    feats = meta["features"]
    train = load_listings(ROOT / "data/listings_enriched.csv")
    print(f"calibrating on {len(train)} listings, {FOLDS} grouped folds...")
    cal = calibrate(model, train, feats, predict.MODEL_PATH)
    INTERVAL_PATH.write_text(json.dumps(cal))
    print(f"saved {INTERVAL_PATH.relative_to(ROOT)}")
    test_path = ROOT / "data/test_enriched.csv"
    if "--check" in sys.argv and test_path.exists():
        test = load_listings(test_path)
        y, est = test.rent.to_numpy(), model.predict(test[feats])
        mae = meta["cv_mae"]
        print(f"\ntest set: {len(test)} listings")
        print(f"  fixed +/-${mae:.0f} (CV MAE): covers {np.mean(np.abs(y - est) <= mae):.0%}, "
              f"width ${2 * mae:.0f}")
        for lv in LEVELS:
            lo, hi = interval(model, test[feats], cal, lv)
            inside = (y >= lo) & (y <= hi)
            print(f"  {lv:.0%} range: covers {inside.mean():.0%}, median width ${np.median(hi - lo):.0f} "
                  f"(10th-90th pct ${np.percentile(hi - lo, 10):.0f}-${np.percentile(hi - lo, 90):.0f})")


if __name__ == "__main__":
    main()
