"""
Refresh the deployed model with a new RentCast pull, keeping its tuned settings.

    python code/refresh.py                      # pull, clean, enrich, retrain, check, save
    python code/refresh.py --skip-collect       # data/listings.csv is already new: skip the pull
    python code/refresh.py --summary out.md     # also write a Markdown summary (for a pull request)

Steps:
1. Pull every active long-term rental again (code/collect_rentcast.py, about 16 of the
   free plan's 50 monthly calls), then clean_listings.py and enrich.py, as in DATA_COLLECTION.md.
2. Retrain the saved pipeline with the same settings (sklearn clone: same random forest, same
   preprocessing; no re-tuning) and score it with grouped cross-validation.
3. Quality gate: keep the new model only if the pull has at least REFRESH_MIN_ROWS usable rows
   and its CV MAE is no more than REFRESH_MAX_WORSE_PCT percent above the current model's.
   If it fails, nothing in models/ changes and the exit code is 3.
4. Save models/rent_model.joblib, models/model_meta.json and models/interval.json (range
   calibration from the same out-of-fold predictions) and add a line to models/REFRESH_LOG.md.

results/ and results/MODEL_CARD.md are not touched: they describe the evaluated course model
(nested CV and the Dec 10 test pull). Run code/model.py for a full re-evaluation.
"""
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import intervals  # noqa: E402
import predict  # noqa: E402

MIN_ROWS = int(os.getenv("REFRESH_MIN_ROWS", 2000))              # usable listings needed
MAX_WORSE_PCT = float(os.getenv("REFRESH_MAX_WORSE_PCT", 10))     # allowed CV MAE increase, %
ENRICHED = ROOT / "data/listings_enriched.csv"
LOG = ROOT / "models/REFRESH_LOG.md"


class GateFailed(RuntimeError):
    pass


def run(*args):
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def collect():
    run("code/collect_rentcast.py")
    run("code/clean_listings.py")
    run("code/enrich.py", "data/listings_clean.csv", "data/listings_enriched.csv")


def metrics(y, pred):
    e = np.abs(pred - y)
    return {"mae": round(float(e.mean()), 1), "rmse": round(float(np.sqrt(np.mean((pred - y) ** 2))), 1),
            "within_10pct": round(float(np.mean(e / y <= 0.10)), 3)}


def refresh(report, skip_collect=False):
    """Fills report as it goes, so a failed gate still has the numbers to show."""
    old_model, old_meta = predict.load_model()
    old_ids = set(pd.read_csv(ENRICHED, usecols=["listing_id"]).listing_id) if ENRICHED.exists() else set()
    if not skip_collect:
        collect()
    d = intervals.load_listings(ENRICHED)
    feats = old_meta["features"]
    as_of = str(d.collected.max()) if "collected" in d else str(date.today())
    report.update({"data_as_of": as_of, "rows": len(d),
                   "properties": int(d.group.nunique()) if "group" in d else len(d),
                   "previous": {k: old_meta.get(k) for k in ["trained_on", "data_as_of", "training_rows", "cv_mae"]}})
    if len(d) < MIN_ROWS:
        raise GateFailed(f"only {len(d)} usable listings (need {MIN_ROWS}); the pull may be incomplete")

    # Listings the current model has never seen: how it does on the new market, for the record.
    fresh = d[~d.listing_id.isin(old_ids)] if old_ids else d.iloc[:0]
    if len(fresh):
        report["old_model_on_new_listings"] = {"n": len(fresh),
                                               **metrics(fresh.rent.to_numpy(), old_model.predict(fresh[feats]))}

    print(f"cross-validating the retrained model on {len(d)} listings...", flush=True)
    err, sig, cen = intervals.oof_scores(old_model, d, feats)
    cv = metrics(d.rent.to_numpy(), np.exp(cen))
    report["cv"] = cv
    limit = old_meta["cv_mae"] * (1 + MAX_WORSE_PCT / 100)
    report["gate"] = f"CV MAE ${cv['mae']:.0f} vs limit ${limit:.0f} (current ${old_meta['cv_mae']:.0f} + {MAX_WORSE_PCT:g}%)"
    if cv["mae"] > limit:
        raise GateFailed(report["gate"])

    model = clone(old_model).fit(d[feats], d.rent)
    joblib.dump(model, predict.MODEL_PATH)
    meta = {**old_meta, "trained_on": str(date.today()), "data_as_of": as_of, "training_rows": len(d),
            "training_properties": report["properties"], "cv_mae": cv["mae"], "cv_rmse": cv["rmse"],
            "cv_within_10pct": cv["within_10pct"], "test_mae": None,
            "refresh": {"method": "same settings retrained on a new pull (code/refresh.py); "
                                  "CV with fixed settings, no held-out test pull",
                        "previous": report["previous"]}}
    predict.META_PATH.write_text(json.dumps(meta, indent=2, default=str))
    intervals.INTERVAL_PATH.write_text(json.dumps(intervals.calibration(err, sig, predict.MODEL_PATH, len(d))))
    if not LOG.exists():
        LOG.write_text("# Model refreshes\n\nWritten by `code/refresh.py`. Each line is one retrain on a "
                       "new RentCast pull with the same settings.\n\n| refreshed | listings as of | rows | "
                       "CV MAE ($) | within 10% | previous CV MAE ($) |\n|---|---|---|---|---|---|\n")
    with LOG.open("a") as f:
        f.write(f"| {date.today()} | {as_of} | {len(d)} | {cv['mae']:.0f} | {cv['within_10pct']:.0%} "
                f"| {old_meta['cv_mae']:.0f} |\n")


def summary_md(report, ok, reason=""):
    prev, lines = report.get("previous", {}), []
    lines.append("## Model refresh " + ("passed" if ok else "did not pass"))
    if reason:
        lines.append(f"\n**Stopped:** {reason}. `models/` is unchanged.")
    if "rows" in report:
        lines.append(f"\n- Listings as of **{report['data_as_of']}**: {report['rows']:,} usable rows from "
                     f"{report['properties']:,} properties (previous model: {prev.get('training_rows'):,} rows, "
                     + (f"listings as of {prev['data_as_of']})." if prev.get("data_as_of")
                        else f"trained {prev.get('trained_on')})."))
    if "cv" in report:
        c = report["cv"]
        lines.append(f"- Retrained model, grouped 5-fold CV: MAE **${c['mae']:.0f}**, RMSE ${c['rmse']:.0f}, "
                     f"{c['within_10pct']:.0%} within 10% (previous CV MAE ${prev.get('cv_mae'):.0f}).")
        lines.append(f"- Gate: {report['gate']}.")
    if "old_model_on_new_listings" in report:
        o = report["old_model_on_new_listings"]
        lines.append(f"- Current model on the {o['n']:,} listings it has never seen: MAE ${o['mae']:.0f}, "
                     f"{o['within_10pct']:.0%} within 10%.")
    if ok:
        lines.append("\nMerging this updates the live app (model, ranges and similar listings). "
                     "`results/` and the model card still describe the evaluated course model.")
    return "\n".join(lines) + "\n"


def main():
    out = Path(sys.argv[sys.argv.index("--summary") + 1]) if "--summary" in sys.argv else None
    report, ok, reason, code = {}, False, "", 0
    try:
        refresh(report, skip_collect="--skip-collect" in sys.argv)
        ok = True
    except GateFailed as e:
        reason, code = str(e), 3
    text = summary_md(report, ok, reason)
    print(text)
    if out:
        out.write_text(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
