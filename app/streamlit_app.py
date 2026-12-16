"""
Orlando rent check: a public web front end for the Orange County, FL rent model.

Run locally from the project folder:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

It reuses predict_one() from code/predict.py, so the web app and the command line give the
same estimate. Nothing a visitor types is stored; the address is sent to the free US Census
geocoder to find its location.
"""
import importlib
import logging
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import predict  # noqa: E402

REPO = "https://github.com/blongho/cap5937-project"
MODEL_CARD = f"{REPO}/blob/master/results/MODEL_CARD.md"
FEEDBACK = f"{REPO}/issues/new?title=Rent%20check%20feedback&labels=feedback"
TYPES = {"Apartment": "apartment", "House": "house", "Condo": "condo", "Townhouse": "townhouse"}
DEFAULTS = {"address": "", "type": "Apartment", "beds": 2, "baths": 1.0, "sqft": None, "year": None,
            "asking": None}
EXAMPLE = {"address": "12101 Research Pkwy, Orlando, FL 32826", "type": "Apartment",
           "beds": 2, "baths": 2.0, "sqft": 1050, "year": 2005, "asking": 1750}

SITE = "https://blongho.github.io/cap5937-project/"
st.set_page_config(
    page_title="Orlando Rent Estimator: Is That Rent Fair? | Orange County, FL", page_icon="🏠",
    layout="centered",
    menu_items={"About": "**Orlando rent estimator**: a free second opinion on the asking rent of an "
                         "apartment, house, condo or townhouse in Orlando and Orange County, Florida. "
                         f"[How it works]({SITE}) · [Source code]({REPO})",
                "Report a bug": FEEDBACK})


# Streamlit only watches app/, so a deploy or a merged model refresh changes code/, models/ and
# data/ under a running server without reloading them. Each run compares their timestamps with
# the last load; if anything changed, the code modules are reloaded (dependencies first) and the
# cached model, ranges, listings and estimates are dropped.
CODE_MODULES = ["rent_models", "enrich", "comparables", "intervals", "predict"]
WATCHED = [ROOT / "models/rent_model.joblib", ROOT / "models/model_meta.json",
           ROOT / "models/interval.json", ROOT / "data/listings_enriched.csv"]


def signature():
    files = sorted((ROOT / "code").glob("*.py")) + WATCHED
    return tuple((f.name, f.stat().st_mtime_ns) for f in files if f.exists())


@st.cache_resource
def loaded():
    """Shared by all sessions: the signature of the files currently in memory. None at first, so
    the first run reloads once, even if an older copy of the modules was already imported."""
    return {"sig": None}


@st.cache_resource(show_spinner="Loading the model...", max_entries=1)
def warm_up(sig):
    predict.load_model()
    predict.load_interval()
    predict.comparables.pool()
    return True


def refresh_if_changed():
    state, sig = loaded(), signature()
    if sig != state["sig"]:
        logging.info("code, model or data changed on disk: reloading")
        for name in CODE_MODULES:
            if name in sys.modules:
                importlib.reload(sys.modules[name])
        estimate.clear()
        state["sig"] = sig
    warm_up(sig)


@st.cache_data(ttl=24 * 3600, max_entries=500, show_spinner=False)
def estimate(unit_items):
    """Cached by input, so repeat questions don't hit the Census geocoder again."""
    return predict.predict_one(dict(unit_items))


def contribution_chart(c):
    df = pd.DataFrame(c["top"])
    df["direction"] = df.dollars.map(lambda d: "raises the estimate" if d > 0 else "lowers the estimate")
    df["label"] = df.dollars.map(lambda d: f"{d:+,} $")
    order = df.feature.tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("feature:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("dollars:Q", title="approximate effect on this estimate ($/month)"))
    bars = base.mark_bar(cornerRadius=3).encode(
        color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="bottom"),
                        scale=alt.Scale(domain=["raises the estimate", "lowers the estimate"],
                                        range=["#2f7d5b", "#c0563b"])),
        tooltip=[alt.Tooltip("feature:N", title="input"), alt.Tooltip("label:N", title="effect")])
    return bars.properties(height=alt.Step(34))


UNIT_COLOR, COMP_COLOR = "#c0563b", "#2f7d5b"


def nice_date(iso):
    try:
        return pd.Timestamp(iso).strftime("%b %-d, %Y")
    except (ValueError, TypeError):
        return str(iso)


def show_comparables(cp, loc, as_of):
    st.subheader("Similar listings nearby")
    if not cp:
        st.caption("Similar listings aren't available right now.")
        return
    rows = cp["listings"]
    when = f" from the {nice_date(as_of)} listings pull" if as_of else ""
    if not rows:
        st.caption(f"No listings{when} matched this type, size and bedroom count within "
                   f"{cp['radius_mi']:g} miles, so there's nothing close to compare with. "
                   "Treat the estimate with extra care.")
        return
    beds = "bedrooms within one, " if cp["beds_relaxed"] else ""
    st.caption(f"Real listings{when}: same type, {beds}similar size, within {cp['radius_mi']:g} miles, "
               f"nearest first, one per building. Their median asking rent is **${cp['median_rent']:,}** "
               f"(${cp['min_rent']:,} – ${cp['max_rent']:,}).")
    df = pd.DataFrame(rows)
    df["home"] = df.apply(lambda r: f"{r.beds} bd / {r.baths:g} ba", axis=1)
    st.dataframe(df[["rent", "home", "sqft", "dist_mi", "address", "listed"]], hide_index=True,
                 width="stretch",
                 column_config={"rent": st.column_config.NumberColumn("Asking rent", format="$%d"),
                                "home": "Beds / baths",
                                "sqft": st.column_config.NumberColumn("Sq ft", format="%d"),
                                "dist_mi": st.column_config.NumberColumn("Distance", format="%.1f mi"),
                                "address": "Address",
                                "listed": st.column_config.DateColumn("Listed")})
    pts = pd.concat([pd.DataFrame({"lat": [loc["lat"]], "lon": [loc["lon"]], "color": [UNIT_COLOR],
                                   "size": [70]}),
                     df[["lat", "lon"]].assign(color=COMP_COLOR, size=45)])
    st.map(pts, latitude="lat", longitude="lon", color="color", size="size")
    st.caption("Red: the place you entered. Green: the similar listings. Asking rents, not signed leases.")


# ---------- page ----------

refresh_if_changed()
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.title("Orlando rent estimator")
st.markdown("Is that rent fair? Get a **second opinion** on a rent in Orlando and the rest of Orange "
            "County, Florida. Enter a place you're looking "
            "at and see what similar rentals are listed for, and why.")

if st.button("Fill in an example", type="secondary"):
    st.session_state.update(EXAMPLE)

with st.form("unit"):
    address = st.text_input("Street address", key="address",
                            placeholder="e.g. 400 W Church St, Orlando, FL 32801",
                            help="Orange County, FL only. Include the city and ZIP for the best match.")
    c1, c2, c3 = st.columns(3)
    ptype = c1.selectbox("Property type", list(TYPES), key="type")
    beds = c2.number_input("Bedrooms", 0, predict.MAX_BEDS, step=1, key="beds", help="0 = studio")
    baths = c3.number_input("Bathrooms", 1.0, float(predict.MAX_BATHS), step=0.5, format="%.1f", key="baths")
    st.caption("Optional, but they make the estimate better:")
    c4, c5, c6 = st.columns(3)
    sqft = c4.number_input("Square feet", int(predict.MIN_SQFT), int(predict.MAX_SQFT), step=50, key="sqft")
    year = c5.number_input("Year built", 1850, 2027, step=1, key="year")
    asking = c6.number_input("Rent you were quoted ($/mo)", 100, 50_000, step=25, key="asking")
    go = st.form_submit_button("Check the rent", type="primary", width="stretch")

if go:
    if not address.strip():
        st.warning("Please enter a street address.")
        st.stop()
    unit = {"address": address.strip(), "type": TYPES[ptype], "beds": int(beds), "baths": float(baths),
            "sqft": sqft, "year_built": year, "asking_rent": asking}
    try:
        with st.spinner("Finding the address and estimating..."):
            p = estimate(tuple(sorted(unit.items())))
    except predict.InputError as e:
        st.error(str(e).replace("--lat/--lon", "a fuller address"))
        st.stop()
    except Exception as e:  # keep the page up if something unexpected fails
        logging.exception("estimate failed")
        st.error(f"Something went wrong ({e.__class__.__name__}). Please try again in a minute.")
        st.stop()

    loc, err, rg = p["location"], p["typical_error"]["mae"], p["range"]
    st.divider()
    m1, m2 = st.columns([1, 1])
    m1.metric("Estimated monthly rent", f"${p['estimate']:,}")
    if rg["method"] == "calibrated":
        m2.metric("Likely range", f"${rg['low']:,} – ${rg['high']:,}",
                  help=f"About {rg['level']:.0%} of listings like this one ask a rent inside a range like "
                       "this. It is wider when the model is less sure: unusual units, or areas with few "
                       "listings. Calibrated on held-out listings.")
    else:
        m2.metric("Typical range", f"${rg['low']:,} – ${rg['high']:,}",
                  help=f"The model's average error was ±${err} in cross-validation.")

    a = p.get("asking")
    if a:
        diff, pct = a["difference"], a["difference_pct"]
        if a["label"].startswith("well above"):
            st.warning(f"**${a['asking_rent']:,.0f} is higher than typical** for a place like this: "
                       f"${diff:,} ({pct:+.0f}%) above the estimate and above the likely range. Worth "
                       "asking what's included, or comparing the similar listings below.")
        elif a["label"].startswith("well below"):
            st.success(f"**${a['asking_rent']:,.0f} is lower than typical** for a place like this: "
                       f"${-diff:,} ({pct:+.0f}%) below the estimate and below the likely range. Good "
                       "sign, but check fees and condition, which this model can't see.")
        else:
            st.info(f"**${a['asking_rent']:,.0f} is about typical** for a place like this "
                    f"({pct:+.0f}% vs the estimate, inside the likely range).")

    show_comparables(p.get("comparables"), loc, p.get("data_as_of"))

    st.subheader("What drove this estimate")
    c = p.get("contributions")
    if c:
        st.caption(f"Starting from an average rent of ${c['baseline_rent']:,}, these inputs moved the "
                   "estimate the most (SHAP values, converted to approximate dollars).")
        st.altair_chart(contribution_chart(c), width="stretch")
    else:
        st.caption("The breakdown isn't available right now.")

    with st.expander("Where we placed it"):
        if loc.get("matched_address"):
            st.write(f"**Matched address:** {loc['matched_address']}")
        st.write(f"**ZIP** {loc['zip']} · **{loc['city']}** · policed by {loc['police_agency']}")
        mk = predict.miles_km
        st.write(f"{mk(loc['dist_ucf_km'])} to UCF · {mk(loc['dist_downtown_km'])} to downtown Orlando · "
                 f"{mk(loc['dist_grocery_km'], 2)} to the nearest supermarket")
        st.map(pd.DataFrame({"lat": [loc["lat"]], "lon": [loc["lon"]]}), zoom=11, size=60, color=UNIT_COLOR)
        st.caption("If this isn't the right spot, add the city and ZIP to the address.")

st.divider()
meta = predict.load_model()[1]
cv_mae = meta["cv_mae"]
as_of = nice_date(meta.get("data_as_of") or predict.comparables.data_as_of() or "2026-12-07")
with st.expander("How this works and its limits"):
    st.markdown(f"""
- **A second opinion, not a verdict.** The estimate is what similar rentals were *listed* for, not what
  a landlord will accept or what a place is worth.
- **Orange County, FL only**, trained on {meta['training_rows']:,} whole-unit rental listings
  collected {as_of}.
  Rooms for rent and by-the-bed student leases weren't included.
- **What it can't see:** amenities, fees, utilities, condition, floor, view or move-in specials.
- **Model:** random forest on log rent using size, beds, baths, type, year built, location (ZIP,
  distances to UCF, downtown and a supermarket) and FBI crime rates of the local police agency.
  Average error ±${cv_mae:.0f}/month in
  cross-validation. The likely range comes from how much the forest's trees disagree, calibrated
  on held-out listings. Details in the [model card]({MODEL_CARD}).
- **Privacy:** nothing you type is saved. Your address is sent to the free US Census geocoder to find
  its location.
""")
st.caption(f"Listing data: RentCast API. Built as a CAP5937 Applied Machine Learning project · "
           f"[How it works]({SITE}) · [Source code]({REPO}) · [Tell me if it was way off]({FEEDBACK})")
