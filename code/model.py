# %% [markdown]
# # Orlando rent predictor: model comparison
# Step 3. Open in VS Code or Jupyter (each `# %%` is a cell), or run `python code/model.py`
# from the project folder.
# - data/listings_enriched.csv : training listings (nested grouped cross-validation)
# - data/test_enriched.csv     : fresh test batch collected Dec 10 (final evaluation)
# Outputs go to results/ (tables, figures, MODEL_CARD.md) and models/ (saved final model).

# %%
import json
import os
import platform
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import matplotlib

# Plots are always saved to results/. Showing them is optional, because outside a notebook
# plt.show() opens a window and stops the run until it is closed.
# MODEL_SHOW_PLOTS: auto = show inline only in Jupyter/VS Code notebooks; 1 = open windows
# (blocks until each is closed); 0 = never show.
IN_NOTEBOOK = "ipykernel" in sys.modules
_show = os.getenv("MODEL_SHOW_PLOTS", "auto").strip().lower()
SHOW_PLOTS = IN_NOTEBOOK if _show == "auto" else _show in ("1", "true", "yes", "on")
if not SHOW_PLOTS and not IN_NOTEBOOK:
    matplotlib.use("Agg")   # no GUI backend, so nothing can open a window or wait

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
from scipy.stats import loguniform, wilcoxon
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else "code")
from rent_models import MeanEnsemble, MedianBaseline  # noqa: E402  (importable, so saved models load)



def show_plot():
    """Show the current figures if MODEL_SHOW_PLOTS allows it, then free them."""
    if SHOW_PLOTS:
        plt.show()
    plt.close("all")


T0 = time.time()
RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)
MODELS = Path("models"); MODELS.mkdir(exist_ok=True)
SEED = int(os.getenv("MODEL_SEED", 42))
OUTER_FOLDS = int(os.getenv("MODEL_OUTER_FOLDS", 5))     # folds that produce the reported CV errors
INNER_FOLDS = int(os.getenv("MODEL_INNER_FOLDS", 3))     # folds the hyperparameter search uses inside each outer fold
N_ITER = int(os.getenv("MODEL_N_ITER", 12))              # random-search draws per tree model
N_BOOT = int(os.getenv("MODEL_N_BOOT", 2000))            # bootstrap resamples for confidence intervals
SHAP_ROWS = int(os.getenv("MODEL_SHAP_ROWS", 1000))      # rows explained in the SHAP summary plots
PDP_ROWS = int(os.getenv("MODEL_PDP_ROWS", 1000))        # rows averaged in partial dependence
MIN_GROUP_N = int(os.getenv("MODEL_MIN_GROUP_N", 30))    # groups smaller than this are flagged in mae_by_group

UNIT = ["beds", "baths", "sqft", "sqft_missing", "year_built", "renovated"]
AMENITIES = ["garage", "washer_dryer_in_unit", "yard", "fitness_center", "balcony_patio", "pool",
             "assigned_parking", "dishwasher", "internet_included", "pets_allowed", "furnished",
             "utilities_included", "gated"]
DIST = ["dist_ucf_km", "dist_downtown_km", "dist_grocery_km"]
LATLON = ["lat", "lon"]
CRIME = ["violent_per_1000", "property_per_1000"]
CAT = ["property_type"]
ZIP = ["zip"]


def load(path):
    d = pd.read_csv(path, dtype={"zip": str})
    d["sqft_missing"] = d.sqft.isna().astype(int)
    for c in AMENITIES + ["renovated"]:
        if c in d:
            d[c] = d[c].fillna(0).astype(int)
    return d


def available(cols, d):
    """Keep only inputs the data actually has (RentCast rows have no amenities or fees)."""
    return [c for c in cols if c in d and d[c].notna().any() and d[c].nunique() > 1]


train = load("data/listings_enriched.csv")
test = load("data/test_enriched.csv") if Path("data/test_enriched.csv").exists() else None
UNIT = available(UNIT + ["lot_size"], train)
AMENITIES = available(AMENITIES, train)
CRIME = available(CRIME, train)
FEATURES = UNIT + AMENITIES + DIST + LATLON + CRIME + CAT + ZIP
print("inputs:", FEATURES)
print(f"train: {len(train)} listings" + (f", test: {len(test)}" if test is not None else " (no test file yet)"))
print(train.property_type.value_counts().to_string())

# %% [markdown]
# ## Look at the data (figures for the report and video)

# %%
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
train.rent.hist(bins=40, ax=ax[0, 0]); ax[0, 0].set(title="Monthly rent", xlabel="USD")
for a, col, t in [(ax[0, 1], "sqft", "Rent vs size (sq ft)"), (ax[0, 2], "dist_ucf_km", "Rent vs km to UCF"),
                  (ax[1, 0], "dist_downtown_km", "Rent vs km to downtown"),
                  (ax[1, 1], "violent_per_1000", "Rent vs violent crime per 1,000 (police agency)")]:
    a.scatter(train[col], train.rent, s=8, alpha=.5); a.set(title=t, ylabel="USD")
train.boxplot("rent", by="property_type", ax=ax[1, 2]); ax[1, 2].set(title="Rent by property type", xlabel="")
plt.suptitle(""); plt.tight_layout(); plt.savefig(RESULTS / "eda.png", dpi=150); show_plot()
if train.fees_shown.sum():
    f = train[train.fees_shown == 1]
    print(f"{train.fees_shown.mean():.0%} of listings show fees; median required fees ${f.monthly_fees.median():.0f}/month")

# %% [markdown]
# ## Models
# Every model predicts log(rent) and converts back to dollars (a raw-rent variant is tested
# below). Imputation, scaling, one-hot encoding and ZIP target encoding all sit inside the
# Pipeline, so each cross-validation fold only learns from its own training rows (no leakage).

# %%
def make_model(reg, location="full", crime=True, scale=False, log=True):
    num = (UNIT + AMENITIES + ([] if location == "none" else DIST) + (LATLON if location == "full" else [])
           + (CRIME if crime else []))
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    cols = [("num", Pipeline(steps), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)]
    if location in ("zip", "full"):
        cols.append(("zip", TargetEncoder(random_state=SEED), ZIP))
    pipe = Pipeline([("prep", ColumnTransformer(cols)), ("reg", reg)])
    return TransformedTargetRegressor(pipe, func=np.log, inverse_func=np.exp) if log else pipe


R = "regressor__reg__"


def hgb(**kw):
    """HistGradientBoosting with early stopping on a 10% validation split (max_iter is a cap)."""
    return HistGradientBoostingRegressor(random_state=SEED, early_stopping=True, **kw)


RF_SPACE = {R + "n_estimators": [200, 300], R + "max_depth": [None, 8, 12, 16, 24, 32],
            R + "min_samples_leaf": [1, 2, 3, 5, 8], R + "max_features": ["sqrt", 0.5]}
GB_SPACE = {R + "learning_rate": loguniform(0.01, 0.2), R + "max_iter": [200, 300, 500, 800],
            R + "max_depth": [None, 4, 6, 8, 12], R + "max_leaf_nodes": [15, 31, 63, 127],
            R + "min_samples_leaf": [5, 10, 20, 40], R + "l2_regularization": loguniform(1e-3, 10)}
# name: (estimator, search space, random search?)
candidates = {
    "Baseline (median by beds + type)": (MedianBaseline(), None, False),
    "Ridge": (make_model(Ridge(), scale=True), {R + "alpha": [0.1, 1, 10, 100]}, False),
    "Random forest": (make_model(RandomForestRegressor(random_state=SEED, n_jobs=1)), RF_SPACE, True),
    "Gradient boosting": (make_model(hgb()), GB_SPACE, True),
}
TREES = ["Random forest", "Gradient boosting"]
# Ablations on the gradient boosting model: what location detail and crime add.
ablations = {
    "GB: location = distances only": make_model(hgb(), location="dist"),
    "GB: location = distances + ZIP": make_model(hgb(), location="zip"),
    "GB: no location (unit only)": make_model(hgb(), location="none", crime=False),
}
if CRIME:
    ablations["GB: without crime"] = make_model(hgb(), crime=False)
    ablations["GB: distances only, no crime"] = make_model(hgb(),
                                                           location="dist", crime=False)

# %% [markdown]
# ## Tune and score with nested grouped cross-validation (target: base rent)
# Outer loop: 5 grouped folds give every listing a prediction from a model that never saw its
# property. Inner loop: inside each outer training fold, the hyperparameter search (random search
# for the trees, grid for ridge) uses its own grouped folds on that fold's properties only, so the
# reported scores are not inflated by tuning. Afterwards the search is rerun on all training data
# to pick the settings of the final model.

# %%
def kfold(d, k):
    """Grouped folds: all floor plans of one property land in the same fold, so the model
    is always scored on properties it has not seen (otherwise CV error is too optimistic)."""
    if "group" in d:
        return GroupKFold(k), d["group"].to_numpy()
    return KFold(k, shuffle=True, random_state=SEED), None


def folds(d, k=OUTER_FOLDS):
    splitter, groups = kfold(d, k)
    return list(splitter.split(d, groups=groups))


def search(est, space, randomized, d):
    splitter, groups = kfold(d, INNER_FOLDS)
    if randomized:
        s = RandomizedSearchCV(est, space, n_iter=N_ITER, cv=splitter, random_state=SEED,
                               scoring="neg_mean_absolute_error", n_jobs=-1)
    else:
        s = GridSearchCV(est, space, cv=splitter, scoring="neg_mean_absolute_error", n_jobs=-1)
    return s.fit(d, d.rent, groups=groups)


def clean_params(p):
    return {k.replace(R, ""): (round(float(v), 4) if isinstance(v, float) else v) for k, v in p.items()}


X, y = train, train.rent
cv = folds(train)
print(f"{train['group'].nunique() if 'group' in train else len(train)} properties across "
      f"{OUTER_FOLDS} grouped outer folds, {INNER_FOLDS} inner folds, {N_ITER} random-search draws")
best, rows, cv_err, cv_pred, fold_params = {}, [], {}, {}, {}


def record(name, pred, params=None):
    cv_pred[name] = pred
    cv_err[name] = np.abs(pred - y.to_numpy())
    rows.append({"model": name, "CV MAE ($)": cv_err[name].mean(),
                 "CV RMSE ($)": float(np.sqrt(np.mean((pred - y) ** 2))),
                 "within 10%": float(np.mean(cv_err[name] / y <= .10)),
                 "settings": params or {}})
    print(f"{name}: CV MAE ${cv_err[name].mean():.0f}  ({time.time() - T0:.0f}s elapsed)")


for name, (est, space, randomized) in candidates.items():
    if space is None:
        best[name] = clone(est).fit(X, y)
        record(name, cross_val_predict(est, X, y, cv=cv))
        continue
    pred, fold_params[name] = np.empty(len(y)), []
    for tr, te in cv:
        s = search(est, space, randomized, X.iloc[tr])
        pred[te] = s.predict(X.iloc[te])
        fold_params[name].append(clean_params(s.best_params_))
    final_search = search(est, space, randomized, X)
    best[name] = final_search.best_estimator_
    record(name, pred, clean_params(final_search.best_params_))

# Ensemble: average of ridge and gradient boosting in dollars, scored on the same outer folds
# from the two models' nested predictions (so it is tuned exactly like its members).
ENS = "Ensemble: ridge + GB average"
best[ENS] = MeanEnsemble([best["Ridge"], best["Gradient boosting"]]).fit(X, y)
record(ENS, (cv_pred["Ridge"] + cv_pred["Gradient boosting"]) / 2, {"members": "Ridge + Gradient boosting"})

# Ablations reuse the final tuned gradient-boosting settings (fixed, not re-tuned per fold).
gb_params = {k: v for k, v in best["Gradient boosting"].get_params().items() if k in GB_SPACE}
for name, est in ablations.items():
    est.set_params(**gb_params)
    best[name] = clone(est).fit(X, y)
    record(name, cross_val_predict(est, X, y, cv=cv), {"settings": "tuned GB, fixed"})

# Same fixed settings, full gradient boosting: the like-for-like partner of the ablations.
fixed_gb_err = np.abs(cross_val_predict(best["Gradient boosting"], X, y, cv=cv) - y.to_numpy())

cv_table = pd.DataFrame(rows).sort_values("CV MAE ($)")
cv_table.to_csv(RESULTS / "cv_results.csv", index=False)
(RESULTS / "nested_cv_params.json").write_text(json.dumps(fold_params, indent=2, default=str))
cv_table

# %% [markdown]
# ## Final evaluation on the fresh test batch, with significance tests
# Paired Wilcoxon signed-rank test on per-listing absolute errors (best model vs each other),
# bootstrap 95% confidence intervals for MAE, and MAE by property type.
# Without data/test_enriched.csv this falls back to the nested cross-validation errors.

# %%
if test is not None:
    ev = test
    err = {n: np.abs(m.predict(test) - test.rent.to_numpy()) for n, m in best.items()}
    label = "test"
else:
    ev, err, label = train, cv_err, "CV"

rng = np.random.default_rng(SEED)
def boot_ci(e, n=N_BOOT):
    e = np.asarray(e)
    return np.percentile([rng.choice(e, len(e)).mean() for _ in range(n)], [2.5, 97.5])

top = min(err, key=lambda n: err[n].mean())
res = []
for n, e in err.items():
    lo, hi = boot_ci(e)
    row = {"model": n, f"{label} MAE ($)": round(e.mean()), "95% CI": f"${lo:.0f} to ${hi:.0f}",
           f"p vs best ({top})": None if n == top else wilcoxon(err[top], e).pvalue,
           "settings": next((r["settings"] for r in rows if r["model"] == n), {})}
    for t in ev.property_type.unique():
        row[f"MAE {t}"] = round(e[(ev.property_type == t).to_numpy()].mean())
    res.append(row)
final = pd.DataFrame(res).sort_values(f"{label} MAE ($)")
final.to_csv(RESULTS / "final_results.csv", index=False)
print(final.drop(columns="settings").to_string(index=False))

# %% [markdown]
# ## Log vs raw target
# The best tree model with the same tuned settings, trained once on log(rent) and once on raw
# rent. Both are scored in dollars on the same grouped folds (fixed settings), and on the test
# batch when it exists; paired Wilcoxon test on per-listing absolute errors.

# %%
TREE = min(TREES, key=lambda n: cv_err[n].mean())
tree_log = best[TREE]
tree_raw = clone(tree_log.regressor).set_params(**{k.replace("regressor__", ""): v for k, v in
                                                   tree_log.get_params().items() if k.startswith(R)})
tt_rows = []
for basis, e_log, e_raw in [
        ("CV, grouped 5-fold, fixed settings",
         np.abs(cross_val_predict(tree_log, X, y, cv=cv) - y.to_numpy()),
         np.abs(cross_val_predict(tree_raw, X, y, cv=cv) - y.to_numpy()))] + (
        [("test batch", np.abs(tree_log.predict(test) - test.rent.to_numpy()),
          np.abs(clone(tree_raw).fit(X, y).predict(test) - test.rent.to_numpy()))] if test is not None else []):
    for tgt, e in [("log(rent)", e_log), ("raw rent", e_raw)]:
        lo, hi = boot_ci(e)
        tt_rows.append({"model": TREE, "target": tgt, "basis": basis, "MAE ($)": round(e.mean(), 1),
                        "95% CI": f"${lo:.0f} to ${hi:.0f}", "within 10%": round(float(np.mean(e / (
                            test.rent if basis == "test batch" else y).to_numpy() <= .10)), 3),
                        "Wilcoxon p (log vs raw)": wilcoxon(e_log, e_raw).pvalue, "n": len(e)})
tt = pd.DataFrame(tt_rows)
tt.to_csv(RESULTS / "target_transform_test.csv", index=False)
print(tt.to_string(index=False))

# %% [markdown]
# ## Does crime help? Paired tests, same listings, with vs without crime inputs
# A: full gradient boosting vs the same model without crime (both with the final tuned settings).
# B: unit + distances only, with vs without crime (crime is not shadowed by ZIP or lat/lon).
# Reduction = MAE without crime - MAE with crime; CI from a paired bootstrap of the differences.

# %%
crime_err = dict(err)
if label == "CV":
    crime_err["Gradient boosting"] = fixed_gb_err   # like-for-like with the fixed-settings ablations
CRIME_TESTS = [("A: full model, crime vs no crime", "Gradient boosting", "GB: without crime"),
               ("B: unit + distances, crime vs no crime", "GB: location = distances only",
                "GB: distances only, no crime")]
basis = "test batch" if label == "test" else "CV errors, grouped 5-fold"
crime_rows = []
for test_name, with_c, without_c in CRIME_TESTS:
    if with_c not in crime_err or without_c not in crime_err:
        continue
    d = crime_err[without_c] - crime_err[with_c]
    boot = [rng.choice(d, len(d)).mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    crime_rows.append({"test": test_name, "with crime": with_c, "without crime": without_c, "basis": basis,
                       "MAE with crime ($)": round(crime_err[with_c].mean(), 1),
                       "MAE without crime ($)": round(crime_err[without_c].mean(), 1),
                       "MAE reduction from crime ($)": round(d.mean(), 1),
                       "95% CI of reduction": f"${lo:.1f} to ${hi:.1f}",
                       "Wilcoxon p": wilcoxon(crime_err[with_c], crime_err[without_c]).pvalue, "n": len(d)})
if crime_rows:
    crime_cmp = pd.DataFrame(crime_rows)
    crime_cmp.to_csv(RESULTS / "crime_comparison.csv", index=False)
    print(crime_cmp.to_string(index=False))

# %%
names = final.model.tolist()
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.boxplot([err[n] for n in names], vert=False, showfliers=False)
ax.set_yticks(range(1, len(names) + 1)); ax.set_yticklabels(names)
ax.set(xlabel="absolute error per listing (USD)", title=f"Error by model ({label})")
plt.tight_layout(); plt.savefig(RESULTS / "errors_by_model.png", dpi=150); show_plot()

# %% [markdown]
# ## What is each amenity worth? (ridge on log rent -> percent premium)
# Coefficients of standardized 0/1 features are converted back to "% change in rent
# when the amenity is present", holding size, location and crime fixed.

# %%
if not AMENITIES:
    print("no amenity columns in this data; skipping amenity premiums")
premium = {}
ridge = best["Ridge"].regressor_
prep, reg = ridge.named_steps["prep"], ridge.named_steps["reg"]
names_out = prep.get_feature_names_out()
scaler = prep.named_transformers_["num"].named_steps["sc"]
num_cols = prep.transformers_[0][2]
for a in AMENITIES:
    j = list(names_out).index(f"num__{a}")
    beta = reg.coef_[j] / scaler.scale_[num_cols.index(a)]   # per unit of the raw 0/1 feature
    premium[a] = (np.exp(beta) - 1) * 100
if premium:
    prem = pd.Series(premium).sort_values()
    prem.to_csv(RESULTS / "amenity_premiums.csv", header=["% rent premium"])
    prem.plot.barh(figsize=(7, 5), title="Estimated rent premium per amenity (ridge)")
    plt.xlabel("% change in rent"); plt.axvline(0, color="k", lw=.8)
    plt.tight_layout(); plt.savefig(RESULTS / "amenity_premiums.png", dpi=150); show_plot()

# %% [markdown]
# ## Which inputs matter most? (permutation importance, best full model)

# %%
main_best = min(list(candidates) + [ENS], key=lambda n: err[n].mean())
imp = permutation_importance(best[main_best], ev, ev.rent, n_repeats=10, random_state=SEED,
                             scoring="neg_mean_absolute_error")
order = pd.Series(imp.importances_mean, index=ev.columns).reindex(FEATURES).dropna().sort_values()
order.plot.barh(figsize=(7, 8), title=f"Permutation importance: {main_best}")
plt.xlabel("increase in MAE when shuffled (USD)")
plt.tight_layout(); plt.savefig(RESULTS / "feature_importance.png", dpi=150); show_plot()

# %% [markdown]
# ## Why does the tree model predict what it does? (SHAP)
# TreeExplainer on the best tree model refit on all training rows. The model works in log(rent),
# so a SHAP value s means the feature moves the prediction by a factor exp(s), i.e. about
# (exp(s) - 1) * 100 % of rent.

# %%
tree_pipe = tree_log.regressor_
tprep, treg = tree_pipe.named_steps["prep"], tree_pipe.named_steps["reg"]
feat_names = [n.split("__", 1)[1] for n in tprep.get_feature_names_out()]
feat_names = [f"type={n.split('_', 2)[-1]}" if n.startswith("property_type_") else
              ("zip (target-encoded)" if n == "zip" else n) for n in feat_names]
explainer = shap.TreeExplainer(treg)
sample = X.sample(min(SHAP_ROWS, len(X)), random_state=SEED)
sv = explainer(pd.DataFrame(tprep.transform(sample), columns=feat_names), check_additivity=False)

plt.close("all"); plt.figure()   # fresh figure, so no earlier plot is drawn underneath
shap.plots.beeswarm(sv, max_display=15, show=False)
plt.xlabel("SHAP value (effect on log rent; 0.1 = about +10.5% rent)")
plt.title(f"SHAP summary: {TREE} ({len(sample)} training listings)")
plt.tight_layout(); plt.savefig(RESULTS / "shap_beeswarm.png", dpi=150, bbox_inches="tight"); show_plot()

plt.close("all"); plt.figure()   # fresh figure (the bar plot used to draw over the error boxplot)
shap.plots.bar(sv, max_display=15, show=False)
plt.xlabel("mean |SHAP value| (log rent)")
plt.title(f"Mean SHAP importance: {TREE}")
plt.tight_layout(); plt.savefig(RESULTS / "shap_bar.png", dpi=150, bbox_inches="tight"); show_plot()

vals = pd.DataFrame(sv.values, columns=feat_names)
datav = pd.DataFrame(sv.data, columns=feat_names)
shap_sum = pd.DataFrame({
    "mean |SHAP| (log rent)": vals.abs().mean(),
    "≈ typical % effect": (np.exp(vals.abs().mean()) - 1) * 100,
    "direction (corr of value with SHAP)": [vals[c].corr(datav[c]) if datav[c].nunique() > 1 else np.nan
                                           for c in feat_names]}).sort_values("mean |SHAP| (log rent)",
                                                                              ascending=False)
shap_sum.round(3).to_csv(RESULTS / "shap_summary.csv")
print(shap_sum.head(10).round(3).to_string())

# Two listings: one asking far above its prediction, one far below (test batch if present,
# otherwise the nested-CV residuals). The 2.5th/97.5th percentile of log(asking/predicted) is
# used rather than the single most extreme row, which is usually a data error.
if test is not None:
    pool, pool_pred = test, tree_log.predict(test)
    src = "test batch"
else:
    pool, pool_pred = X, cv_pred[TREE]
    src = "training, nested-CV prediction"
ratio = np.log(pool.rent.to_numpy() / pool_pred)
for k, q, word in [(1, 97.5, "above"), (2, 2.5, "below")]:
    i = int(np.argmin(np.abs(ratio - np.percentile(ratio, q))))
    row = pool.iloc[[i]]
    e = explainer(pd.DataFrame(tprep.transform(row), columns=feat_names), check_additivity=False)[0]
    model_now = float(np.exp(e.base_values + e.values.sum()))
    topk = np.argsort(-np.abs(e.values))[:3]
    pct = ", ".join(f"{feat_names[j]} {np.exp(e.values[j]) - 1:+.0%}" for j in topk)
    plt.figure()
    shap.plots.waterfall(e, max_display=12, show=False)
    plt.title(f"Asking \\${row.rent.iloc[0]:,.0f}, predicted \\${pool_pred[i]:,.0f} ({src}): {word} prediction\n"
              f"{int(row.beds.iloc[0])} bd {row.property_type.iloc[0]}, {row.city.iloc[0]}. "
              f"SHAP in log rent; final model (trained on all rows) gives \\${model_now:,.0f}. Top: {pct}",
              fontsize=9)
    plt.savefig(RESULTS / f"shap_waterfall_{k}.png", dpi=150, bbox_inches="tight"); show_plot()
    print(f"waterfall {k}: {row.address.iloc[0]}, asking ${row.rent.iloc[0]:,.0f}, "
          f"predicted ${pool_pred[i]:,.0f}; top effects: {pct}")

# %% [markdown]
# ## Deal finder: listings asking well below the estimate for similar units
# Every listing gets a prediction from a model that never saw it: the test-batch prediction when
# the test file exists, otherwise its nested-CV (out-of-fold) prediction. Never in-sample
# predictions, which would hide real gaps. gap = asking - estimate; the most negative gaps are the
# candidate good-value listings. Only gaps larger than the model's typical error (CV MAE) are
# flagged, and a low price can also reflect things the model cannot see (condition, missing
# amenities, fees, or a listing that is not genuine), so this is a shortlist, not a verdict.

# %%
typical_err = float(cv_err[TREE].mean())
preds = pool.copy()
preds["estimate"] = np.round(pool_pred)
preds["gap"] = preds.rent - preds.estimate
preds["gap_pct"] = (preds.rent / preds.estimate - 1) * 100
preds["prediction_source"] = src
preds["well_below_estimate"] = preds.gap <= -typical_err
keep = [c for c in ["listing_id", "address", "city", "zip", "property_type", "beds", "baths", "sqft",
                    "year_built", "rent", "estimate", "gap", "gap_pct", "well_below_estimate",
                    "prediction_source"] if c in preds]
preds[keep].to_csv(RESULTS / "predictions.csv", index=False)

deals = preds.sort_values("gap").loc[preds.well_below_estimate, keep].copy()
N_DEAL_REASONS = int(os.getenv("MODEL_DEAL_REASONS", 25))
reasons = []
for _, r in deals.head(N_DEAL_REASONS).iterrows():
    e = explainer(pd.DataFrame(tprep.transform(pool.loc[[r.name]]), columns=feat_names),
                  check_additivity=False)[0]
    top3 = np.argsort(-np.abs(e.values))[:3]
    reasons.append("; ".join(f"{feat_names[j]} {np.exp(e.values[j]) - 1:+.0%}" for j in top3))
deals["top reasons for the estimate (SHAP)"] = reasons + [""] * (len(deals) - len(reasons))
deals.to_csv(RESULTS / "deals.csv", index=False)
print(f"deal finder ({src}): {len(deals)} of {len(preds)} listings ask more than "
      f"${typical_err:,.0f} (typical error) below their estimate "
      f"({100 * len(deals) / len(preds):.1f}%); median gap among them ${deals.gap.median():,.0f}")
print(deals.head(10).drop(columns=["listing_id", "prediction_source"], errors="ignore").to_string(index=False))

# %% [markdown]
# ## Partial dependence (average predicted rent in dollars as one input varies)

# %%
PD_FEATS = [c for c in ["sqft", "dist_downtown_km", "dist_ucf_km", "dist_grocery_km",
                        "violent_per_1000", "property_per_1000"] if c in X]
pd_X = X.sample(min(PDP_ROWS, len(X)), random_state=SEED)
disp = PartialDependenceDisplay.from_estimator(tree_log, pd_X, PD_FEATS, kind="average", grid_resolution=30,
                                               percentiles=(0.05, 0.95), n_cols=3)
disp.figure_.set_size_inches(13, 7)
for a in disp.axes_.ravel():
    if a is not None:
        a.set_ylabel("predicted rent (USD)")
disp.figure_.suptitle(f"Partial dependence: {TREE} (5th-95th percentile of each input)")
disp.figure_.tight_layout(); disp.figure_.savefig(RESULTS / "partial_dependence.png", dpi=150); show_plot()
pd_rows = []
for f, r in zip(PD_FEATS, disp.pd_results):
    for g, v in zip(r["grid_values"][0], r["average"][0]):
        pd_rows.append({"feature": f, "value": g, "avg predicted rent ($)": v})
pd_tab = pd.DataFrame(pd_rows)
pd_tab.to_csv(RESULTS / "partial_dependence.csv", index=False)
for f, g in pd_tab.groupby("feature", sort=False):
    print(f"{f}: ${g.iloc[0, 2]:,.0f} at {g.iloc[0, 1]:.1f} -> ${g.iloc[-1, 2]:,.0f} at {g.iloc[-1, 1]:.1f} "
          f"(min ${g.iloc[:, 2].min():,.0f}, max ${g.iloc[:, 2].max():,.0f})")

# %% [markdown]
# ## Disaggregated evaluation: where is the best model more or less accurate?

# %%
grp_rows = []
e_best = pd.Series(err[main_best], index=ev.index)
for by in ["property_type", "agency", "city"]:
    if by not in ev:
        continue
    for v, idx in ev.groupby(by).groups.items():
        e = e_best.loc[idx].to_numpy()
        lo, hi = boot_ci(e) if len(e) > 1 else (np.nan, np.nan)
        grp_rows.append({"group by": by, "group": v, "n": len(e), f"{label} MAE ($)": round(e.mean()),
                         "95% CI": f"${lo:.0f} to ${hi:.0f}", "median rent ($)": round(ev.rent.loc[idx].median()),
                         "MAE as % of median rent": round(100 * e.mean() / ev.rent.loc[idx].median(), 1),
                         "small group": len(e) < MIN_GROUP_N})
by_group = pd.DataFrame(grp_rows).sort_values(["group by", "n"], ascending=[True, False])
by_group.to_csv(RESULTS / "mae_by_group.csv", index=False)
print(f"best model: {main_best}")
print(by_group.to_string(index=False))

# %% [markdown]
# ## Total monthly cost (rent + required fees)
# Trained only on listings that show fees. For any listing, the app adds the predicted fee
# to the predicted rent.

# %%
fee_rows = train[train.fees_shown == 1] if "fees_shown" in train else train.iloc[:0]
if len(fee_rows) >= 30:
    fee_model = make_model(HistGradientBoostingRegressor(random_state=SEED, max_depth=4))
    fee_model.set_params(func=np.log1p, inverse_func=np.expm1)
    fee_pred = cross_val_predict(fee_model, fee_rows, fee_rows.monthly_fees.fillna(0), cv=folds(fee_rows))
    fee_mae = np.abs(fee_pred - fee_rows.monthly_fees.fillna(0)).mean()
    print(f"fee model: {len(fee_rows)} listings, CV MAE ${fee_mae:.0f}/month "
          f"(median fees ${fee_rows.monthly_fees.median():.0f})")
    fee_model.fit(fee_rows, fee_rows.monthly_fees.fillna(0))
else:
    fee_model = None
    print(f"only {len(fee_rows)} listings show fees; need 30+ for a fee model")

# %% [markdown]
# ## Save the final model for reuse
# models/rent_model.joblib holds the whole pipeline (imputation, encoding, model, log transform):
# load it and call .predict on a DataFrame with the columns in models/model_meta.json.
# See code/predict_example.py.

# %%
joblib.dump(best[main_best], MODELS / "rent_model.joblib")
cv_row = cv_table.set_index("model").loc[main_best]
meta = {
    "model": main_best, "trained_on": str(date.today()), "training_rows": len(train),
    "training_properties": int(train["group"].nunique()) if "group" in train else len(train),
    "features": FEATURES, "target": "monthly asking rent (USD); fit on log(rent), predictions in dollars",
    "settings": cv_row["settings"], "cv_mae": round(float(cv_row["CV MAE ($)"]), 1),
    "cv_rmse": round(float(cv_row["CV RMSE ($)"]), 1), "cv_within_10pct": round(float(cv_row["within 10%"]), 3),
    "test_mae": round(float(err[main_best].mean()), 1) if label == "test" else None,
    "load": "sys.path.insert(0, 'code'); import rent_models; joblib.load('models/rent_model.joblib')",
    "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                 "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                 "joblib": joblib.__version__},
}
(MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2, default=str))
print(f"saved models/rent_model.joblib ({main_best})")

# Per-estimate ranges for the web app and predict.py (models/interval.json, see code/intervals.py).
# They need a random forest; for any other model predict.py falls back to +/- the CV MAE.
try:
    import intervals
    intervals.INTERVAL_PATH.write_text(json.dumps(
        intervals.calibrate(best[main_best], train, FEATURES, MODELS / "rent_model.joblib")))
    print("saved models/interval.json (range calibration)")
except (AttributeError, KeyError) as e:
    print(f"range calibration skipped ({e.__class__.__name__}): predict.py will use +/- CV MAE")

# %% [markdown]
# ## Model card (results/MODEL_CARD.md)

# %%
def md_table(df):
    df = df.copy().astype(str)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
                     + ["| " + " | ".join(r) + " |" for r in df.values])


def read(path):
    return Path(path).read_text() if Path(path).exists() else ""


log_txt, clean_txt = read("data/collection_log.md"), read("data/cleaning_report.md")
pulled = next((l.split(":", 1)[1].strip() for l in log_txt.splitlines() if "pulled on" in l), "unknown")
clean_rules = "\n".join(l for l in clean_txt.splitlines() if l.startswith("| C") or l.startswith("| **total")
                        or l.startswith("| rule") or l.startswith("|---"))
perf = final[["model", f"{label} MAE ($)", "95% CI", f"p vs best ({top})"]].copy()
perf[f"p vs best ({top})"] = perf[f"p vs best ({top})"].map(lambda p: "" if pd.isna(p) else f"{p:.2g}")
perf = perf.merge(cv_table[["model", "CV RMSE ($)", "within 10%"]], on="model", how="left")
perf["CV RMSE ($)"] = perf["CV RMSE ($)"].round(0); perf["within 10%"] = (perf["within 10%"] * 100).round(1)
crime_line = ""
if crime_rows:
    a = crime_rows[0]
    lo_a = float(a["95% CI of reduction"].split(" to ")[0].replace("$", ""))
    verdict = ("the interval includes zero, so crime adds no reliable accuracy once ZIP and coordinates are in"
               if lo_a <= 0 else "a small gain on top of ZIP and coordinates")
    crime_line = (f"In the full model, the MAE reduction from adding crime is ${a['MAE reduction from crime ($)']:.1f} "
                  f"(95% CI {a['95% CI of reduction']}, Wilcoxon p = {a['Wilcoxon p']:.2g}): {verdict}.")
    if len(crime_rows) > 1:
        b = crime_rows[1]
        lo_b = float(b["95% CI of reduction"].split(" to ")[0].replace("$", ""))
        crime_line += (f" With unit and distance inputs only (no ZIP or coordinates) the reduction is "
                       f"${b['MAE reduction from crime ($)']:.1f} (95% CI {b['95% CI of reduction']})"
                       + (", not a reliable difference." if lo_b <= 0 else ", acting as a coarse location proxy.")
                       + " Either way the effect is a few dollars on a ~$250 error.")
grp_md = by_group[by_group["group by"].isin(["property_type", "agency"])].drop(columns="small group")
card = f"""# Model card: Orlando rent predictor

Generated by `code/model.py` on {date.today()}. Course project (CAP 5937), educational use only.

## Model details
- **Final model:** {main_best}. Saved as `models/rent_model.joblib` (whole scikit-learn pipeline) with
  `models/model_meta.json` (inputs, settings, scores, library versions).
- **Settings:** {cv_row['settings']}
- **Target transform:** trained on log(rent), predictions converted back to dollars. Raw-rent
  training was tested against it (`results/target_transform_test.csv`).
- **Tuning:** random search ({N_ITER} draws) for random forest and gradient boosting, grid search for
  ridge, inside nested grouped cross-validation ({OUTER_FOLDS} outer, {INNER_FOLDS} inner folds; all floor plans
  of one property stay in the same fold). Library: scikit-learn {sklearn.__version__}.
- **Inputs:** {", ".join(FEATURES)}.

## Intended use
For renters: an educational estimate of the monthly asking rent of a whole-unit, long-term rental
(house, apartment, condo or townhouse) in Orange County, FL, from its size, type, location and
agency-level crime rates, with an explanation of which inputs drive the estimate. Listings asking
well below the estimate for similar units are ranked as a shortlist of possible good-value
places (`results/deals.csv`). A second opinion on price, not a verdict: only gaps larger than the
typical error mean much, and a low price can reflect things the model cannot see.

## Out of scope
- Not an appraisal or a market valuation, and not a basis for setting or negotiating a rent.
- Not for decisions about individual people (tenant screening, lending, insurance, policing).
- Not for rooms, by-the-bed student housing, short-term rentals, or units asking $8,000 or more
  (removed by rule C2); not for areas outside Orange County, FL.

## Data
- **Source:** RentCast API, active long-term rental listings, pulled {pulled}; kept if in Orange County.
- **Training set:** {len(train):,} listings from {meta['training_properties']:,} properties in
  {train.zip.nunique()} ZIP codes. {'Test set: ' + str(len(test)) + ' new listings.' if test is not None
  else 'No separate test batch yet; scores below are nested cross-validation.'}
- **Cleaning** (`data/cleaning_report.md`; rows flagged, never deleted):

{clean_rules}

- **Enrichment:** straight-line distances to UCF, downtown Orlando and the nearest supermarket
  (OpenStreetMap); FBI Crime Data Explorer violent and property crime per 1,000 residents of the
  police agency covering the listing (2020); {'year built filled from the county parcel file where missing' if (Path('data/external/parcels').exists()) else 'year built as listed (missing values imputed)'}.

## Metrics ({'test batch' if label == 'test' else 'nested grouped CV'})
MAE with bootstrap 95% CI ({N_BOOT:,} resamples), paired Wilcoxon p vs the best model, CV RMSE and
share of listings predicted within 10% of asking rent.

{md_table(perf)}

## Disaggregated results ({main_best})
Groups with fewer than {MIN_GROUP_N} listings have wide intervals. Full table with cities:
`results/mae_by_group.csv`.

{md_table(grp_md)}

## Crime data caveats
- Rates are FBI Crime Data Explorer counts for **2020**, the latest year all 12 Orange County agencies
  reported a full year. Florida's move to incident-based reporting (FIBRS) left gaps after 2020
  (Orlando PD has no FBI counts after 2022), so the figures are several years old.
- Listings are mapped to agencies by Census TIGER 2024 place boundaries: everything outside city limits
  falls to the Sheriff, so most of the county shares a single rate. The input is very coarse: it
  describes a whole jurisdiction, not a street or neighborhood.
- Agency rates per resident are inflated where many visitors or workers but few residents are present,
  and reported crime reflects policing and reporting practice as well as actual crime.
- {crime_line}
- Using crime rates as a price input risks encoding neighborhood stereotypes and proxies for race and
  income. The model only reproduces asking-price patterns; it says nothing about safety or about people.

## Other limitations
- Asking rents, not signed leases; a one-week snapshot of one market in one season.
- No amenities, fees, condition or photos (RentCast does not provide them), so two listings that look
  identical to the model can differ for reasons it cannot see.
- Distances are straight-line, not travel time. Some inputs (year built, sqft) are missing and imputed.
- Explanations (SHAP, partial dependence, permutation importance) describe the model, not causes.

## Ethical considerations
The data are public listings without tenant information. Estimates should not be presented as
the "right" rent for a unit or used against a landlord or tenant. Errors are larger for houses and
apartments than for condos and townhouses, and differ by jurisdiction (table above), so the
estimate is less reliable for some places than others.
"""
(RESULTS / "MODEL_CARD.md").write_text(card)
print("wrote results/MODEL_CARD.md")

# %% [markdown]
# ## The app: estimate for one listing (use a real test listing in the video)

# %%
def estimate(listing: pd.DataFrame):
    rent = best[main_best].predict(listing)[0]
    fees = fee_model.predict(listing)[0] if fee_model is not None else np.nan
    r = listing.iloc[0]
    print(f"{int(r.beds)} bd / {r.baths:g} ba {r.property_type}, {r.dist_ucf_km:.1f} km from UCF")
    print(f"  asking rent:     ${r.rent:,.0f}")
    print(f"  estimate for similar units: ${rent:,.0f}  ({(r.rent / rent - 1):+.0%} vs estimate)")
    if not np.isnan(fees):
        print(f"  est. total monthly cost: ${rent + fees:,.0f} (incl. ~${fees:,.0f} fees)")
    if CRIME:
        where = r.agency if "agency" in r else f"ZIP {r.zip}"
        print(f"  violent crime ({where}): {r.violent_per_1000:.1f} per 1,000 residents "
              f"(median of listings {ev.violent_per_1000.median():.1f})")
    have = [a for a in AMENITIES if r[a] == 1]
    if have:
        print("  what you're paying for: " + ", ".join(f"{a} ~{premium[a]:+.1f}%" for a in have))


estimate(ev.sample(1, random_state=1))
print(f"total runtime {time.time() - T0:.0f}s")
