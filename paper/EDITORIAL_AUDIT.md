# Editorial audit: Orlando rent predictor

Reviewed December 11, 2026. Primary manuscript: `paper/main.tex` and its six-page PDF. Also inspected the accompanying Word report, collection/cleaning/enrichment/modeling code, local archived listing responses, cleaned data, saved model, and result tables.

## Editorial decision

**Return before external peer review; substantial methodological revision required.** This is a useful applied course project, but the present manuscript does not yet establish a journal-level contribution or adequately support several central claims. The principal obstacle is validity of the evaluation, rather than prose or typesetting. A revised applied case study could be reconsidered after the data audit and analyses below. This is an editorial assessment, not a decision from a named journal; no target journal was supplied.

Strengths include a concrete renter-facing question, distinction between asking and contracted rents, documented collection exclusions, pipelines for imputation and encoding, genuinely nested grouped searches for the main model families, explicit limitations, subgroup reporting, and code/data availability. The headline test MAE is reproducible from the saved model.

## What was independently checked

| Check | Observed result |
| --- | --- |
| Cleaned training rows / address-based groups | 3,543 / 2,880 |
| Cleaned test rows / address-based groups | 98 / 98 |
| Exact group-string and listing-ID overlap | Zero for both; this does not establish physical-property independence |
| Test coordinates also present in training | Two coordinate pairs, associated with suspicious address aliases described below |
| Saved random forest predictions | MAE **$218.701314**, 60/98 (**61.2245%**) within 10% |
| Saved rounded predictions | All 98 agree exactly with recomputed rounded predictions |
| Test deal flags | 18; median signed asking-minus-estimate gap **−$349** |
| Sensitivity excluding the two alias rows | MAE **$221.381901**, n=96, using the existing fitted model; diagnostic only |
| Training chronology | 31 retained rows have listed date Dec 8 and recorded collection date Dec 7 |
| Test listed dates | Dec 7: 1; Dec 8: 36; Dec 9: 61 |
| PDF presentation | All six pages rendered and inspected; no obvious clipping or overlap; small figure labels and a nearly empty final reference page |

The full nested search was not rerun. Recomputing predictions from a fitted artifact verifies that artifact's outputs, not the complete experimental history. I did not independently verify the original API service responses, exhaustiveness of provider coverage, or every bibliographic record. Local archived responses corroborate the aliases below, but are not independent evidence of their origin. Existing manuscript, code, data, results, and user edits were preserved; this report is the only project file added by the audit.

## Required revisions, in priority order

### 1. Resolve apparent train/test property overlap and chronology — critical

The abstract, contribution 2, and conclusion promise that no evaluated building was seen in training. `code/collect_rentcast.py:126` normalizes address text, and line 165 creates the group from address plus ZIP. This is an address key, not a validated building identifier.

Two concrete counterexamples to the claimed assurance occur in the retained test set:

| Test record | Training counterpart | Evidence |
| --- | --- | --- |
| `8939 Latrec Copy Ave`, Unit 1-305 (`data/test_enriched.csv:2`) | `8939 Latrec Ave`, Apt 1-201 (`data/listings_enriched.csv:53`) | Identical coordinates, beds, baths, and 558 ft²; another unit at the original address is also in the raw training archive |
| `2065 Dixie Belle Copy Dr`, Unit J (`data/test_enriched.csv:27`) | `2065 Dixie Belle Dr`, Apt J (`data/listings_enriched.csv:37`) | Identical coordinates, rent ($1,550), beds, baths, and 993 ft²; unit labels differ only in prefix |

The “Copy” addresses are also present in `data/rentcast/raw/test_2026-12-10_offset00000.json`. Thus this is not merely an alteration introduced by the CSV cleaning code. Origin and physical identity remain unresolved; this finding does **not** establish fabrication or intent. It does establish that zero string overlap is inadequate evidence for the manuscript's categorical claim.

Also reconcile the 31 training listings dated one day after collection. Date-only UTC fields versus local collection dates are a possible explanation, not a verified one: the collector truncates timestamps and derives collection dates from filenames. Preserve actual request times and full listing timestamps, and document their time zones.

**Required:** audit aliases, unit identifiers, repeated coordinates, near coordinates, parcels and multi-address complexes; manually adjudicate ambiguous cases; freeze a canonical property map; regenerate splits and all affected results. Include a data provenance manifest with raw-file hashes and sanitized request metadata. Report address-based grouping honestly until physical identity is established. A fresh, prospectively collected test cohort would be stronger evidence than repeated repair of this cohort.

### 2. Make the ablations comparable — major

The main families use nested CV, but ablations at `code/model.py:247` reuse hyperparameters selected on the entire training dataset. Their outer validation outcomes therefore influenced the setting selection. The raw-target comparison at line 302 has the same issue and uses settings optimized for the log-target model.

Table III compounds this by placing the **nested** full-GB MAE ($257.38) alongside **fixed-setting** ablations. The Word report's matched fixed-setting full-GB value is $258.9, versus $257.9 without crime. This explains why Table III appears to favor crime while the matched comparison favors its removal. The matched value is documented in the Word/report builder; I did not independently regenerate it.

The table's “+ distances” and “+ distances, ZIP” models also contain crime: `make_model` defaults to `crime=True`. The labels hide this, while the unit-only variant explicitly disables crime. The approximately $32 improvement therefore cannot be presented as an isolated location effect. Moreover, the reported significance of reduced-location GB variants against the random forest changes both model family and feature set.

**Required:** within each outer training fold, select the full-model settings using only its inner folds, then apply those settings to each paired ablation. Alternatively tune each variant independently within that outer fold, clearly answering the different question of best achievable performance. Keep crime fixed across the location ladder, report its presence in every row, and compare each variant to its matched full GB partner. Tune raw and log targets separately for any claim that one is intrinsically superior; retain a same-setting comparison only as a labeled sensitivity analysis. Save paired predictions and fold IDs.

### 3. Lock model selection before using the test set — major

`code/model.py:281` chooses the comparison reference using test errors when the test file exists. Line 392 similarly chooses `main_best` from test errors, and line 575 saves that model. This conflicts with a clean account of selecting a model on training data and then evaluating it once.

The forest happens to win both CV and test here, and `TREE` is separately selected using CV. Consequently this finding does not prove that the reported forest prediction values were changed by test selection. It means the executable protocol permits test-driven model selection and the manuscript overstates its separation.

**Required:** select and persist the family, features, settings, comparisons, and decision thresholds from training-only evidence before test evaluation. Distinguish exploratory inspection from confirmatory testing. Evaluating several prespecified models on one test set is not itself improper; using that test to choose the delivered model is the issue.

### 4. Align uncertainty and hypothesis tests with the sampling structure — major

`boot_ci` at `code/model.py:277` resamples individual listings. The paper also applies Wilcoxon tests to per-listing CV errors, even though it recognizes building dependence when creating folds. Grouped splits do not make errors within a building independent, and overlapping CV training sets introduce further dependence.

Skewness of absolute errors alone does not justify signed-rank inference: its interpretation depends on the distribution of paired differences. It is not directly a test that two mean absolute errors are equal. The cited [Demšar paper](https://jmlr.org/papers/v7/demsar06a.html) concerns comparison across multiple datasets and does not establish validity for treating thousands of correlated rows from one dataset as independent replications. [SciPy's documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html) states the signed-rank null in terms of differences symmetric about zero.

**Required:** define the inferential population and whether performance weights listings or buildings. Report paired MAE differences with building-cluster resampling, discuss shared-fit uncertainty, and use repeated grouped evaluation or a suitable dependence-aware design when making algorithm-level claims. Consider spatial dependence as well. Prespecify the comparison family and a multiplicity procedure, or identify the p-values as exploratory. Do not treat p=.033 as decisive without those choices. Show effect size and practical relevance: the CV forest–GB margin is only about $2.

### 5. Account for outcome-based filtering before CV — major

`code/clean_listings.py:65` estimates rent-per-area thresholds using the complete training pull before outer splitting. Hence the CV sample construction depends on outcomes from all outer folds. Frozen test thresholds are a good safeguard, but do not make the complete CV workflow training-fold-only.

Excluding extreme rent/area combinations can also exclude precisely the unusual listings the proposed deal finder seeks. A prespecified restricted population can be defensible; it must be defined transparently and its performance must not be generalized to all rentals.

**Required:** separate eligibility rules from learned cleaning. Fit learned thresholds inside the outer training folds, document how evaluation eligibility is determined, and provide sensitivity results with less aggressive target-based exclusion. Report coverage and rejection rates. Do not silently remove difficult evaluation observations to improve reported performance.

Internal target-encoder cross-fitting and GB early stopping also use defaults without explicit building-group control (`code/model.py:137`, `:147`). Outer/inner grouped evaluation still protects their held-out folds, so this is not proof of direct outer-fold label leakage. It is an additional reason to narrow the claim that every internal validation operation respects buildings and to examine grouped alternatives.

### 6. Reframe the crime conclusions — major

`paper/main.tex:159` treats nonsignificance as support for “no accuracy” and discusses H1 as though a directional crime–rent association had been tested. Predictive feature removal is not a test of whether higher crime is associated with lower rents after adjustment. Neither SHAP nor partial dependence supplies a causal test.

The defensible current conclusion is: **“The tested agency-level crime features produced small observed changes in prediction error; these analyses did not detect an incremental predictive benefit.”** Demonstrating practical equivalence requires a prespecified meaningful margin and an appropriate interval/test. The full-model test difference is $0.3 with an interval from −$6.1 to $6.4; the distances-only interval is wider. Those are more informative than a categorical absence-of-effect assertion.

Crime ablations are on GB, while the selected predictor is a forest. Test removal in the selected family before claiming that its deployed version sacrifices no predictive accuracy. The recommendation to avoid unnecessary sensitive proxies may still be a defensible design choice. Describe resolution, pandemic-year data, and tourism denominators as plausible explanations, not established mechanisms. Qualify “latest complete year” as latest in the queried 2018–2025 data window (`code/crime_official.py:32`).

### 7. Establish the contribution against rental-specific prior work — major

The review mostly covers sale prices and foundational ML methods; its newest scholarly reference is from 2021. Assertions that published rental evaluations “often” split buildings need examples from rental-prediction studies, not only general leakage references.

Relevant recent work includes [Gyger et al., *Explainable spatial machine learning for hedonic real estate modeling*](https://onlinelibrary.wiley.com/doi/full/10.1111/1540-6229.70030), published in 2026, which studies rental prediction with spatial information and SHAP. This makes a broad novelty claim based on combining location, ML, and explanations insufficient. Another relevant search result is *Interpretable Machine Learning for the German residential rental market – shedding light into model mechanics*; its publisher blocked full-page access in this audit, so it is a reading lead rather than a fully reviewed source.

**Required:** build a comparison of rental studies covering target, geography, dataset scale, grouping, temporal/spatial validation, baselines, explanations, and renter-facing evaluation. Position this as a reproducible local case study unless new methodological or empirical evidence warrants more. Add a credible comparable-rent/local hedonic baseline and a random-vs-grouped split sensitivity study if leakage control is the central empirical contribution. A longer prospective evaluation is more valuable than adding many model families.

### 8. Validate the claimed renter benefit — major

The system identifies negative prediction residuals, not independently verified bargains. One global MAE threshold is neither a prediction interval nor a calibrated probability of good value. No renter study, listing adjudication, lease outcome, or precision-at-k evaluation establishes that the ranking improves decisions.

The manuscript itself identifies a likely per-bed rental. That admission is useful, but it also undermines the unqualified whole-unit target definition. Verify such cases instead of declaring their nature “almost certainly” from price alone. Changing dollar-gap sorting to percentage sorting does not by itself establish fairness.

**Required:** call these “listings for further review,” evaluate a manually adjudicated sample of flagged and unflagged listings, distinguish per-bed/short-term/whole-unit leases, and quantify ranking usefulness and false positives. If user benefit remains unevaluated, narrow the claim to a prototype. Use held-out calibrated uncertainty if probabilistic flags are desired, stating its assumptions. Explain any OOF estimate using that fold's fitted model: the current fallback explanations use the full-data model, which can differ from the model that produced the OOF estimate.

### 9. Produce a single reproducible evidence package — major

With a test file present, `model.py` writes test-only `final_results.csv`, `crime_comparison.csv`, `mae_by_group.csv`, `predictions.csv`, and `deals.csv`. The manuscript also contains CV confidence intervals, CV p-values, CV subgroup errors, and 426 CV deal flags. Those are not all retained in the default final outputs. `report/build_report.py` hardcodes many values; the LaTeX also embeds numbers directly. Thus a normal run does not leave a complete, readily auditable ledger for the paper.

**Required:** always persist CV and test results separately, including all candidate predictions, fold/group IDs, matched ablation outputs, exact parameters, seeds, versions, and data hashes. Generate manuscript tables from those artifacts. Supply a release tag or archival identifier, clear code/data licensing and redistribution documentation, and a clean-environment reproduction command. The repository URL was reachable during this audit; that alone does not verify that every local paper artifact is published. `paper/` was untracked at audit time.

## Editorial and presentation corrections

1. **Abstract:** soften significance, no-crime-benefit, and unseen-building assertions pending corrected analyses. Describe coverage as the provider's returned active listings within the query, not the entire rental market. State that this is a short-window local evaluation.
2. **Methods:** report exact search spaces and selected settings, seeds, missingness after cleaning, fallback baseline behavior, full feature sets, exclusion ordering, and distance anchor coordinates in a supplement. “All models learn log rent” is not literally true of the median baseline or dollar-averaging ensemble.
3. **Results:** separate fixed-setting from nested estimates; fix the crime-difference sign convention; add test RMSE and the within-10% metric to the main results table or supplement. Do not infer stability or noninferiority from a lower point estimate and overlapping intervals.
4. **Discussion:** `paper/main.tex:185` says forest/boosting ranking depended on evaluation sample, but both reported comparisons favor the forest. Say that the **margin** changed. MAE divided by median rent is not mean absolute percentage error or a typical individual's percentage error. “Accurate enough” requires a use-case benchmark.
5. **Explanations:** label exponentiated mean absolute SHAP values as a summary of model attribution magnitudes, not observed feature premiums. Correlated ZIP, coordinates, distances, and agency rates complicate attribution; PDP interventions can generate geographically impossible combinations. Include this limitation and consider conditional/ALE diagnostics where appropriate.
6. **References:** this was a targeted claim/source check, not complete bibliographic certification. Add persistent identifiers where available and independently verify all metadata and claim support. The Word report's Pope & Pope elasticity range (−.15 to −.35) differs from the [primary article's reported OLS elasticities](https://www.sciencedirect.com/science/article/pii/S0166046211001037), −.15 and −.39. Identify the exact specification rather than repeating a generic range. The LaTeX does not include that numerical claim.
7. **PDF:** Figures 1 and 2 have small labels at column width; replace code variable names with reader-facing labels, use vector figures, and enlarge text. The title occupies four lines, and reference 28 spills alone onto page six. Shorten the title and adjust float/layout choices. No obvious overlap or missing citation markers was seen.
8. **Submission readiness:** remove the bracketed acknowledgment instruction after the author confirms an accurate AI-use disclosure. The Word report still contains template prompts and a TODO video link; these are course-deliverable issues, separate from journal science. Apply the chosen journal's disclosure, anonymization, data, funding, and conflict-of-interest requirements once selected.

## Minimum evidence for reconsideration

1. A documented property-identity and timestamp audit, resolved aliases, and regenerated leakage checks.
2. A locked training-only selection protocol with correctly nested, matched ablations and separate raw/log tuning where claimed.
3. Dependence-aware paired effect intervals, clearly defined comparison families, and honest uncertainty language.
4. A new or demonstrably uncontaminated prospective evaluation, with a materially longer time window if temporal robustness is claimed.
5. Complete machine-readable CV/test evidence and automatically generated tables from a reproducible release.
6. Rental-specific literature positioning and either a validated renter use case or a narrower prototype claim.

The paper should then be rewritten around what those corrected experiments show. Copyediting the current conclusions alone would not resolve the editorial objections.
