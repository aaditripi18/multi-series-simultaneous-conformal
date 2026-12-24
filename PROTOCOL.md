# Study protocol

**Status: LOCKED, 24 December 2026. Approved by the first author. No study run was started before the lock.**

**Title:** Missing Together: Simultaneous Coverage Failures in Multi-Series Forecasting and a Calibration Method That Repairs Them
**Authors:** Aaditya Tripathi (first author); second author, VIT faculty (name and affiliation to be added in the manuscript)
**Target:** Knowledge-Based Systems, then Neurocomputing, both on the subscription route

## 1. Question

Many series are often forecast together, each with a 90% prediction interval. Do the misses bunch in the same time step, so that a guarantee on the number of simultaneous misses is broken? Does calibrating whole time steps, with a forecast of the shared error level, repair this at a competitive width?

## 2. Definitions

- Panel: d series observed at the same time steps. Errors are absolute forecast errors, divided by each series' mean error on the second half of the training part. Series with no error there are dropped.
- Interval level: alpha = 0.10. Allowed rate of bad steps: delta = 0.10.
- k: the 90% quantile of the Beta-Binomial(d, W+1-r, r) law with r = ceil((W+1)(1-alpha)).
- **Bad step:** more than k of the d series are missed at that step. A valid method has at most 10% bad steps. All methods are judged at the same k.
- Calibration window: W = min(500, one third of the stream).

## 3. Method

At step t, using outcomes up to step t-h only:

1. Scale each series' error by its predicted size. This is a ridge regression on the series' own past error sizes, fitted once on the training part.
2. Take the (k+1)-th largest scaled error of each past step as that step's score.
3. Forecast the score for step t with a ridge regression on past scores. It is refitted every 100 steps on past data.
4. Calibrate the ratio of score to forecast over the last W available steps.

Theory: `study/GUARANTEE.md` (Theorems 1 and 2, Propositions 1 to 3). Its assumptions are repeated in the paper next to each result.

**This main method (`main`) differs from the version tested in the pilots (`pilot`).** Step 1 used a fixed time-of-day or day-of-week scale in the pilots. The change was made on the 7 development panels on 24 December 2026, after the baseline JANET, whose scales depend on each series' history, gave narrower intervals than `pilot` there. `main` has not been run on any of the 29 study panels. `pilot` stays in the study as an ablation and its results are always shown.

## 4. Baselines

| Key | Method | How it is adapted |
|---|---|---|
| `scp` | Split conformal prediction | one rolling window per series |
| `aci` | Adaptive conformal inference (Gibbs and Candes, 2021) | per series, step size 0.01 |
| `tod`, `tow` | Conformal intervals scaled by time of day and time of week | equal to each other on panels with one seasonal period; on daily panels the period is the week |
| `static` | Whole-step calibration without a forecast | the same as JANET with constant scales, one horizon step and the series as dimensions |
| `janet_own` | JANET (English et al., 2025), history-dependent scales | each scale uses the series' own past errors |
| `janet` | JANET, history-dependent scales | each scale also uses the panel's mean past error |
| `cojer` | CoJER (Blain et al., 2025) | pooled window scores as calibration set, the d series as test points, 1000 + 1000 Monte Carlo draws |
| `batchpi` | Batch PI for a quantile (Lee et al., 2025) | same pooling, exact rank law |
| `wtqa` | W-TQA (Tu and Giesecke, 2026) | each series in turn is the target; peers' scores come from the latest available step, because the peers' current outcomes are not known when all series are forecast together; bandwidth 0.6, step size 0.01 as published |

Ablations and references, not part of any claim: `static_season`, `static_aci`, `pilot`, `pilot_series`, `maxall`, and `wtqa_peer`. The last is W-TQA in its published setting, which sees the peers' current outcomes and so uses information no other method has.

Adaptive methods that call for an infinite radius use a finite one: 1.5 times the window maximum for `aci` and `static_aci`, and the largest peer score for `wtqa` as published. All implementations are tested in `study/test_methods.py`. `aci`, `batchpi`, `cojer` and `wtqa` are checked there against slow, literal versions of the published algorithms.

These are our own implementations, not the authors' code. The paper says so.

## 5. Data

**29 study panels from 23 sources.** Each was built by one fixed rule: less than 5% missing values, last value carried forward, constant and near-duplicate series removed, at most 500 series, at most the last 12,000 steps. No panel may be removed.

**15 discovery panels** (used in gate I): nn5, usgs_or, usgs_pa, webtraffic, METR-LA, PEMS-BAY, aqs_42101, aqs_42602, aqs_WIND, beijing, london, meteo, opsd_load, opsd_res, pedestrian.

**14 confirmation panels** (used in gate J; source list fixed before download): bdg_elec, bdg_chw, m5, covid, cta, crime, crypto, fx, tides, buoys, asos, bikeshare, subway, rivers.

**7 development panels**, used for design and debugging, never reported as evidence: electricity, traffic, solar, aqs_44201, aqs_88101, usgs_co, windfarms. Three of them share a source with study panels (two EPA panels, one USGS panel).

Sources with several study panels: EPA (3), USGS (2), OPSD (2), the METR-LA and PEMS-BAY release (2), Building Data Genome (2).

## 6. Design

- Forecasters: ridge per series, global N-Linear, global LightGBM, last value.
- Horizons: h = 1 (primary) and h = 6 steps (secondary).
- Origins: training ends at 40, 45, 50, 55 or 60% of each panel. The origin number is also the random seed.
- Total: 29 x 4 x 2 x 5 = 1,160 runs.
- **Unit of analysis: the panel.** Results are averaged over forecasters and origins first. Origins overlap in time, so they are not counted as independent.

## 7. Outcomes

Primary:
1. **Calibration error:** the absolute difference between the bad-step rate and 0.10.
2. **Repeated bad steps:** how often a bad step follows a bad step.
3. **Interval score** (Winkler, level 0.10): median over series of the ratio to `static`, on the log scale.

Secondary: average coverage, longest run of bad steps, share missed in the worst 1% of steps, interval width (same ratio as outcome 3), all results at h = 6, and results by forecaster.

The pilots used the mean width over all series. Two panels each contain one series that grew more than 10,000-fold, which makes that mean meaningless, so the median ratio replaces it. This was decided after seeing the pilot widths.

## 8. Tests and claims

All primary tests use h = 1 and one-sided Wilcoxon signed-rank tests over the 29 panels. The 13 tests below form one family. Holm-adjusted p must be below 0.01, and the median difference must favour `main`.

- **V, validity:** `main` has at most 12.5% bad steps on at least 80% of panels, and at most 11.5% on average.
- **C1:** V holds, and `main` has a smaller calibration error than each of `scp`, `aci`, `tod`, `tow`, `cojer`, `batchpi` and `wtqa` (7 tests).
- **C2:** V holds, and `main` has fewer repeated bad steps and a lower interval score than `static` (2 tests).
- **C3:** the same against `janet_own` (2 tests).
- **C4:** the same against `janet` (2 tests).

Each claim is reported as SUPPORTED or NOT SUPPORTED, as computed by `study/analyse.py`. The wording of the verdicts is not changed. The paper may say it improves on JANET without qualification only if C3 and C4 are both supported. If only one is, the paper names that version and reports the other as not supported.

Also reported: Friedman tests over 12 methods for calibration error and interval score, with Nemenyi critical differences at 0.05, and the rank-biserial effect size for every Wilcoxon test.

Sensitivity analyses, none of which changes a verdict: one value per data source (23), discovery panels only, confirmation panels only.

**What the development panels suggest** (7 panels, too few to reach p < 0.01):

| h = 1, median over panels | `main` | `pilot` | `janet_own` | `janet` | `static` |
|---|---|---|---|---|---|
| Bad steps | 10.1% | 10.2% | 10.5% | 10.1% | 10.9% |
| Repeated bad steps | 16% | 19% | 47% | 23% | 50% |
| Interval score, relative to `static` | 0.73 | 0.83 | 0.73 | 0.83 | 1.00 |

`main` was better than `janet_own` on both outcomes on 7 of 7 panels, though its median gain in interval score was only 2%. Against `janet` it had fewer repeats on 5 of 7 and a lower score on 4 of 7. **C4 may well not be supported.** At h = 6 the advantage in repeated bad steps mostly disappears.

## 9. What was already known before this protocol

The study is not blind for every method. At h = 1 and the 50% origin, with ridge, LightGBM and last value, these were already run on all 29 panels: `scp`, `tod`, `static`, `static_season`, `pilot`, `pilot_series`, `maxall`, and a close version of `aci`.

Never run on a study panel: `main`, `janet`, `janet_own`, `cojer`, `batchpi`, `wtqa`, `wtqa_peer`, `static_aci`, `tow`, the N-Linear forecaster, h = 6, and the other four origins.

**Full search history.** This topic came out of ten pre-registered gates on several topics. All are disclosed in the paper.

| Gate | Topic | Result |
|---|---|---|
| 1 (A) | Estimating scores on unseen groups without group labels | Failed, 2 of 3 bars passed |
| 2 (A, retest) | The same on unused data | Failed, 2 of 4 |
| 3 (B) | Boosting that tolerates missing features | Failed, 2 of 4 |
| 4 (C) | Abstention thresholds on unseen groups | Failed, 0 of 2 |
| 5 (D) | More groups or more rows | Failed, 0 of 2 |
| 6 (E) | File-order structure in public datasets | Failed, 2 of 4 |
| 7 (F) | Stability of SHAP rankings, first test | Failed, 6 of 7 |
| 8 (G) | Stability of SHAP rankings, false alarms | Failed, 5 of 7 |
| 9 (I) | **This topic**, 15 discovery panels | Failed, 6 of 7 (seasonal intervals p = 0.0013, bar 0.001) |
| 10 (J) | **This topic**, 14 confirmation panels, same bars and code | Passed, 7 of 7 |

## 10. Running and reproducing

- CPU only. AMD Ryzen AI 7 350, 31 GB memory, Windows 11, Python 3.12.10. Package versions are in `ENVIRONMENT.txt`.
- Eight processes, one numerical thread each; LightGBM uses two threads in deterministic mode.
- Random seeds: the origin number (0 to 4) for forecasters, 0 for the Monte Carlo draws of `cojer`.
- Two separate processes gave identical output for every method on a development panel.
- Expected time: about 2 to 4 hours, estimated from the development runs. Limit: 24 hours.
- `python study/run_study.py` runs everything and can be resumed. It refuses to start if `LOCK.txt` is missing or any locked file has changed. `python study/analyse.py study` computes every test, and stops if any run is missing.
- A failed run is named and repeated. If a bug must be fixed, the fix, its date, its reason and the affected results are added to an amendments section, and every affected run is repeated.
- Code and panel-building scripts are released with the paper. Raw data are linked, not copied, where a licence does not allow copying.

## 11. Locking

After approval, `study/lock.py` writes the SHA-256 hashes of this file, the guarantee, all study code, the package list and all 29 study panels to `LOCK.txt`. Only then can the study start.

## 12. Amendments

None.
