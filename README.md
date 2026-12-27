# Shared-error-level conformal calibration for multi-series forecasting

Protocol, code and results for the paper *Shared-Error-Level Conformal Calibration for Controlling Simultaneous Coverage Failures in Multi-Series Forecasting*.

The protocol was written under an earlier title of the paper, *Missing Together: Simultaneous Coverage Failures in Multi-Series Forecasting and a Calibration Method That Repairs Them*. `PROTOCOL.md` is locked and keeps that title. The archived versions up to 1.4.0 also carry earlier titles. The study and its results are the same.

When many series are forecast together, prediction intervals that are correct for each series can still miss for many series in the same time step. This repository measures such bad steps on 29 public panels and tests shared-error-level calibration (SELC). SELC reduces each time step to one score, forecasts that score from its past, and calibrates the ratio of the two.

## Results of the locked study

1,160 runs: 29 panels, 4 point forecasters, 5 forecast origins, 2 horizons. Values are medians over the 29 panels, one step ahead. The target bad-step rate is 10%.

| Method | Bad steps | A bad step follows a bad step | Interval score, relative to static |
|---|---|---|---|
| Split conformal, one interval per series | 20.3% | 56.9% | 0.937 |
| Static whole-step calibration | 10.7% | 41.9% | 1.000 |
| JANET, own history | 10.0% | 28.7% | 0.843 |
| JANET, own and panel history | 10.0% | 15.8% | 0.851 |
| SELC (proposed) | 9.8% | 15.8% | 0.841 |

| Claim fixed in advance | Verdict |
|---|---|
| Validity: at most 12.5% bad steps on at least 80% of panels, mean at most 11.5% | passed (29 of 29 panels) |
| C1. Better calibrated than seven methods without whole-step calibration | supported |
| C2. Fewer repeated bad steps and a lower interval score than static calibration | supported |
| C3. The same against JANET with own history | supported |
| C4. The same against JANET with own and panel history | **not supported** (Holm-adjusted p = 0.059) |

All baselines are our own implementations of the published methods.

## Contents

| Path | Content |
|---|---|
| `PROTOCOL.md` | Protocol fixed before the study (not registered publicly), including the history of the earlier tests |
| `LOCK.txt` | SHA-256 hashes of the protocol, guarantee, code, package list and 29 panels, written before the first run |
| `study/GUARANTEE.md` | Bound on the bad-step rate, with assumptions and proofs |
| `study/` | Methods, forecasters, runner, analysis and tests, unchanged since the lock |
| `panels/` | Scripts that download the sources and build the 29 panels |
| `results/study_runs.csv.gz` | Results of all 1,160 runs for all 17 methods |
| `results/study_analysis.txt` | Full output of the analysis fixed in the protocol |
| `posthoc/` | Exploratory diagnostics made after the study (Appendix D of the paper). Not part of the protocol or of `LOCK.txt` |
| `results/posthoc_runs.csv.gz` | Results of the diagnostics for all 1,160 runs |
| `results/posthoc_panels.csv`, `results/posthoc_summary.json` | The same by panel, and the correlations and tests |
| `review/` | Further exploratory runs made after the study (Section 5.6, Appendix D.3 and Supplementary Notes 1, 3 and 4). Not part of the protocol or of `LOCK.txt` |
| `results/review_runs.json.gz` | Results of these 1,450 runs |
| `results/review_panels.csv`, `results/review_summary.json` | The same by panel, and the medians and tests |
| `strengthen/` | Exploratory validation on ten new panels, preprocessing on the training period only, six-step variants and further statistical tests (Sections 5.2, 5.5 and 5.7, Appendix D.4 and Supplementary Notes 2 and 5). Not part of the protocol or of `LOCK.txt` |
| `results/strengthen_runs.csv.gz` | Results of these runs |
| `results/strengthen_panels.csv`, `results/strengthen_summary.json` | The same by panel, and the medians and tests |
| `results/strengthen_stats.json`, `results/strengthen_warmup.json`, `results/strengthen_timing.json` | Bootstrap intervals, permutation and sign tests; the warm-up check; computing times |
| `checks/` | Tests of JANET and MultiDimSPCI against literal versions of the published algorithms, the comparison with the public MultiDimSPCI code, and a repeated timing of SELC and JANET (own). Made after the study |
| `results/multidimspci_check.json`, `results/timing_check.json` | Results of the last two |
| `STUDY_RESULTS.md` | Short summary of the verdicts |
| `ENVIRONMENT.txt` | Package versions (Python 3.12.10, CPU only) |

In the code, `main` is SELC, `scp` is split conformal, and `janet_own` and `janet` are the two versions of JANET.

## Reproduce the analysis

This needs no data download and takes about a minute.

```
pip install -r ENVIRONMENT.txt --extra-index-url https://download.pytorch.org/whl/cpu
python results/unpack_results.py
python study/analyse.py study
```

The output is the same as `results/study_analysis.txt`.

## Exploratory diagnostics

These were planned and computed after the results of the locked study were known. `posthoc/PLAN.md` was written before any of them was computed. They change no verdict.

```
python posthoc/summary.py
```

This recomputes the correlations and tests from `results/posthoc_runs.csv.gz`. To repeat the runs themselves, rebuild the panels and repeat the study as described below, then run `python posthoc/diagnostics.py` (about 26 minutes with eight processes). It needs the per-run files written by `study/run_study.py`. The files made by `unpack_results.py` do not contain the misses of each step, which it uses for its check.

Main findings: the spread of the ratio of score to forecast is not related to the distance of the bad-step rate from 10%. Ridge has a better interval score than simple smoothing. A boosted-tree forecast shows no significant difference one step ahead and has fewer repeated failures six steps ahead.

## Further exploratory runs after the study

`review/PLAN.md` was written before any of these runs, and `review/PLAN_HASH.txt` has its hash. The locked code is imported unchanged, and all 1,160 runs that repeat study settings equal the saved results. The plan named a Holm correction within each table. The paper corrects within each block of tests.

```
python results/unpack_results.py
python results/unpack_review.py
python review/summary.py
```

This recomputes the medians and tests from the saved runs. To repeat the runs, rebuild the panels and repeat the study as described below, then run `python review/runs.py` (about 70 minutes with ten processes).

Main findings: JANET with a trimmed mean or a high order statistic as its panel input performs as well as SELC one step ahead. SELC stays close to its target at other levels, tolerances and windows. If the tolerance is doubled, split conformal intervals are sufficient on most panels.

## Ten new panels and robustness checks

`strengthen/PLAN.md` and the source list were committed before any of the new data were downloaded, and `strengthen/HASHES.txt` has the hashes of the plan, the code and the ten panels, committed before a model was fitted to them. Two sets of notes were added to the plan later and are dated there, so its present hash differs from the listed one; the listed version is in the commit history. The locked code is imported unchanged.

```
python strengthen/summary.py
```

This recomputes the medians and tests from `results/strengthen_runs.csv.gz`. To repeat the runs, rebuild the panels and repeat the study as described below, then:

```
python strengthen/get_panels.py uscrn_solar canada_flow groundwater dwd_humidity taxi nyc311 smhi_flow stocks ember_price ieso_gen
python strengthen/build_panels.py new uscrn_solar canada_flow groundwater dwd_humidity taxi nyc311 smhi_flow stocks ember_price ieso_gen
python strengthen/build_panels.py raw nn5 usgs_or usgs_pa webtraffic METR-LA PEMS-BAY aqs_42101 aqs_42602 aqs_WIND beijing london meteo opsd_load opsd_res pedestrian bdg_elec bdg_chw m5 covid cta crime crypto fx tides buoys asos bikeshare subway rivers
python strengthen/runs.py U
python strengthen/runs.py L
python strengthen/runs.py H
python strengthen/runs.py T
python strengthen/robust_stats.py
python strengthen/after_warmup.py
```

The parts are: `U` the ten new panels, `L` preprocessing on the training period only, `H` other forecasts six steps ahead, `T` computing time. The last two scripts need the per-run files of the study.

Main findings: on the ten new panels, one step ahead, the median bad-step rate is 9.6% for SELC and 19.9% for split conformal, and the median repeat rate 16.9% and 59.5%. SELC has a slightly lower repeat rate than JANET with panel input there; the 29 panels of the study showed no such advantage, and claim C4 stays unsupported. Six steps ahead 61.5% of the bad steps of SELC are followed by another, and none of five other forecasts removes this clustering. Preprocessing on the training period only leaves the conclusions unchanged. A permutation test agrees with the Wilcoxon test on 12 of the 13 primary comparisons one step ahead; it does not support the interval-score part of C3 at the 0.01 level (adjusted p = 0.012).

METR-LA has 8 of 40 runs in part `L`, because an outage leaves no eligible series at the other origins.

## Run the tests

```
python study/test_methods.py
python study/check_guarantee.py
python checks/test_closest_baselines.py
```

18 of the 19 tests in `test_methods.py` run from this repository. The other one, `test_same_as_the_code_of_the_locked_pilot`, compares the methods with earlier pilot code on a development panel. Neither is included here, so it stops with an import error.

In `checks/test_closest_baselines.py`, the tests on the COVID-19 panel need the rebuilt panel and the per-run files (`results/unpack_results.py` and `results/unpack_review.py` unpack those). The other tests use simulated data.

To repeat the comparison with the public MultiDimSPCI code (https://github.com/hamrel-cxu/MultiDimSPCI, commit 2b22e47), rebuild the panel and run:

```
python checks/compare_multidimspci.py export covid covid.npz
python checks/compare_multidimspci.py run covid.npz PATH_TO_MULTIDIMSPCI results/multidimspci_check.json
```

The second command needs an environment with that code's packages (numpy 1.26 and sklearn-quantile). The step scores are equal to rounding error. The radii differ because the quantile forest there has other settings.

## Rebuild the panels and repeat the study

The panel data are not copied here. Run these commands from the repository root:

```
bash panels/get_discovery.sh
python panels/get_era5_wind.py
python panels/build_discovery.py nn5 usgs_or usgs_pa webtraffic METR-LA PEMS-BAY aqs_42101 aqs_42602 aqs_WIND beijing london meteo opsd_load opsd_res pedestrian
for p in bdg_elec bdg_chw m5 covid cta crime crypto fx tides buoys asos bikeshare subway rivers; do python panels/get_confirmation.py $p; done
python panels/build_confirmation.py bdg_elec bdg_chw m5 covid cta crime crypto fx tides buoys asos bikeshare subway rivers
python panels/check_hashes.py
python study/run_study.py
```

`run_study.py` starts only if every file matches `LOCK.txt`. Some sources revise their records. A panel rebuilt from revised records has a different hash, and `check_hashes.py` names it. The study took about 80 minutes with eight processes on a laptop processor.

## Licence

The code is under the MIT licence (`LICENSE`). The data belong to their providers and are subject to their terms.
