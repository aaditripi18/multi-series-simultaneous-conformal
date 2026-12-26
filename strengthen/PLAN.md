# Exploratory validation on ten further panels, and robustness checks

Written on 2026-12-26, after the locked study and the runs of review/PLAN.md were finished and their results known.
This file, the source list and the rules below were fixed before any of the new data was downloaded.
Nothing here is part of PROTOCOL.md or LOCK.txt. No number or verdict of the locked study changes. Every result is reported, whichever way it goes.
The locked code in study/ is imported unchanged. All tests are descriptive and two-sided unless stated.

## U. Ten panels with no earlier contact

None of the sources below was downloaded, requested or examined in any pilot, development or study run of this project. Sources that were only requested and then not used (EIA-930, New York ISO, Birmingham car parks, Energi Data Service, SNOTEL, FRED-MD, vehicle trips, rideshare) are therefore excluded. Before this list was fixed, only the web addresses were tested. NOAA and electricity markets supplied other data to the study, from other networks and other publishers' files.

| Key | Source and content | Step | Seasonal periods |
|---|---|---|---|
| uscrn_solar | NOAA NCEI, US Climate Reference Network, solar radiation by station, 2022 and 2023 | hour | 24 |
| canada_flow | Environment and Climate Change Canada, daily mean river discharge, 2012 to 2022, 150 active stations drawn with seed 1 | day | 7 |
| groundwater | France, Hub'Eau, daily groundwater level, 2012 to 2022, 150 stations drawn with seed 1 | day | 7 |
| dwd_humidity | German Weather Service, relative humidity by station, 2022 and 2023, 120 stations drawn with seed 1 | hour | 24 |
| taxi | New York City TLC, yellow taxi pickups by zone, 2023 | hour | 24, 168 |
| nyc311 | New York City, 311 service requests by community board, 2015 to 2022 | day | 7 |
| npm | npm registry, downloads of 60 packages named in get_panels.py, 2019 to 2022 | day | 7 |
| stocks | S&P 500 members, daily closing price, 2013 to 2018, copy at github.com/plotly/datasets | day | 5 |
| ember_price | Ember, European wholesale electricity price by country, all years in the file, latest 12,000 hours | hour | 24, 168 |
| ieso_gen | Independent Electricity System Operator, Ontario, output by generator, 2022 and 2023 | hour | 24, 168 |

Reserves, used in this order when a source above cannot be downloaded or fails the size rule: smhi_flow (Swedish Meteorological and Hydrological Institute, daily discharge), citibike (New York, hourly trip starts by station, 2018), ecb_fx (European Central Bank, daily reference rates). A replaced source is named with the reason. No panel is removed or replaced because of its content or its results.

Counts are zero where nothing was recorded. Each panel is built by the unchanged rule of the study (pilot/cacheI.py, function save): series with less than 5% missing, last value carried forward, constant series dropped, near-duplicates dropped, at most 500 series, latest 12,000 steps, at least 750 steps and 20 series.

After the panels are built, their SHA-256 hashes and those of the code are written to HASHES.txt and committed. No model is fitted before that. The code is tested on development panels only.

Design: as in the study. Four forecasters, horizons 1 and 6, origins 40 to 60%, 400 runs. Methods: SCP, Static, Static + ACI, JANET (own), JANET (own+panel) with the panel mean, JANET with the 10% trimmed mean, SELC. Same k, W, alpha and delta.

Outcomes: validity (at most 12.5% bad steps on at least 8 of 10 panels and at most 11.5% on average, the condition of the study), calibration error, repeat rate, interval score, width.
Tests, for each horizon: Wilcoxon signed-rank over the 10 panels. One family of 11: calibration error against SCP; repeat rate and interval score against each of Static, Static + ACI, JANET (own), JANET (own+panel), JANET (trimmed). Holm correction, level 0.05, because with 10 panels the smallest possible two-sided p-value is 0.002 and 0.01 after correction is out of reach.
What the study leads us to expect at h = 1: SELC valid; better than SCP in calibration; fewer repeats than Static and JANET (own); no clear difference from either JANET with panel input. At h = 6: valid, repeats not clearly reduced.

## T. Computing time
Wall-clock time of each interval method on the errors of one run (ridge, h = 1, origin 50%), for the whole stream, one process, one thread, nothing else running, median of three repeats, on the ten new panels. All twelve methods of the study's ranking and the trimmed JANET. The time of the point forecaster is given separately.

## L. Preprocessing that uses only the training period
The study applied the missing-value rule to the whole record, and the near-duplicate and constant-series rules reached beyond the training period of early origins. Here, for each origin separately: less than 5% missing within the training period, not constant within it, near-duplicates by the correlation of changes within it, then the draw of 500 with the same seed. Gaps are filled forward only; a gap at the start of the record is filled from the first training value. No value of the evaluation period affects which series are used. All 29 study panels are rebuilt from the raw files. First check: the original rule must reproduce the locked panels exactly. Runs: 4 forecasters, 5 origins, horizons 1 and 6, methods SCP, Static, JANET (own), JANET (own+panel), JANET (trimmed), SELC. Reported: medians, number of series, share of filled outcomes in the evaluation period, the tests of the study recomputed for the four methods present (calibration against SCP; repeat rate and score against Static and both JANET versions; one-sided, Holm over these seven) beside the same seven tests on the study's own panels. The same is done for the ten new panels.

## S. Statistical robustness of the study's results (no new run)
- 95% percentile bootstrap intervals, 10,000 resamples, for the median over panels of the rate, repeat rate, width and score of the 12 methods, and for the median paired differences of the 13 primary tests. Panels are resampled; a second version resamples the 23 sources.
- Paired permutation test: 10,000 random sign flips of the panel differences, statistic the mean difference, one-sided as in the protocol, p = (1 + count)/(10,001). Scores on the log scale.
- Exact one-sided sign test.
- Holm correction over the 13 tests within each kind. The verdicts are those of the protocol and are not replaced. Agreement at 0.01 is counted.

## H. Repeated failures six steps ahead (h = 6)
Same scales, score, window and calibration as SELC; only the forecast g_t changes. All inputs are known at step t-6.
- long: the ridge inputs plus lags h+3 to h+11 and the means of the latest 48 and 168 log scores.
- fast: the ridge inputs, refitted every 20 steps on the latest 1000 pairs.
- onestep: the ridge inputs plus the log scores of the one-step forecaster of the same kind at steps t-6, t-7, t-8 and their latest 24-step mean. These errors are more recent than the six-step errors, which were forecast six steps earlier.
- lgbm: LightGBM with the ridge inputs (as in posthoc/PLAN.md).
- lgbm_all: LightGBM with the inputs of ridge, long and onestep.
Outcomes: rate, repeat rate, interval score, and the repeat rate at lag h, the share of bad steps followed by a bad step h steps later. Theorem 2 concerns the rate given the information at t-h, which includes the step h earlier but not the steps between. Lag-h repeats are also computed from the saved study results for SCP, Static, both JANET versions and SELC, at both horizons.
Each variant is compared with SELC on repeat rate and score, Wilcoxon over the 29 panels, Holm over the ten tests. The same five variants are run on the ten new panels, so that a gain found on the 29 can be checked on data that did not suggest it.

## Notes added after the downloads and before any model was fitted to the new panels (2026-12-26)
- npm failed the size rule: 55 of its 60 series were near-duplicates and 4 remained. It was replaced by the first reserve, smhi_flow (daily discharge, 2012 to 2022, 150 stations with records over that period drawn with seed 1).
- taxi: the monthly files could not be read on this computer. The same 2023 trip records were taken as hourly counts from the city's open data service (dataset 4b4i-vvec).
- nyc311: the counts come from two datasets, 76ig-c548 up to 2019 and erm2-nwe9 from 2020.
- groundwater: the service lists at most 20,000 stations, and the draw was made from those.
- dwd_humidity: 2022 and 2023, latest 12,000 hours, as for every hourly panel.
- The study's build rule applied to the raw files gave back all 29 locked panels exactly.
- Code was tested on the development panel usgs_co only.
- Added check, from a re-reading of the proofs: the first W ratios use constants computed from the first W scores. Theorem 2 therefore applies exactly only when the window no longer contains them, from step 2W+h of the stream on. The bad-step and repeat rates of the study methods are also computed on those steps alone, from the saved misses.

## Notes added during the runs (2026-12-26)
- Section L, METR-LA: with the missing-value rule applied to the training period only, no series has less than 5% missing at the origins 40, 45, 50 and 55%, because of an outage near the start of this short record. The 32 runs at those origins cannot be made and are logged as FAIL. Only the origin 60% (118 series, 8 runs) is available. The rule was not changed. The panel value is the mean of those 8 runs.
