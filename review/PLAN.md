# Exploratory runs after the pre-submission review

Written on 2026-12-26, before any run below was started. The locked study and its verdicts were known.
Nothing here is part of PROTOCOL.md or LOCK.txt, and no verdict or number of the locked study changes. Every result is reported, whichever way it goes.
Panels, forecasters, origins, tolerance rule and window are those of the study unless stated. The locked code in study/ is imported unchanged. Runs of SELC, JANET (own), JANET (own+panel) and Static must equal the saved ones.
Values are averaged over forecasters and origins within a panel. The tests are two-sided Wilcoxon signed-rank tests over panels, descriptive only, with a Holm correction within each table.

## R1. JANET with a robust shared input (h = 1 and 6)
JANET (own+panel) with the panel mean of the past scaled errors replaced by: the panel median; the mean after removing the largest and smallest 10% of the series; the (k+1)-th largest value. Everything else as in study/methods.py. Each is compared with SELC on calibration error, repeat rate and interval score.

## R2. Sensitivity (h = 1)
SCP, Static, JANET (own), JANET (own+panel) and SELC with one setting changed at a time: alpha 0.05, 0.20; delta 0.05, 0.20; tolerance k halved, doubled (rounded, at least 1); W 250, 1000 (or a third of the stream where that is shorter). Alpha, delta and W also change k through its rule. The target of the bad-step rate is delta.

## R3. Adaptive SELC (h = 1 and 6)
SELC with the level of its quantile updated as in ACI, step 0.01. (a) finite radius, 1.5 times the largest ratio of the window, as in Static + ACI. (b) the literal variant of Proposition A.1 with infinite radii (h = 1); its bad-step rate and share of infinite radii are reported.

## R4. Own-history scale without whole-step calibration (h = 1 and 6)
Each series calibrated separately on errors divided by the scale H of SELC: (a) without a forecast, (b) with a forecast of the shared level, taken as the median scaled error of the step, as in the existing per-series row.

## R5. MultiDimSPCI and an ellipsoid (h = 1 and 6)
(a) Panels with at most 100 series. Signed errors, covariance from the second half of the training period, eigenvalues below 0.001 removed as in the paper. Score: squared Mahalanobis distance. Ellipsoid: conformal quantile of the last W scores. MultiDimSPCI: quantile of the next score from a quantile regression forest on past scores (24 consecutive lags and the lags of SELC), trained on the latest W pairs, 50 trees, at least 10 pairs per leaf, refitted every 100 steps; lower level beta = 0. Reported: share of steps outside the region, how often such a step follows another, and the box that contains the ellipsoid, judged by the k-miss rule, its width and its interval score.
(b) All panels. The same quantile forest applied to the score S_t of SELC. This keeps the step score and the scales and replaces "forecast, ratio, conformal quantile" by a direct quantile forecast.

## R6. Neural forecaster (h = 1 and 6)
A global multilayer perceptron on a look-back window with the last value subtracted (two hidden layers of 128 units, 60,000 training pairs, 10 epochs, Adam). SCP, Static, JANET (own), JANET (own+panel) and SELC on its errors.

## R7. Out-of-sample errors for the scales (h = 1)
In the study the scales are fitted on errors in the second half of the training period, on which the point forecaster was also trained. Here those errors come from a forecaster trained on the first half only. SCP, Static, JANET (own), JANET (own+panel) and SELC.

## R8. Time shift in the main runs (h = 1)
The misses of SCP, with every series shifted circularly by its own random offset. Share of steps with more than k misses.

## From the saved study results, no new run
Friedman test and mean ranks for the repeat rate; median interval widths relative to SCP; calibration error with the absolute value taken in each run before averaging; number of series used per run.
