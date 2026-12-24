# Exploratory diagnostics (post hoc)

Written on 2026-12-24, after the locked study was finished and its results were known, and before any diagnostic below was computed.
Nothing here is part of PROTOCOL.md or LOCK.txt. No verdict, table or number of the locked study depends on it. All results are reported whatever they show.

The study saved the metrics of every run, not the series S_t and g_t. Both are recomputed with the locked code (study/methods.py, study/forecasters.py, study/data.py).
Check: bad-step rate, repeat rate and interval score of SELC must equal the saved values in every run.

Runs: 29 panels x 4 forecasters x 5 origins x horizons 1 and 6. Values are averaged within a panel before any comparison.

## D1. Forecast dispersion and failures
- Dispersion: standard deviation of log(S_t/g_t) over the evaluated steps. It contains the forecast error and the unpredictable part of S_t, so it is an upper proxy for the quantity in Proposition 1.
- Persistence: correlation of log(S_t/g_t) with its value h steps earlier. This is what remains predictable after the forecast.
- Outcomes: bad-step rate minus 0.10, its absolute value, repeat rate.
- Across panels: Spearman correlation of each measure with each outcome for SELC, h = 1 (primary) and h = 6.
- Within panels: the same scales without a forecast (g = 1, which is JANET (own)) against SELC. Spearman correlation between the fall in each measure and the fall in the repeat rate.

## D2. Predictors of the shared error level
Same scales, score, window and calibration; only g_t changes. All use log scores up to step t-h, the same clipping range and the same added constant as SELC. No setting is tuned.
- none (g = 1); ridge (SELC); exponentially weighted average, weight 0.3; rolling median of 24 steps; LightGBM with the ridge's inputs, refit schedule and training pairs (200 trees, 31 leaves, learning rate 0.05, the settings of the study's point forecaster).
- Reported: bad-step rate, repeat rate, interval score relative to Static, root mean squared error of the log forecast on the evaluated steps and on the training pairs (ridge and LightGBM), run time of the forecast.
- Ridge against each alternative on repeat rate and interval score: panels better, median difference, two-sided Wilcoxon signed-rank p, Holm over the eight comparisons of a horizon. Descriptive only.
