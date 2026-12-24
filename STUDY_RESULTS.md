# Results of the locked study

24 December 2026. 1,160 of 1,160 runs finished, none failed, no panel removed. Locked files unchanged. Full output: `results/study_analysis.txt`. No amendments.

| Claim | Verdict |
|---|---|
| V. The main method is valid | PASS: 29/29 panels at 12.5% bad steps or less, mean 9.7% |
| C1. Better calibrated than the seven interval methods without whole-step control | SUPPORTED |
| C2. Fewer repeated bad steps and lower interval score than static whole-step calibration | SUPPORTED |
| C3. The same against JANET with own history | SUPPORTED |
| C4. The same against JANET with own and panel history | NOT SUPPORTED (Holm p = 0.059 for both outcomes) |

Wording required by the protocol: the paper names the JANET version it improves on (own history) and reports the other as not supported.

Median gain in interval score over JANET with own history is 0.8%; the gain in repeated bad steps is 14.8 points. With only the 15 discovery or only the 14 confirmation panels, that interval-score test does not reach 0.01 after Holm (0.0101 and 0.044).

At h = 6 (secondary), the test on repeated bad steps passes only against JANET with own history.
