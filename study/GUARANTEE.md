# Coverage guarantee for whole-step calibration with a shared-error forecast

## 1. Setting

At step t a panel of d series is forecast h steps ahead. A_{i,t} >= 0 is the scaled absolute error of series i. F_s is the information available after step s. The radius for step t may use F_{t-h} only.

- H_{i,t} > 0: scale of series i, F_{t-h}-measurable. In the main method it is a regression of the series' error size on its own past error sizes, fitted once on the training part. In the pilot version it is a time-of-day or day-of-week scale fixed from the training part.
- g_t > 0: forecast of the shared error level, F_{t-h}-measurable.
- k: number of misses allowed in one step, fixed in advance. beta = k/d.
- delta: target rate of bad steps. W: calibration window.

A **bad step** is a step with more than k missed series.

**Method.** S_t is the (k+1)-th largest of A_{1,t}/H_{1,t}, ..., A_{d,t}/H_{d,t}. R_t = S_t/g_t. q_t is the ceil((W+1)(1-delta))-th smallest of the W latest available values R_{t-h-W+1}, ..., R_{t-h}. The radius of series i is g_t H_{i,t} q_t. We take W >= (1-delta)/delta so that this order statistic exists.

**Lemma 1 (reduction).** Step t is bad if and only if R_t > q_t.
*Proof.* Series i is missed iff A_{i,t}/H_{i,t} > g_t q_t. More than k entries exceed a number x iff the (k+1)-th largest entry exceeds x. So the step is bad iff S_t > g_t q_t. QED

The lemma holds for every realisation. Nothing is assumed about how the d series depend on each other, here or below. The dependence between series is absorbed into the single number S_t.

## 2. Marginal guarantee

**Theorem 1.** For any joint law of the errors, with h = 1,

P(step t is bad) <= delta + (1/(W+1)) * sum_{j=1..W} TV( R , R^(j) ),

where R = (R_{t-W}, ..., R_t), R^(j) is R with the entries R_{t-j} and R_t exchanged, and TV is total variation distance. If R is exchangeable, the sum is zero and P(bad) <= delta. If in addition the entries are almost surely distinct, P(bad) >= delta - 1/(W+1).

*Proof.* By Lemma 1 a bad step is a miss of split conformal prediction with scores R_{t-W}, ..., R_{t-1} and test score R_t. The bound is Theorem 2 of Barber, Candes, Ramdas and Tibshirani (Annals of Statistics, 2023) with equal weights. Under exchangeability the rank of R_t among the W+1 values is uniform when there are no ties, so P(bad) = 1 - ceil((W+1)(1-delta))/(W+1), which lies in [delta - 1/(W+1), delta]. QED

**When exchangeability is plausible.** For static calibration (g_t = 1 and H_{i,t} constant in t) it follows if the error vectors of different steps are exchangeable, whatever the dependence inside a step. With a forecast g_t or a history-based scale it does not follow automatically, because these are computed from earlier steps. It is then an assumption on the ratios R_t. Theorem 2 avoids it.

## 3. Guarantee given the past, with drift

Let p_t = P(step t is bad | F_{t-h}), and F_s(x) = P(R_s <= x | F_{s-h}).

**Assumption A (forecastable shared error).** There is a distribution function G, fixed before the calibration window opens (measurable with respect to the information used by the first window entry), such that eps_s = sup_x |F_s(x) - G(x)| is small for the window steps and for step t. In words: after division by the forecast, the shared error level has nearly the same conditional law at every step. G need not be known, need not be continuous, and may differ from one t to another.

**Theorem 2.** Let ebar_t be the mean of eps_s over the W window steps. For every eta in (0,1) and every constant e >= 0, with u = sqrt( h log(1/eta) / (2W) ),

P( p_t > delta + u + e + eps_t  and  ebar_t <= e ) <= eta.

So with probability at least 1 - eta - P(ebar_t > e), the bad-step probability given the past is at most delta + u + e + eps_t.

*Proof.* Condition on the information available before the window. Put r = u + e. If delta + r >= 1 there is nothing to prove. Otherwise let x* = inf{x : G(x) >= 1 - delta - r}, which is fixed given that information. q_t is F_{t-h}-measurable, so Lemma 1 gives p_t = 1 - F_t(q_t) <= 1 - G(q_t) + eps_t. If p_t > delta + r + eps_t then G(q_t) < 1 - delta - r, hence q_t < x*. At least a share ceil((W+1)(1-delta))/W >= 1 - delta of the window values are <= q_t < x*, so (1/W) sum 1{R_s < x*} >= 1 - delta. The left limit satisfies G(x*-) <= 1 - delta - r, and P(R_s < x* | F_{s-h}) <= G(x*-) + eps_s, because sup-distance also bounds left limits. Therefore

(1/W) sum_s [ 1{R_s < x*} - P(R_s < x* | F_{s-h}) ] >= 1 - delta - (1 - delta - r) - ebar_t = r - ebar_t >= u on the event ebar_t <= e.

The bracketed terms split into h interleaved sums of martingale differences, each term lying in an interval of length one. For h = 1 the Azuma-Hoeffding inequality bounds the probability by exp(-2Wu^2) = eta. For h > 1, convexity of the exponential over the h sums of lengths W_1, ..., W_h gives exp( -2 u^2 W^2 / (sum_j sqrt(W_j))^2 ) <= exp(-2Wu^2/h) = eta, since (sum_j sqrt(W_j))^2 <= hW. QED

**Corollary 1 (marginal rate).** P(step t is bad) <= delta + sqrt(pi h/(8W)) + e + E[eps_t] + P(ebar_t > e).
*Proof.* Integrate the tail exp(-2Wu^2/h) of Theorem 2 over u > 0. QED

**Corollary 2 (rate observed over a stream).** For h = 1 and any n steps, with probability at least 1 - eta, the observed share of bad steps is at most the average of p_t over those steps plus sqrt( log(1/eta)/(2n) ).
*Proof.* 1{bad_t} - p_t is a martingale difference sequence; apply Azuma-Hoeffding. QED

## 4. What the shared-error forecaster has to do

**Proposition 1.** Suppose S_s = sigma_s U_s, where sigma_s > 0 is F_{s-h}-measurable and U_s > 0 has the same conditional law G0 given F_{s-h} at every step. Let log U have a density bounded by L. For a constant c > 0 put xi_s = log(g_s/sigma_s) - log c. Then Assumption A holds with G(x) = G0(cx) and eps_s <= L |xi_s|.
*Proof.* F_s(x) = G0(x g_s/sigma_s) = G0(c x exp(xi_s)). Shifting the argument of the distribution function of log U by xi_s changes it by at most L |xi_s|. QED

Combined with Theorem 2, the excess over delta is at most u + L( mean window |xi_s| + |xi_t| ), up to the event in Theorem 2.

- The forecast needs to be right only **up to a constant factor**. Calibration absorbs c. No unbiasedness is needed.
- For static calibration g = 1, so xi_s = log sigma_s - log c. The excess is governed by how much the shared error level itself moves. That is why static calibration can have the right average rate and still fail many times in a row.
- The gain from forecasting is the reduction from the spread of log sigma to the spread of log(g/sigma).

## 5. What cannot be guaranteed

**Proposition 2.** For any method with finite radii that use only F_{t-h}, there is an error process under which every step is bad.
*Proof.* Take A_{i,t} = (radius of series i at t) + 1. QED

So under arbitrary drift no useful bound exists without an assumption, and the terms TV and eps_t in the theorems cannot be removed.

**Proposition 3 (long-run rate without assumptions, for a variant that may give infinite radii).** Replace delta in the quantile by a level updated as delta_{t+1} = delta_t + gamma(delta - 1{bad_t}), with an infinite radius when delta_t <= 0 and radius zero when delta_t >= 1. For h = 1 and any sequence of errors with all d series strictly positive and k < d, |(1/n) sum 1{bad_t} - delta| <= (max(delta_1, 1 - delta_1) + gamma)/(gamma n).
*Proof.* Lemma 1 turns this into adaptive conformal inference on R_t; the bound is Proposition 4.1 of Gibbs and Candes (2021). QED

The study includes this rule as the baseline `static_aci`. Like all adaptive baselines here, it uses a finite fallback radius, so Proposition 3 does not apply to it exactly.

## 6. Reading the numbers honestly

With W = 500, delta = 0.10, h = 1: u = 0.055 at eta = 0.05, and sqrt(pi/(8W)) = 0.028. Theorem 2 is therefore a statement about which quantities matter and at what rate, not a tight numerical bound. Theorem 1 is sharp under exchangeability: the rate lies between 0.098 and 0.100.

## 7. The tolerance k

k is the 90% quantile of the Beta-Binomial(d, W+1-r, r) law with r = ceil((W+1)(1-alpha)). That is the exact law of the number of misses when d exchangeable scores share one calibration set of W scores. When each series has its own calibration set and series are independent, the count is less spread out, so the tolerance is lenient towards standard intervals: they show fewer than 10% bad steps on independent data. None of the results above depends on how k was chosen.

## 8. Relation to earlier work

- **JANET** (English et al., Machine Learning, 2025) uses a K-th largest scaled error to control the K-familywise error rate. Its paper states that in the multivariate case the K-th largest is taken across all dimensions. Whole-step calibration without a forecast is therefore JANET with one horizon step and the d series as dimensions. It is not claimed as new.
- JANET's second version scales each error by a history-dependent sigma_i(X). Its validity result assumes approximate ergodicity of the scores. It gives no bound in terms of the forecast error of a shared level.
- What is new here: Assumption A and Theorem 2 with Proposition 1, which tie the bad-step rate given the past to the error of a one-dimensional forecast, for any dependence between series. The method adds this forecast to scales like JANET's.
