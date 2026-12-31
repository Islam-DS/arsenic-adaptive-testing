# Text S1. Details of the Score, the Gaussian Process, the Costings and the Inference

## Score

The score $g_j$ of Equation (1) is computed for every untested well *j*. $N(j)$ is the set of wells within the radius *r* of *j*, including *j*. For each household *i* (one per well), $\mathrm{inf}_i = 1$ if its well has been tested and read unsafe, $\mathrm{unt}_i = 1$ if its well is untested, and $c_i$ is the probability that a tested well within *r* of *i* has read safe. For the adaptive, re-planning and learning policies, $c_i = 1$ as soon as such a well exists and 0 otherwise. The static plan never looks at results: it treats a tested well *k* as informing its household with probability $1 - p_k$ and sets $c_i = 1 - \prod_k (1 - p_k)$ over the tested wells *k* within *r* of *i*. The terms of Equation (1) are $E_j = \sum_{i \in N(j)} \mathrm{inf}_i (1 - c_i)$, $S_j = c_j$, $U_j = \sum_{i \in N(j), i \neq j} \mathrm{unt}_i (1 - c_i)(1 - p_i)$ and $Q_j = 1 - \prod_{i \in N(j), i \neq j, \mathrm{unt}_i = 1} (1 - p_i)$. The expected gain is divided by the test time (20 min) plus the walking time from the team's position (straight-line distance × 1.3 at 3 km/h). Probabilities are clipped to $[10^{-9}, 1 - 10^{-9}]$ and ties are broken at random. Door-to-door testing goes to the nearest untested well. Uncertainty sampling maximises $p_j (1 - p_j)$ times the number of untested wells within *r*, per minute. The oracle uses $p_j = 1$ for truly safe wells and 0 otherwise. Outcomes are evaluated per household, so a household with several safe wells nearby is counted once.

## Depth Prior, Gaussian Process and Kit Readings

Depth classes are <30, 30-50, 50-70, 70-100, 100-150 and ≥150 ft, and unknown depth. For each class the prior mean $m$ and standard deviation $\sigma$ of $y = \log_{10} \max(\mathrm{As}, 1)$ are estimated on the fitting half. The residual $z = y - m$ is modelled as a zero-mean Gaussian process with covariance $C(h) = \sigma_s^2 \exp(-h/\rho)$ and nugget $\tau^2$, on planar coordinates in metres (local projection, not standardised). Hyperparameters are fitted by maximum likelihood (scikit-learn GaussianProcessRegressor with a constant kernel times a Matérn kernel with $\nu = 0.5$, plus a white-noise kernel; bounds 0.001-5, 10-5,000 m and 0.0001-2) on 1,500 shallow wells drawn at random from the fitting half (one subsample per fitting half and threshold). The fitted hyperparameters are reused across the campaign replicates of that split. Deep (>100 ft) and shallow wells form separate layers with the same hyperparameters, and an untested well is conditioned only on tested wells of its own layer (wells of unknown depth are shallow). The posterior is computed by Cholesky decomposition.

Kit readings are ordered categories (0, 10, 25, 50, 100, 200, 300, 500 and about 1000 µg/L) and enter the model as $y = \log_{10} \max(\mathrm{reading}, 1)$, so a reading of 0 gives $y = 0$. In the upazila survey the model is fitted to kit readings, so its nugget includes kit error. In the census it is fitted to laboratory values, which the simulator treats as the truth, so its nugget contains no kit error. In the sensitivity analysis of Table S7, the kit-error variance $\kappa^2 = 0.113$ (variance of $\log_{10}$ kit minus $\log_{10}$ laboratory value over the 944 pairs) is added once to the census nugget. Because $\kappa^2$ is measured against the laboratory value, which is the truth by construction, it contains no laboratory error and nothing is counted twice. The covariance of the observed readings becomes $\mathbf{K} + (\tau^2 + \kappa^2)\mathbf{I}$, and the predictive variance then refers to the kit reading the team will see. In the census, the kit reading for a well is drawn at random from the 25 of the 944 kit-laboratory pairs (Table S10) whose laboratory values are closest (in $\log_{10}$) to the well's laboratory value. In the upazila survey, the recorded kit reading is observed and the true laboratory value of each well is drawn for each run from the pairs with the same kit reading.

## Field Realism, Productivity and Capacity

Under field realism the team starts each day at a base well (the well nearest the block centroid). A well is chosen only if the walk to it, the test and the walk back to the base all fit in the remaining working day. When no well fits, the team walks back and the next day starts at the base. A visit fails with probability 0.15 (owner absent). The time is spent and the well can be retried on a later day. The field-calibrated scenario lengthens each test to 29 minutes, which gives about 12 tests per team-day, as reported in the field. Without these options the working time is continuous, so a team that ends a day far from where it started begins the next day there. Capacity-limited protection assigns informed exposed households to truly safe sources within *r*, each source serving at most five households, nearest pair first; a maximum-flow assignment, which maximises the number assigned, is reported alongside (Table S1). In the earlier-survey scenario, wells with a 2000-2001 value enter the score only through the calibrated probability $P(\text{safe now} \mid \text{old status})$ until they are tested. Their old values are not used as Gaussian-process observations.

## Costings

Persons protected are exposed households protected × 8 persons per well. The time-based costing charges US$28.80 per team-day, the all-in cost of the 12 tests one tester completed per day in Araihazar in 2012-2013 (US$2.40 per test, including labour, supervision, supplies and a placard). The time-plus-kit costing charges 12 × (US$2.40 - US$0.17) per team-day plus US$0.17 for each test performed, separating kit consumables from the daily cost of the team. The per-test costing charges US$2.40 for every test performed. Costs are pooled over blocks at the primary effort (Table S6).

## Inference

For a comparison, $d_b$ is the mean over the runs of block *b* of the paired difference (learning minus comparator). The *t*-interval and *t*-test use the $d_b$. The sign-flip permutation test compares $|\bar{d}|$ with its distribution when the signs of the $d_b$ are flipped: by exact enumeration of all $2^n$ patterns for up to 16 units, and otherwise with $B = 200{,}000$ random patterns and $p = (b + 1)/(B + 1)$, where $b$ is the number of patterns at least as extreme as the observed one. The Wilcoxon signed-rank test is two-sided. Leave-one-block-out gives the mean of the $d_b$ with each block removed in turn. For the super-blocks, the 2 km grid indices of the upazila blocks are halved, giving 17 cells of 4 km × 4 km within which the $d_b$ are averaged. The Monte Carlo standard error is the standard deviation of the run-level differences within a block divided by the square root of the number of runs, averaged over blocks (Table S5, Figure S1).

## Further Checks of the Evaluation

*Imputed truth.* The 944 kit-laboratory pairs were resampled with replacement. Each of 20 replicates of the upazila campaigns (2 splits × 10 runs) imputed the laboratory truth from its own resample, shared by all blocks and policies (Table S8). The distribution of laboratory values within each kit category is in Table S10. *Exclusion buffer.* Fitting wells within 600 m (about twice the fitted range) of any evaluated well were removed before the depth prior and the Gaussian process were fitted (Table S7). During a campaign the Gaussian process is conditioned only on wells tested in the evaluated block, so the fitting half supplies only the prior and the hyperparameters. *Calibration.* On held-out blocks, a random 5% or 20% of the wells were treated as tested and the probability that each remaining well is truly safe was predicted (Table S9, Figure S2).

## Analyses Added in Revision

These analyses were added after peer review. None changes the main analysis, whose design was fixed before its final runs. All use the same simulator, blocks, splits, seeds and look-ahead weights.

*Spatial dependence in the look-ahead terms.* Equation (1) treats the states of neighbouring untested wells as independent in $Q_j$ and multiplies separate probabilities in $U_j$, although the Gaussian process correlates them. In the joint version, 400 joint draws of the status of all untested wells are taken from the posterior of the Gaussian process at every step; $U_j$ and $Q_j$ are then averages over the draws in which *j* is safe or unsafe, so the dependence is kept (census; Table S11).

*Deep wells.* Sill, range and nugget were fitted separately to at most 1,500 deep wells of the fitting half, by the same maximum-likelihood procedure, and used for the deep layer (both surveys; Table S11).

*Recalibration.* On each fitting half, wells of every block were treated as tested at random (5% and 20%), and a logistic regression of the true status on the logit of the Gaussian-process probability gave an intercept and a slope that were then applied to every prediction in the evaluated blocks. No evaluated block was used (both surveys; Tables S11 and S12).

*Kit scale.* The kit reads on average about 1.5 times the laboratory value (mean $\log_{10}$ difference 0.18 over the 944 pairs). Each reading was replaced, for the Gaussian process only, by the mean $\log_{10}$ laboratory value of its kit category. In the upazila survey the depth prior and the Gaussian process were then fitted to imputed laboratory values. We tested this because the bias could explain the under-prediction of safe wells in the census at 10 µg/L. Alone, it did not change the ranking of the policies (Table S11). Combined with separate parameters for deep wells, the form in which calibration was tested, it removed only part of the under-prediction at 10 µg/L and worsened calibration at 50 µg/L (Table S12), so it was not adopted.

*Calibration within the policy.* During campaigns of 20 team-days run by the learning policy, the probability assigned to each well at the moment it was chosen was stored and compared with its true status. The probabilities of all wells still untested when 5% and 20% of the wells had been tested by the policy were compared in the same way (split 0; Table S12).

*Longer campaigns.* Campaigns were continued to 80 team-days per 1,000 wells, when all wells had been tested. A mixed policy followed the learning policy for 20 team-days per 1,000 wells and then went door to door (Table S13).

*Break-even.* For the same field effort, let *R* be the ratio of households protected by the learning policy and by a comparator (pooled) and *c* the cost of a team-day that both share. The learning policy stays cheaper per person protected while its extra cost per team-day is below $c(R - 1)$, and a fixed extra cost *F* is recovered after $F / (c(R - 1))$ team-days. Intervals are from 5,000 bootstrap samples of the blocks. Costs shared by both policies raise *c* and therefore the threshold (Table S14). These are estimates at the primary effort, not money recovered, and they assume that the gain persists. It does not in a single campaign. In the longer campaigns of the upazila survey the pooled relative gain was 57%, 58%, 51%, 41%, 27%, 11% and 0% at 5, 10, 20, 30, 40, 50 and 60 team-days per 1,000 wells. After *D* team-days a campaign offsets a fixed cost of up to $c D (R_D - 1)$, where $R_D$ is the ratio at that effort. Over the 46,976 wells of the survey this offset was US$3,900, US$7,900, US$13,700, US$16,600, US$14,600, US$7,700 and US$0.

*Block without exposed households.* In one of the 52 upazila blocks (314 wells) every well is safe at 50 µg/L, so no household can be protected. In the main analysis this block counts as zero for every policy and stays in the block means and tests. In Table S13 it is left out. Leaving it out of the main analysis as well changes the gain over door-to-door testing from 8.4 to 8.5 points. The gains over the static plan (3.5 points) and the adaptive policy (2.2 points) stay the same to one decimal. The pooled relative gains do not change, because the block has no exposed households. At 10 µg/L it has exposed households and is an ordinary block.

*Conditions for the gain.* Over the 52 upazila blocks, the gain over door-to-door testing and over the static plan was correlated (Spearman) with features of the block computed from the kit readings (Table S15).

*Computing.* The Gaussian process is updated by adding one row to its Cholesky factor after each test, which gives the same predictions as refitting. The complete step (update, prediction for all untested wells, score and choice) was written in JavaScript as a single web page without network requests and run on a phone in airplane mode for the largest block of each survey (Table S16).

# Supplementary Figures and Tables

![**Figure S1.** Paired difference in exposed households protected (learning minus comparator, percentage points) after 5 team-days per 1,000 wells (50 µg/L, 100 m) in every block. Open circles: the five confirmatory census blocks; diamonds: mean over blocks with 95% *t*-interval.](figures/figS1_blocks.png)

<!-- spec: L{3.0cm}L{2.0cm}L{1.0cm}L{1.6cm}R{1.0cm}R{1.4cm}L{2.4cm}R{0.9cm}R{0.8cm}R{1.1cm} -->
**Table S1.** All comparisons of the learning policy (Gaussian process) with other policies. Effort 'primary' is 5 team-days per 1,000 wells; the capacity and expected-switching outcomes are after ten team-days. Difference in percentage points of exposed households protected (mean over blocks, 95% *t*-interval); *p*, paired *t*-test over blocks (unadjusted); blocks favouring learning; relative gain in the well-weighted share.

| Analysis | Setting | Effort | Comparator | Learning (%) | Comparator (%) | Difference (95% CI) | *p* | Blocks | Relative gain (%) |
|---|---|---|---|---|---|---|---|---|---|
| 2000-01 census | 10 µg/L, 100 m | primary | Door-to-door | 8.2 | 4.4 | 3.8 (2.0, 5.5) | <0.001 | 10/10 | +74 |
|  | 10 µg/L, 100 m | primary | Static plan | 8.2 | 5.9 | 2.2 (0.6, 3.8) | 0.011 | 9/10 | +37 |
|  | 10 µg/L, 100 m | primary | Re-planning | 8.2 | 5.7 | 2.4 (0.5, 4.3) | 0.017 | 8/10 | +36 |
|  | 10 µg/L, 100 m | primary | Uncertainty | 8.2 | 2.4 | 5.8 (3.7, 7.8) | <0.001 | 10/10 | +218 |
|  | 10 µg/L, 100 m | primary | Adaptive | 8.2 | 7.6 | 0.5 (-0.1, 1.1) | 0.081 | 8/10 | +8 |
|  | 10 µg/L, 100 m | primary | Oracle | 8.2 | 8.8 | -0.6 (-1.7, 0.5) | 0.237 | 4/10 | -7 |
|  | 50 µg/L, 100 m | primary | Door-to-door | 10.3 | 6.3 | 4.0 (1.5, 6.5) | 0.006 | 10/10 | +61 |
|  | 50 µg/L, 100 m | primary | Static plan | 10.3 | 7.4 | 2.8 (0.9, 4.8) | 0.008 | 9/10 | +41 |
|  | 50 µg/L, 100 m | primary | Re-planning | 10.3 | 7.4 | 2.9 (0.6, 5.3) | 0.019 | 10/10 | +42 |
|  | 50 µg/L, 100 m | primary | Uncertainty | 10.3 | 4.8 | 5.5 (3.2, 7.8) | <0.001 | 10/10 | +123 |
|  | 50 µg/L, 100 m | primary | Adaptive | 10.3 | 9.0 | 1.3 (0.9, 1.8) | <0.001 | 10/10 | +17 |
|  | 50 µg/L, 100 m | primary | Oracle | 10.3 | 12.5 | -2.2 (-3.7, -0.6) | 0.011 | 1/10 | -17 |
|  | 10 µg/L, 100 m | 5 days | Door-to-door | 14.2 | 7.6 | 6.7 (2.9, 10.4) | 0.003 | 10/10 | +76 |
|  | 10 µg/L, 100 m | 5 days | Static plan | 14.2 | 9.8 | 4.4 (1.9, 6.9) | 0.003 | 10/10 | +40 |
|  | 10 µg/L, 100 m | 5 days | Adaptive | 14.2 | 13.9 | 0.4 (-0.8, 1.5) | 0.499 | 6/10 | +3 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 17.8 | 10.8 | 7.0 (3.2, 10.8) | 0.002 | 10/10 | +61 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 17.8 | 12.3 | 5.5 (2.3, 8.7) | 0.004 | 10/10 | +45 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 17.8 | 14.6 | 3.3 (1.6, 4.9) | 0.002 | 10/10 | +22 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 25.4 | 16.2 | 9.2 (5.2, 13.2) | <0.001 | 10/10 | +53 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 25.4 | 20.0 | 5.4 (2.3, 8.5) | 0.003 | 10/10 | +26 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 25.4 | 24.0 | 1.4 (-0.3, 3.1) | 0.094 | 9/10 | +5 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 33.6 | 22.0 | 11.5 (5.6, 17.5) | 0.002 | 10/10 | +50 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 33.6 | 24.0 | 9.6 (4.5, 14.6) | 0.002 | 10/10 | +41 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 33.6 | 28.8 | 4.8 (1.9, 7.7) | 0.004 | 10/10 | +17 |
|  | 10 µg/L, 100 m | 20 days | Door-to-door | 40.3 | 33.3 | 7.0 (3.9, 10.2) | <0.001 | 10/10 | +24 |
|  | 10 µg/L, 100 m | 20 days | Static plan | 40.3 | 34.6 | 5.6 (2.0, 9.2) | 0.007 | 10/10 | +16 |
|  | 10 µg/L, 100 m | 20 days | Adaptive | 40.3 | 37.1 | 3.1 (1.1, 5.1) | 0.006 | 9/10 | +9 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 57.0 | 44.4 | 12.7 (6.8, 18.5) | <0.001 | 10/10 | +30 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 57.0 | 43.9 | 13.1 (7.4, 18.9) | <0.001 | 10/10 | +34 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 57.0 | 49.7 | 7.3 (4.8, 9.8) | <0.001 | 10/10 | +16 |
| 2012-13 upazila survey | 10 µg/L, 100 m | primary | Door-to-door | 10.0 | 5.9 | 4.1 (2.4, 5.8) | <0.001 | 45/52 | +37 |
|  | 10 µg/L, 100 m | primary | Static plan | 10.0 | 7.7 | 2.3 (1.3, 3.4) | <0.001 | 43/52 | +23 |
|  | 10 µg/L, 100 m | primary | Re-planning | 10.0 | 6.6 | 3.3 (1.7, 5.0) | <0.001 | 38/52 | +21 |
|  | 10 µg/L, 100 m | primary | Uncertainty | 10.0 | 5.2 | 4.8 (3.6, 5.9) | <0.001 | 49/52 | +80 |
|  | 10 µg/L, 100 m | primary | Adaptive | 10.0 | 8.6 | 1.4 (0.5, 2.2) | 0.002 | 40/52 | +19 |
|  | 10 µg/L, 100 m | primary | Oracle | 10.0 | 13.8 | -3.8 (-5.7, -1.9) | <0.001 | 17/52 | -12 |
|  | 50 µg/L, 100 m | primary | Door-to-door | 15.6 | 7.2 | 8.4 (4.4, 12.4) | <0.001 | 44/52 | +53 |
|  | 50 µg/L, 100 m | primary | Static plan | 15.6 | 12.1 | 3.5 (1.7, 5.2) | <0.001 | 39/52 | +33 |
|  | 50 µg/L, 100 m | primary | Re-planning | 15.6 | 8.7 | 6.9 (3.1, 10.7) | <0.001 | 40/52 | +29 |
|  | 50 µg/L, 100 m | primary | Uncertainty | 15.6 | 9.9 | 5.7 (2.5, 8.9) | <0.001 | 44/52 | +49 |
|  | 50 µg/L, 100 m | primary | Adaptive | 15.6 | 13.4 | 2.2 (0.8, 3.6) | 0.003 | 40/52 | +20 |
|  | 50 µg/L, 100 m | primary | Oracle | 15.6 | 26.0 | -10.4 (-15.3, -5.5) | <0.001 | 11/52 | -18 |
|  | 10 µg/L, 100 m | 5 days | Door-to-door | 16.5 | 9.8 | 6.6 (3.9, 9.3) | <0.001 | 45/52 | +37 |
|  | 10 µg/L, 100 m | 5 days | Static plan | 16.5 | 12.1 | 4.4 (2.6, 6.2) | <0.001 | 43/52 | +26 |
|  | 10 µg/L, 100 m | 5 days | Adaptive | 16.5 | 13.6 | 2.8 (1.4, 4.3) | <0.001 | 42/52 | +22 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 23.0 | 11.7 | 11.3 (6.4, 16.2) | <0.001 | 46/52 | +45 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 23.0 | 18.3 | 4.7 (2.4, 6.9) | <0.001 | 44/52 | +29 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 23.0 | 20.1 | 2.9 (1.0, 4.8) | 0.004 | 39/52 | +16 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 28.4 | 19.0 | 9.4 (6.2, 12.6) | <0.001 | 47/52 | +36 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 28.4 | 21.9 | 6.5 (4.9, 8.2) | <0.001 | 49/52 | +32 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 28.4 | 23.7 | 4.7 (3.1, 6.3) | <0.001 | 45/52 | +21 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 37.0 | 21.5 | 15.5 (10.0, 20.9) | <0.001 | 50/52 | +46 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 37.0 | 28.6 | 8.3 (5.8, 10.8) | <0.001 | 47/52 | +37 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 37.0 | 32.0 | 4.9 (3.2, 6.7) | <0.001 | 45/52 | +17 |
|  | 10 µg/L, 100 m | 20 days | Door-to-door | 42.2 | 32.4 | 9.7 (7.0, 12.5) | <0.001 | 40/52 | +34 |
|  | 10 µg/L, 100 m | 20 days | Static plan | 42.2 | 34.0 | 8.1 (6.1, 10.2) | <0.001 | 40/52 | +34 |
|  | 10 µg/L, 100 m | 20 days | Adaptive | 42.2 | 37.5 | 4.6 (2.9, 6.4) | <0.001 | 38/52 | +17 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 53.5 | 38.6 | 14.9 (10.7, 19.1) | <0.001 | 41/52 | +43 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 53.5 | 42.8 | 10.7 (8.0, 13.5) | <0.001 | 40/52 | +41 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 53.5 | 48.5 | 5.0 (3.1, 6.9) | <0.001 | 39/52 | +13 |
| 2012-13, 38 blocks outside census area | 10 µg/L, 100 m | primary | Door-to-door | 9.9 | 5.5 | 4.4 (2.6, 6.3) | <0.001 | 34/38 | +51 |
|  | 10 µg/L, 100 m | primary | Static plan | 9.9 | 7.5 | 2.5 (1.2, 3.8) | <0.001 | 33/38 | +27 |
|  | 10 µg/L, 100 m | primary | Re-planning | 9.9 | 6.8 | 3.2 (1.6, 4.7) | <0.001 | 27/38 | +17 |
|  | 10 µg/L, 100 m | primary | Uncertainty | 9.9 | 5.1 | 4.9 (3.6, 6.2) | <0.001 | 36/38 | +86 |
|  | 10 µg/L, 100 m | primary | Adaptive | 9.9 | 8.8 | 1.2 (0.1, 2.2) | 0.029 | 28/38 | +18 |
|  | 10 µg/L, 100 m | primary | Oracle | 9.9 | 14.9 | -4.9 (-7.4, -2.4) | <0.001 | 10/38 | -15 |
|  | 50 µg/L, 100 m | primary | Door-to-door | 15.5 | 7.2 | 8.3 (3.6, 13.0) | <0.001 | 31/38 | +50 |
|  | 50 µg/L, 100 m | primary | Static plan | 15.5 | 12.5 | 3.1 (0.8, 5.4) | 0.011 | 27/38 | +24 |
|  | 50 µg/L, 100 m | primary | Re-planning | 15.5 | 8.6 | 6.9 (2.5, 11.3) | 0.003 | 28/38 | +22 |
|  | 50 µg/L, 100 m | primary | Uncertainty | 15.5 | 10.1 | 5.4 (1.2, 9.6) | 0.014 | 31/38 | +38 |
|  | 50 µg/L, 100 m | primary | Adaptive | 15.5 | 13.3 | 2.2 (0.3, 4.1) | 0.024 | 28/38 | +22 |
|  | 50 µg/L, 100 m | primary | Oracle | 15.5 | 28.4 | -12.9 (-19.5, -6.3) | <0.001 | 7/38 | -21 |
|  | 10 µg/L, 100 m | 5 days | Door-to-door | 18.4 | 10.7 | 7.8 (4.9, 10.7) | <0.001 | 35/38 | +50 |
|  | 10 µg/L, 100 m | 5 days | Static plan | 18.4 | 13.0 | 5.4 (3.2, 7.7) | <0.001 | 35/38 | +32 |
|  | 10 µg/L, 100 m | 5 days | Adaptive | 18.4 | 15.1 | 3.3 (1.4, 5.3) | 0.001 | 30/38 | +25 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 24.9 | 12.9 | 12.0 (6.4, 17.5) | <0.001 | 32/38 | +41 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 24.9 | 19.7 | 5.1 (2.1, 8.2) | 0.002 | 31/38 | +26 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 24.9 | 21.8 | 3.1 (0.5, 5.6) | 0.019 | 28/38 | +17 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 30.5 | 20.5 | 10.0 (7.0, 13.0) | <0.001 | 36/38 | +41 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 30.5 | 23.6 | 6.9 (5.0, 8.8) | <0.001 | 37/38 | +33 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 30.5 | 25.7 | 4.8 (2.8, 6.8) | <0.001 | 33/38 | +22 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 39.4 | 23.5 | 15.9 (9.5, 22.2) | <0.001 | 36/38 | +42 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 39.4 | 31.0 | 8.4 (5.1, 11.7) | <0.001 | 34/38 | +32 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 39.4 | 34.6 | 4.8 (2.7, 6.8) | <0.001 | 32/38 | +17 |
|  | 10 µg/L, 100 m | 20 days | Door-to-door | 43.1 | 33.9 | 9.1 (6.3, 12.0) | <0.001 | 27/38 | +36 |
|  | 10 µg/L, 100 m | 20 days | Static plan | 43.1 | 35.9 | 7.2 (4.8, 9.6) | <0.001 | 27/38 | +30 |
|  | 10 µg/L, 100 m | 20 days | Adaptive | 43.1 | 38.8 | 4.3 (2.3, 6.4) | <0.001 | 26/38 | +18 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 54.9 | 41.1 | 13.8 (8.8, 18.9) | <0.001 | 28/38 | +39 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 54.9 | 45.3 | 9.6 (6.3, 13.0) | <0.001 | 27/38 | +34 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 54.9 | 50.4 | 4.5 (2.3, 6.8) | <0.001 | 26/38 | +12 |
| Census, field realism | 50 µg/L, 100 m | primary | Door-to-door | 7.5 | 5.1 | 2.3 (0.2, 4.4) | 0.037 | 6/10 | +36 |
|  | 50 µg/L, 100 m | primary | Static plan | 7.5 | 6.4 | 1.1 (-0.8, 2.9) | 0.216 | 6/10 | +20 |
|  | 50 µg/L, 100 m | primary | Re-planning | 7.5 | 5.8 | 1.7 (0.2, 3.2) | 0.028 | 9/10 | +26 |
|  | 50 µg/L, 100 m | primary | Uncertainty | 7.5 | 3.8 | 3.7 (2.2, 5.1) | <0.001 | 10/10 | +98 |
|  | 50 µg/L, 100 m | primary | Adaptive | 7.5 | 6.8 | 0.7 (0.1, 1.2) | 0.024 | 9/10 | +9 |
|  | 50 µg/L, 100 m | primary | Oracle | 7.5 | 9.2 | -1.7 (-3.0, -0.4) | 0.016 | 1/10 | -19 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 13.0 | 9.0 | 3.9 (0.7, 7.1) | 0.022 | 7/10 | +38 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 13.0 | 10.7 | 2.3 (-0.2, 4.8) | 0.070 | 8/10 | +22 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 13.0 | 11.2 | 1.7 (0.3, 3.2) | 0.022 | 10/10 | +15 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 26.3 | 18.3 | 8.0 (2.8, 13.2) | 0.007 | 9/10 | +41 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 26.3 | 20.2 | 6.1 (1.7, 10.5) | 0.012 | 8/10 | +32 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 26.3 | 22.7 | 3.6 (1.2, 6.0) | 0.008 | 8/10 | +18 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 47.9 | 33.9 | 14.0 (6.6, 21.3) | 0.002 | 10/10 | +39 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 47.9 | 38.1 | 9.7 (4.9, 14.5) | 0.001 | 10/10 | +30 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 47.9 | 42.1 | 5.8 (2.9, 8.6) | 0.001 | 9/10 | +17 |
| Census, safe if kit ≤ half threshold | 10 µg/L, 100 m | primary | Door-to-door | 7.0 | 3.5 | 3.4 (1.8, 5.1) | 0.001 | 10/10 | +80 |
|  | 10 µg/L, 100 m | primary | Static plan | 7.0 | 4.4 | 2.6 (0.5, 4.6) | 0.019 | 10/10 | +54 |
|  | 10 µg/L, 100 m | primary | Adaptive | 7.0 | 6.8 | 0.2 (-0.4, 0.8) | 0.471 | 5/10 | +3 |
|  | 50 µg/L, 100 m | primary | Door-to-door | 10.4 | 5.6 | 4.8 (1.8, 7.8) | 0.006 | 10/10 | +77 |
|  | 50 µg/L, 100 m | primary | Static plan | 10.4 | 7.0 | 3.4 (1.2, 5.5) | 0.006 | 9/10 | +56 |
|  | 50 µg/L, 100 m | primary | Adaptive | 10.4 | 8.6 | 1.8 (0.8, 2.8) | 0.003 | 8/10 | +22 |
|  | 10 µg/L, 100 m | 5 days | Door-to-door | 12.2 | 6.2 | 6.0 (2.9, 9.1) | 0.002 | 10/10 | +84 |
|  | 10 µg/L, 100 m | 5 days | Static plan | 12.2 | 8.2 | 4.0 (1.2, 6.8) | 0.010 | 9/10 | +45 |
|  | 10 µg/L, 100 m | 5 days | Adaptive | 12.2 | 12.4 | -0.3 (-1.1, 0.6) | 0.485 | 4/10 | -1 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 18.0 | 9.6 | 8.4 (4.0, 12.8) | 0.002 | 10/10 | +81 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 18.0 | 11.7 | 6.3 (3.1, 9.6) | 0.002 | 10/10 | +59 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 18.0 | 13.7 | 4.3 (1.2, 7.3) | 0.012 | 9/10 | +29 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 21.5 | 13.1 | 8.4 (4.8, 12.0) | <0.001 | 10/10 | +63 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 21.5 | 16.1 | 5.4 (1.6, 9.1) | 0.010 | 10/10 | +33 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 21.5 | 20.9 | 0.6 (-0.6, 1.9) | 0.290 | 6/10 | +3 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 32.3 | 20.0 | 12.3 (6.0, 18.7) | 0.002 | 10/10 | +59 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 32.3 | 21.8 | 10.5 (5.7, 15.3) | <0.001 | 10/10 | +53 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 32.3 | 27.3 | 5.0 (2.1, 7.8) | 0.003 | 10/10 | +20 |
|  | 10 µg/L, 100 m | 20 days | Door-to-door | 33.1 | 26.6 | 6.6 (3.4, 9.7) | 0.001 | 10/10 | +29 |
|  | 10 µg/L, 100 m | 20 days | Static plan | 33.1 | 28.7 | 4.5 (3.0, 6.0) | <0.001 | 10/10 | +17 |
|  | 10 µg/L, 100 m | 20 days | Adaptive | 33.1 | 31.5 | 1.6 (0.5, 2.8) | 0.009 | 9/10 | +7 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 53.9 | 41.1 | 12.8 (7.3, 18.4) | <0.001 | 10/10 | +33 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 53.9 | 40.1 | 13.8 (8.0, 19.7) | <0.001 | 10/10 | +41 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 53.9 | 48.0 | 5.9 (3.4, 8.4) | <0.001 | 10/10 | +16 |
| Census, other radius | 50 µg/L, 50 m | primary | Door-to-door | 8.6 | 4.1 | 4.4 (1.7, 7.2) | 0.006 | 9/10 | +101 |
|  | 50 µg/L, 50 m | primary | Static plan | 8.6 | 5.6 | 3.0 (1.5, 4.5) | 0.002 | 9/10 | +61 |
|  | 50 µg/L, 50 m | primary | Adaptive | 8.6 | 7.0 | 1.6 (0.2, 3.0) | 0.027 | 8/10 | +31 |
|  | 50 µg/L, 200 m | primary | Door-to-door | 10.1 | 7.2 | 2.9 (0.3, 5.4) | 0.031 | 9/10 | +31 |
|  | 50 µg/L, 200 m | primary | Static plan | 10.1 | 8.8 | 1.2 (-1.1, 3.5) | 0.257 | 5/10 | +14 |
|  | 50 µg/L, 200 m | primary | Adaptive | 10.1 | 9.0 | 1.1 (0.3, 1.9) | 0.011 | 9/10 | +12 |
|  | 50 µg/L, 50 m | 5 days | Door-to-door | 13.6 | 7.1 | 6.5 (2.5, 10.5) | 0.005 | 9/10 | +90 |
|  | 50 µg/L, 50 m | 5 days | Static plan | 13.6 | 8.9 | 4.7 (2.2, 7.2) | 0.002 | 9/10 | +58 |
|  | 50 µg/L, 50 m | 5 days | Adaptive | 13.6 | 10.5 | 3.0 (1.0, 5.0) | 0.009 | 9/10 | +32 |
|  | 50 µg/L, 200 m | 5 days | Door-to-door | 18.4 | 12.8 | 5.6 (1.7, 9.6) | 0.010 | 10/10 | +37 |
|  | 50 µg/L, 200 m | 5 days | Static plan | 18.4 | 15.0 | 3.4 (-0.3, 7.2) | 0.068 | 8/10 | +21 |
|  | 50 µg/L, 200 m | 5 days | Adaptive | 18.4 | 16.2 | 2.2 (1.1, 3.4) | 0.001 | 9/10 | +13 |
|  | 50 µg/L, 50 m | 10 days | Door-to-door | 24.0 | 14.8 | 9.2 (3.8, 14.6) | 0.004 | 9/10 | +62 |
|  | 50 µg/L, 50 m | 10 days | Static plan | 24.0 | 18.7 | 5.3 (2.5, 8.2) | 0.002 | 9/10 | +34 |
|  | 50 µg/L, 50 m | 10 days | Adaptive | 24.0 | 19.7 | 4.4 (2.3, 6.4) | <0.001 | 10/10 | +27 |
|  | 50 µg/L, 200 m | 10 days | Door-to-door | 38.4 | 25.6 | 12.8 (5.1, 20.4) | 0.004 | 10/10 | +43 |
|  | 50 µg/L, 200 m | 10 days | Static plan | 38.4 | 31.8 | 6.6 (2.4, 10.8) | 0.006 | 10/10 | +22 |
|  | 50 µg/L, 200 m | 10 days | Adaptive | 38.4 | 33.4 | 5.0 (1.8, 8.1) | 0.006 | 10/10 | +16 |
|  | 50 µg/L, 50 m | 20 days | Door-to-door | 38.7 | 30.1 | 8.6 (4.2, 13.0) | 0.002 | 10/10 | +31 |
|  | 50 µg/L, 50 m | 20 days | Static plan | 38.7 | 33.2 | 5.5 (2.6, 8.3) | 0.002 | 10/10 | +21 |
|  | 50 µg/L, 50 m | 20 days | Adaptive | 38.7 | 33.5 | 5.2 (1.5, 8.9) | 0.012 | 10/10 | +20 |
|  | 50 µg/L, 200 m | 20 days | Door-to-door | 67.4 | 52.8 | 14.7 (7.0, 22.3) | 0.002 | 10/10 | +27 |
|  | 50 µg/L, 200 m | 20 days | Static plan | 67.4 | 57.4 | 10.0 (4.2, 15.8) | 0.004 | 10/10 | +22 |
|  | 50 µg/L, 200 m | 20 days | Adaptive | 67.4 | 61.3 | 6.1 (2.5, 9.8) | 0.004 | 10/10 | +11 |
| Census, no kit error | 10 µg/L, 100 m | primary | Door-to-door | 9.2 | 5.0 | 4.2 (1.8, 6.5) | 0.003 | 10/10 | +66 |
|  | 10 µg/L, 100 m | primary | Static plan | 9.2 | 6.5 | 2.7 (0.5, 4.9) | 0.021 | 9/10 | +35 |
|  | 10 µg/L, 100 m | primary | Adaptive | 9.2 | 8.8 | 0.4 (-0.2, 0.9) | 0.174 | 7/10 | +4 |
|  | 50 µg/L, 100 m | primary | Door-to-door | 12.3 | 6.9 | 5.4 (2.2, 8.7) | 0.005 | 10/10 | +71 |
|  | 50 µg/L, 100 m | primary | Static plan | 12.3 | 8.6 | 3.6 (1.5, 5.7) | 0.004 | 10/10 | +48 |
|  | 50 µg/L, 100 m | primary | Adaptive | 12.3 | 10.6 | 1.7 (0.6, 2.8) | 0.006 | 9/10 | +18 |
|  | 10 µg/L, 100 m | 5 days | Door-to-door | 16.0 | 8.3 | 7.7 (3.5, 11.9) | 0.003 | 9/10 | +77 |
|  | 10 µg/L, 100 m | 5 days | Static plan | 16.0 | 10.7 | 5.2 (2.2, 8.3) | 0.004 | 10/10 | +41 |
|  | 10 µg/L, 100 m | 5 days | Adaptive | 16.0 | 15.6 | 0.4 (-0.1, 0.9) | 0.077 | 7/10 | +3 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 20.9 | 12.1 | 8.8 (4.3, 13.3) | 0.002 | 10/10 | +67 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 20.9 | 14.6 | 6.3 (3.2, 9.4) | 0.001 | 10/10 | +47 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 20.9 | 17.5 | 3.4 (1.8, 5.0) | <0.001 | 10/10 | +21 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 28.9 | 17.8 | 11.1 (5.0, 17.3) | 0.003 | 10/10 | +55 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 28.9 | 21.9 | 7.0 (2.9, 11.1) | 0.004 | 10/10 | +29 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 28.9 | 27.1 | 1.8 (-0.0, 3.7) | 0.051 | 6/10 | +6 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 39.3 | 24.6 | 14.7 (7.5, 21.9) | 0.001 | 10/10 | +55 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 39.3 | 28.7 | 10.7 (6.2, 15.1) | <0.001 | 10/10 | +40 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 39.3 | 34.3 | 5.0 (2.9, 7.0) | <0.001 | 10/10 | +15 |
|  | 10 µg/L, 100 m | 20 days | Door-to-door | 44.7 | 36.8 | 7.9 (3.8, 12.1) | 0.002 | 10/10 | +23 |
|  | 10 µg/L, 100 m | 20 days | Static plan | 44.7 | 39.4 | 5.3 (2.9, 7.8) | <0.001 | 10/10 | +14 |
|  | 10 µg/L, 100 m | 20 days | Adaptive | 44.7 | 41.4 | 3.2 (0.4, 6.1) | 0.030 | 6/10 | +8 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 65.5 | 50.6 | 14.9 (8.3, 21.5) | <0.001 | 10/10 | +29 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 65.5 | 52.2 | 13.3 (7.3, 19.3) | <0.001 | 10/10 | +29 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 65.5 | 58.8 | 6.7 (3.9, 9.6) | <0.001 | 10/10 | +13 |
| Census, thinned wells | 50 µg/L, 100 m, 25% of wells | primary | Door-to-door | 6.9 | 4.4 | 2.5 (0.3, 4.7) | 0.030 | 7/10 | +43 |
|  | 50 µg/L, 100 m, 25% of wells | primary | Static plan | 6.9 | 5.6 | 1.2 (0.3, 2.2) | 0.013 | 9/10 | +19 |
|  | 50 µg/L, 100 m, 25% of wells | primary | Adaptive | 6.9 | 6.4 | 0.5 (-0.2, 1.2) | 0.145 | 7/10 | +8 |
|  | 50 µg/L, 100 m, 50% of wells | primary | Door-to-door | 8.5 | 4.1 | 4.4 (1.1, 7.7) | 0.015 | 9/10 | +90 |
|  | 50 µg/L, 100 m, 50% of wells | primary | Static plan | 8.5 | 6.1 | 2.5 (0.9, 4.0) | 0.005 | 7/10 | +47 |
|  | 50 µg/L, 100 m, 50% of wells | primary | Adaptive | 8.5 | 7.5 | 1.1 (0.2, 1.9) | 0.019 | 8/10 | +18 |
|  | 50 µg/L, 100 m, 25% of wells | 5 days | Door-to-door | 35.7 | 28.9 | 6.8 (3.9, 9.7) | <0.001 | 10/10 | +23 |
|  | 50 µg/L, 100 m, 25% of wells | 5 days | Static plan | 35.7 | 32.6 | 3.1 (1.4, 4.8) | 0.003 | 9/10 | +10 |
|  | 50 µg/L, 100 m, 25% of wells | 5 days | Adaptive | 35.7 | 33.3 | 2.4 (0.8, 4.0) | 0.009 | 9/10 | +7 |
|  | 50 µg/L, 100 m, 50% of wells | 5 days | Door-to-door | 27.4 | 16.6 | 10.8 (2.8, 18.7) | 0.014 | 9/10 | +63 |
|  | 50 µg/L, 100 m, 50% of wells | 5 days | Static plan | 27.4 | 20.4 | 6.9 (3.3, 10.5) | 0.002 | 10/10 | +38 |
|  | 50 µg/L, 100 m, 50% of wells | 5 days | Adaptive | 27.4 | 24.7 | 2.7 (0.5, 4.9) | 0.021 | 8/10 | +14 |
|  | 50 µg/L, 100 m, 25% of wells | 10 days | Door-to-door | 46.6 | 44.7 | 1.9 (-0.2, 4.0) | 0.070 | 4/10 | +6 |
|  | 50 µg/L, 100 m, 25% of wells | 10 days | Static plan | 46.6 | 45.4 | 1.2 (-1.2, 3.6) | 0.295 | 3/10 | +4 |
|  | 50 µg/L, 100 m, 25% of wells | 10 days | Adaptive | 46.6 | 45.5 | 1.1 (-0.8, 3.0) | 0.234 | 3/10 | +4 |
|  | 50 µg/L, 100 m, 50% of wells | 10 days | Door-to-door | 45.5 | 35.1 | 10.4 (2.1, 18.8) | 0.020 | 10/10 | +30 |
|  | 50 µg/L, 100 m, 50% of wells | 10 days | Static plan | 45.5 | 38.1 | 7.4 (3.5, 11.4) | 0.002 | 9/10 | +24 |
|  | 50 µg/L, 100 m, 50% of wells | 10 days | Adaptive | 45.5 | 40.6 | 4.9 (1.7, 8.1) | 0.008 | 9/10 | +14 |
|  | 50 µg/L, 100 m, 25% of wells | 20 days | Door-to-door | 49.2 | 49.2 | 0.0 (0.0, 0.0) | - | 0/10 | +0 |
|  | 50 µg/L, 100 m, 25% of wells | 20 days | Static plan | 49.2 | 49.2 | 0.0 (0.0, 0.0) | - | 0/10 | +0 |
|  | 50 µg/L, 100 m, 25% of wells | 20 days | Adaptive | 49.2 | 49.2 | 0.0 (0.0, 0.0) | - | 0/10 | +0 |
|  | 50 µg/L, 100 m, 50% of wells | 20 days | Door-to-door | 59.5 | 56.6 | 2.9 (-0.5, 6.3) | 0.087 | 4/10 | +7 |
|  | 50 µg/L, 100 m, 50% of wells | 20 days | Static plan | 59.5 | 56.9 | 2.7 (-1.0, 6.3) | 0.138 | 4/10 | +8 |
|  | 50 µg/L, 100 m, 50% of wells | 20 days | Adaptive | 59.5 | 57.5 | 2.1 (-0.9, 5.0) | 0.144 | 4/10 | +6 |
| Census, 10 min per test | 50 µg/L, 100 m | primary | Door-to-door | 20.3 | 11.8 | 8.5 (3.3, 13.7) | 0.005 | 10/10 | +66 |
|  | 50 µg/L, 100 m | primary | Static plan | 20.3 | 14.8 | 5.5 (2.9, 8.0) | <0.001 | 9/10 | +43 |
|  | 50 µg/L, 100 m | primary | Adaptive | 20.3 | 17.6 | 2.7 (1.1, 4.3) | 0.004 | 9/10 | +17 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 31.8 | 20.6 | 11.1 (4.2, 18.1) | 0.005 | 10/10 | +51 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 31.8 | 23.7 | 8.1 (5.0, 11.2) | <0.001 | 10/10 | +39 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 31.8 | 28.2 | 3.6 (1.2, 5.9) | 0.007 | 9/10 | +14 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 54.4 | 42.7 | 11.6 (4.9, 18.4) | 0.004 | 10/10 | +27 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 54.4 | 45.1 | 9.3 (4.2, 14.4) | 0.003 | 9/10 | +26 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 54.4 | 48.8 | 5.6 (2.6, 8.6) | 0.002 | 10/10 | +13 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 71.2 | 68.3 | 2.9 (-0.8, 6.6) | 0.109 | 4/10 | +7 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 71.2 | 66.9 | 4.3 (-1.0, 9.5) | 0.099 | 4/10 | +11 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 71.2 | 68.8 | 2.4 (-0.9, 5.7) | 0.135 | 4/10 | +6 |
| Census, about 12 tests per day | 50 µg/L, 100 m | primary | Door-to-door | 7.2 | 3.8 | 3.4 (1.0, 5.8) | 0.010 | 9/10 | +79 |
|  | 50 µg/L, 100 m | primary | Static plan | 7.2 | 5.8 | 1.3 (-0.1, 2.8) | 0.070 | 8/10 | +28 |
|  | 50 µg/L, 100 m | primary | Adaptive | 7.2 | 6.4 | 0.8 (0.3, 1.3) | 0.005 | 9/10 | +14 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 12.4 | 6.8 | 5.6 (1.8, 9.3) | 0.009 | 10/10 | +74 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 12.4 | 9.6 | 2.8 (0.7, 4.9) | 0.016 | 9/10 | +32 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 12.4 | 10.9 | 1.4 (0.7, 2.2) | 0.002 | 10/10 | +14 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 24.8 | 14.8 | 10.0 (4.0, 15.9) | 0.004 | 10/10 | +63 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 24.8 | 18.2 | 6.6 (3.0, 10.2) | 0.003 | 10/10 | +39 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 24.8 | 21.6 | 3.1 (1.3, 5.0) | 0.004 | 9/10 | +17 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 45.2 | 30.7 | 14.6 (7.4, 21.8) | 0.001 | 10/10 | +46 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 45.2 | 34.3 | 10.9 (6.1, 15.7) | <0.001 | 10/10 | +35 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 45.2 | 40.3 | 4.9 (3.0, 6.8) | <0.001 | 9/10 | +15 |
| 2012-13, about 12 tests per day | 50 µg/L, 100 m | primary | Door-to-door | 11.2 | 4.9 | 6.3 (2.9, 9.7) | <0.001 | 38/52 | +46 |
|  | 50 µg/L, 100 m | primary | Static plan | 11.2 | 8.7 | 2.5 (1.1, 3.8) | <0.001 | 36/52 | +28 |
|  | 50 µg/L, 100 m | primary | Adaptive | 11.2 | 9.4 | 1.8 (0.6, 2.9) | 0.003 | 35/52 | +24 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 17.0 | 8.2 | 8.7 (4.3, 13.2) | <0.001 | 41/52 | +39 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 17.0 | 13.3 | 3.7 (1.8, 5.6) | <0.001 | 36/52 | +24 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 17.0 | 14.9 | 2.0 (0.7, 3.4) | 0.005 | 38/52 | +19 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 29.8 | 15.5 | 14.3 (8.8, 19.9) | <0.001 | 48/52 | +46 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 29.8 | 22.7 | 7.2 (4.7, 9.6) | <0.001 | 47/52 | +34 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 29.8 | 25.5 | 4.3 (2.6, 5.9) | <0.001 | 41/52 | +18 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 44.6 | 30.3 | 14.3 (9.5, 19.1) | <0.001 | 46/52 | +44 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 44.6 | 36.0 | 8.5 (6.4, 10.7) | <0.001 | 41/52 | +41 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 44.6 | 39.6 | 5.0 (3.1, 6.9) | <0.001 | 41/52 | +15 |
| 2012-13 with 2000-01 values (11 blocks) | 10 µg/L, 100 m | primary | Door-to-door | 11.3 | 7.2 | 4.1 (-1.6, 9.7) | 0.137 | 10/11 | +20 |
|  | 10 µg/L, 100 m | primary | Static plan | 11.3 | 9.2 | 2.1 (-0.1, 4.4) | 0.062 | 9/11 | +16 |
|  | 10 µg/L, 100 m | primary | Adaptive | 11.3 | 9.5 | 1.8 (-0.2, 3.7) | 0.074 | 10/11 | +17 |
|  | 50 µg/L, 100 m | primary | Door-to-door | 17.2 | 7.1 | 10.0 (-1.1, 21.2) | 0.073 | 11/11 | +56 |
|  | 50 µg/L, 100 m | primary | Static plan | 17.2 | 13.9 | 3.3 (1.3, 5.3) | 0.004 | 10/11 | +35 |
|  | 50 µg/L, 100 m | primary | Adaptive | 17.2 | 15.1 | 2.1 (0.7, 3.4) | 0.006 | 11/11 | +13 |
|  | 10 µg/L, 100 m | 5 days | Door-to-door | 11.7 | 6.9 | 4.8 (-3.0, 12.7) | 0.200 | 8/11 | +18 |
|  | 10 µg/L, 100 m | 5 days | Static plan | 11.7 | 10.3 | 1.4 (-0.8, 3.6) | 0.181 | 7/11 | +6 |
|  | 10 µg/L, 100 m | 5 days | Adaptive | 11.7 | 10.9 | 0.8 (0.1, 1.6) | 0.037 | 10/11 | +9 |
|  | 50 µg/L, 100 m | 5 days | Door-to-door | 17.0 | 6.8 | 10.2 (-3.2, 23.6) | 0.121 | 11/11 | +49 |
|  | 50 µg/L, 100 m | 5 days | Static plan | 17.0 | 14.5 | 2.5 (0.1, 4.8) | 0.041 | 9/11 | +19 |
|  | 50 µg/L, 100 m | 5 days | Adaptive | 17.0 | 16.1 | 0.9 (-0.2, 2.0) | 0.090 | 7/11 | +6 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 23.1 | 13.2 | 9.8 (-2.1, 21.8) | 0.095 | 10/11 | +32 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 23.1 | 16.7 | 6.3 (1.3, 11.3) | 0.018 | 10/11 | +31 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 23.1 | 18.6 | 4.5 (0.2, 8.8) | 0.041 | 10/11 | +20 |
|  | 50 µg/L, 100 m | 10 days | Door-to-door | 28.7 | 13.4 | 15.3 (-0.1, 30.7) | 0.052 | 11/11 | +56 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 28.7 | 23.0 | 5.7 (2.3, 9.1) | 0.004 | 10/11 | +31 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 28.7 | 25.6 | 3.1 (0.1, 6.1) | 0.047 | 9/11 | +9 |
|  | 10 µg/L, 100 m | 20 days | Door-to-door | 39.9 | 26.5 | 13.4 (4.2, 22.6) | 0.009 | 11/11 | +35 |
|  | 10 µg/L, 100 m | 20 days | Static plan | 39.9 | 28.6 | 11.3 (6.2, 16.3) | <0.001 | 11/11 | +39 |
|  | 10 µg/L, 100 m | 20 days | Adaptive | 39.9 | 33.3 | 6.7 (1.4, 11.9) | 0.018 | 10/11 | +17 |
|  | 50 µg/L, 100 m | 20 days | Door-to-door | 48.0 | 27.7 | 20.3 (10.4, 30.3) | 0.001 | 11/11 | +56 |
|  | 50 µg/L, 100 m | 20 days | Static plan | 48.0 | 36.3 | 11.7 (8.4, 15.0) | <0.001 | 11/11 | +40 |
|  | 50 µg/L, 100 m | 20 days | Adaptive | 48.0 | 41.9 | 6.2 (2.2, 10.2) | 0.006 | 10/11 | +13 |
| Census, capacity 5 households | 50 µg/L, 100 m | 10 days | Door-to-door | 24.7 | 18.9 | 5.8 (1.7, 9.8) | 0.010 | 8/10 | +26 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 24.7 | 19.7 | 5.0 (1.9, 8.2) | 0.006 | 10/10 | +25 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 24.7 | 21.5 | 3.2 (0.2, 6.2) | 0.037 | 8/10 | +12 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 16.4 | 11.5 | 4.8 (1.9, 7.7) | 0.005 | 10/10 | +37 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 16.4 | 13.3 | 3.1 (0.0, 6.2) | 0.050 | 7/10 | +19 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 16.4 | 15.0 | 1.4 (-0.5, 3.3) | 0.135 | 8/10 | +6 |
| Census, capacity 5, optimal assignment | 50 µg/L, 100 m | 10 days | Door-to-door | 26.7 | 19.9 | 6.8 (2.0, 11.6) | 0.010 | 8/10 | +29 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 26.7 | 20.7 | 6.0 (2.5, 9.5) | 0.003 | 10/10 | +29 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 26.7 | 22.6 | 4.1 (0.5, 7.7) | 0.031 | 9/10 | +15 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 17.9 | 12.2 | 5.6 (2.0, 9.2) | 0.006 | 10/10 | +40 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 17.9 | 14.3 | 3.6 (0.2, 7.0) | 0.042 | 7/10 | +20 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 17.9 | 16.2 | 1.6 (-0.6, 3.9) | 0.128 | 8/10 | +7 |
| Census, expected switching | 50 µg/L, 100 m | 10 days | Door-to-door | 19.7 | 14.1 | 5.6 (2.5, 8.7) | 0.003 | 10/10 | +38 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 19.7 | 14.5 | 5.2 (2.5, 7.9) | 0.002 | 10/10 | +37 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 19.7 | 16.6 | 3.1 (1.3, 4.8) | 0.003 | 10/10 | +19 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 14.7 | 9.7 | 5.0 (2.9, 7.1) | <0.001 | 10/10 | +49 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 14.7 | 11.9 | 2.8 (1.0, 4.7) | 0.007 | 9/10 | +22 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 14.7 | 13.8 | 0.9 (-0.1, 1.9) | 0.064 | 9/10 | +6 |
| 2012-13, capacity 5 households | 50 µg/L, 100 m | 10 days | Door-to-door | 30.3 | 19.5 | 10.8 (5.2, 16.3) | <0.001 | 34/52 | +12 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 30.3 | 24.0 | 6.3 (3.8, 8.9) | <0.001 | 43/52 | +20 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 30.3 | 26.5 | 3.8 (2.0, 5.7) | <0.001 | 34/52 | +9 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 21.7 | 16.1 | 5.6 (2.4, 8.9) | <0.001 | 30/52 | +6 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 21.7 | 17.4 | 4.3 (2.6, 6.1) | <0.001 | 39/52 | +19 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 21.7 | 18.1 | 3.7 (1.9, 5.4) | <0.001 | 36/52 | +16 |
| 2012-13, capacity 5, optimal assignment | 50 µg/L, 100 m | 10 days | Door-to-door | 31.4 | 20.1 | 11.3 (5.6, 17.0) | <0.001 | 34/52 | +14 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 31.4 | 24.9 | 6.5 (4.0, 9.0) | <0.001 | 44/52 | +22 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 31.4 | 27.3 | 4.1 (2.2, 5.9) | <0.001 | 38/52 | +11 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 22.5 | 16.8 | 5.7 (2.4, 9.1) | 0.001 | 30/52 | +6 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 22.5 | 18.1 | 4.5 (2.7, 6.2) | <0.001 | 38/52 | +19 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 22.5 | 18.8 | 3.8 (2.0, 5.5) | <0.001 | 37/52 | +17 |
| 2012-13, expected switching | 50 µg/L, 100 m | 10 days | Door-to-door | 23.9 | 15.6 | 8.3 (4.6, 12.0) | <0.001 | 39/52 | +22 |
|  | 50 µg/L, 100 m | 10 days | Static plan | 23.9 | 18.5 | 5.4 (3.6, 7.1) | <0.001 | 47/52 | +33 |
|  | 50 µg/L, 100 m | 10 days | Adaptive | 23.9 | 20.3 | 3.6 (2.3, 4.9) | <0.001 | 47/52 | +19 |
|  | 10 µg/L, 100 m | 10 days | Door-to-door | 18.1 | 13.2 | 4.9 (2.7, 7.0) | <0.001 | 41/52 | +19 |
|  | 10 µg/L, 100 m | 10 days | Static plan | 18.1 | 14.2 | 4.0 (2.6, 5.3) | <0.001 | 43/52 | +27 |
|  | 10 µg/L, 100 m | 10 days | Adaptive | 18.1 | 14.9 | 3.2 (2.0, 4.4) | <0.001 | 44/52 | +23 |

<!-- spec: L{1.6cm}L{2.4cm}R{1.6cm}R{1.6cm}L{2.4cm}R{1.0cm}R{1.0cm} -->
**Table S2.** The Gaussian-process learner compared with the other learners (2000-01 census, 100 m, kit error, primary effort; separate run with 2 random splits and 4 runs per block).

| Threshold (µg/L) | Learner compared | Gaussian process (%) | Other learner (%) | Difference (95% CI) | *p* | Blocks |
|---|---|---|---|---|---|---|
| 50 | Random forest | 10.5 | 10.2 | 0.3 (-0.7, 1.4) | 0.505 | 5/10 |
|  | LightGBM | 10.5 | 10.3 | 0.2 (-0.4, 0.9) | 0.437 | 6/10 |
|  | kNN | 10.5 | 10.2 | 0.3 (-0.1, 0.7) | 0.148 | 7/10 |
| 10 | Random forest | 8.4 | 7.9 | 0.5 (-0.5, 1.5) | 0.279 | 6/10 |
|  | LightGBM | 8.4 | 7.8 | 0.6 (-0.3, 1.6) | 0.177 | 6/10 |
|  | kNN | 8.4 | 8.4 | 0.0 (-0.2, 0.3) | 0.689 | 5/10 |

<!-- spec: L{2.6cm}R{1.2cm}L{1.6cm}L{1.8cm}R{1.2cm}R{1.4cm}L{2.4cm}R{1.0cm}R{1.0cm} -->
**Table S3.** Exposed households protected after ten team-days, by tertile (within each block) of the local share of safe wells within 200 m; learning compared with door-to-door testing and the static plan.

| Survey | Threshold (µg/L) | Tertile | Comparator | Learning (%) | Comparator (%) | Difference (95% CI) | *p* | Blocks |
|---|---|---|---|---|---|---|---|---|
| 2000-01 census | 50 | fewest safe | Door-to-door | 32.9 | 16.3 | 16.5 (8.4, 24.7) | 0.001 | 10/10 |
|  | 50 | fewest safe | Static plan | 32.9 | 16.0 | 16.9 (9.4, 24.3) | <0.001 | 10/10 |
|  | 50 | middle | Door-to-door | 33.7 | 27.5 | 6.2 (-3.2, 15.6) | 0.172 | 5/10 |
|  | 50 | middle | Static plan | 33.7 | 30.6 | 3.1 (-4.8, 11.0) | 0.396 | 5/10 |
|  | 50 | most safe | Door-to-door | 18.6 | 27.0 | -8.4 (-19.9, 3.1) | 0.133 | 3/10 |
|  | 50 | most safe | Static plan | 18.6 | 28.0 | -9.3 (-17.9, -0.8) | 0.036 | 2/10 |
|  | 10 | fewest safe | Door-to-door | 7.6 | 5.8 | 1.8 (-2.3, 5.9) | 0.342 | 6/10 |
|  | 10 | fewest safe | Static plan | 7.6 | 4.4 | 3.1 (0.3, 6.0) | 0.034 | 7/10 |
|  | 10 | middle | Door-to-door | 32.0 | 20.8 | 11.1 (2.1, 20.2) | 0.021 | 10/10 |
|  | 10 | middle | Static plan | 32.0 | 22.6 | 9.4 (1.4, 17.3) | 0.026 | 8/10 |
|  | 10 | most safe | Door-to-door | 38.2 | 25.2 | 13.0 (2.0, 24.0) | 0.026 | 8/10 |
|  | 10 | most safe | Static plan | 38.2 | 38.1 | 0.1 (-10.5, 10.6) | 0.989 | 5/10 |
| 2012-13 upazila survey | 50 | fewest safe | Door-to-door | 40.0 | 18.3 | 21.8 (16.0, 27.5) | <0.001 | 48/52 |
|  | 50 | fewest safe | Static plan | 40.0 | 27.3 | 12.7 (9.2, 16.2) | <0.001 | 46/52 |
|  | 50 | middle | Door-to-door | 30.9 | 24.5 | 6.3 (1.2, 11.5) | 0.017 | 31/52 |
|  | 50 | middle | Static plan | 30.9 | 29.2 | 1.7 (-2.2, 5.5) | 0.386 | 23/52 |
|  | 50 | most safe | Door-to-door | 13.7 | 21.5 | -7.9 (-11.1, -4.6) | <0.001 | 5/52 |
|  | 50 | most safe | Static plan | 13.7 | 19.5 | -5.8 (-10.6, -1.1) | 0.017 | 11/52 |
|  | 10 | fewest safe | Door-to-door | 27.5 | 14.3 | 13.3 (8.4, 18.1) | <0.001 | 45/52 |
|  | 10 | fewest safe | Static plan | 27.5 | 17.7 | 9.9 (6.9, 12.8) | <0.001 | 47/52 |
|  | 10 | middle | Door-to-door | 28.3 | 23.5 | 4.8 (2.0, 7.7) | 0.001 | 33/52 |
|  | 10 | middle | Static plan | 28.3 | 25.4 | 2.9 (-0.3, 6.1) | 0.075 | 29/52 |
|  | 10 | most safe | Door-to-door | 21.0 | 21.0 | -0.0 (-3.6, 3.6) | 0.998 | 20/52 |
|  | 10 | most safe | Static plan | 21.0 | 21.3 | -0.3 (-3.8, 3.1) | 0.840 | 22/52 |

<!-- spec: L{1.6cm}L{8.0cm}L{3.8cm}L{3.6cm} -->
**Table S4.** Design and analysis history. Earlier versions were evaluated on held-out blocks before the present design was fixed. The outcome, score and comparators changed between versions as shown. The primary endpoint of v6 was declared before its final runs. Note: the Scopus search cited in the Introduction used TITLE-ABS-KEY(arsenic AND (well∗ OR tubewell∗) AND (test∗ OR screening OR sampling)), 1995-2026, retrieved 24 November 2026 (5,348 records, 5,212 with reference lists).

| Version | Design | Evaluated on | Status |
|---|---|---|---|
| v1 (pilot) | Outcome 'access' (household with a tested-safe well within 100 m); test counts, no travel; random forest learner | Development blocks only | Replaced: the outcome counted households whose own well was already safe |
| v2 | Access outcome; 10 min per test, then amended (before viewing test results) to 20 min and a 10-day horizon; random-forest headline; uncertainty sampling | Five test blocks (first test-block evaluation) | Seeding error found by internal review; re-run as v3 |
| v3 | As v2 with shared random numbers; oracle, risk-map plan, capacity and distance-decay analyses | Five test blocks (second look) | Replaced: access outcome judged inappropriate for public health |
| v4 | Cross-fitting run of v3 started on the other half | Stopped before completion | Superseded by the v5 outcome change |
| v5 | Protection outcome; look-ahead score (weight 0.1 for all policies); Gaussian-process headline (chosen on development blocks); uncertainty sampling and risk-map plan dropped; 10 runs, 20 days | 10 census blocks (cross-fitted); 2012-13 upazila survey (first look, kit readings as truth) | Replaced after a second internal review |
| v6 (this paper) | Per-policy look-ahead weight; uncertainty sampling restored; repeated random splits; primary endpoint (5 team-days per 1,000 wells, Holm) declared before final runs; 2012-13 truth imputed from kit-laboratory pairs; 100 m link check; field realism, capacity and switching outcomes; non-overlap set defined as ≥20 wells within 100 m of a census well | 10 census blocks (5 splits); 52 upazila blocks (2 splits; second look) | Reported |

<!-- spec: L{1.8cm}L{1.6cm}R{0.8cm}R{1.1cm}L{2.4cm}L{1.5cm}L{2.4cm}L{2.4cm}L{1.4cm} -->
**Table S5.** Further tests of the six primary comparisons (learning against each comparator; 5 team-days per 1,000 wells, 50 µg/L, 100 m), in percentage points. Permutation: paired sign-flip test, exact for the 10 census blocks, 200,000 random patterns otherwise; Holm adjustment over the six comparisons for each test. Super-blocks: 17 upazila cells of 4 km × 4 km, permutation *p*. Confirmatory: the five census blocks never used for a design choice, exact permutation *p* (smallest attainable 0.0625). MC SE: Monte Carlo standard error of a block's mean difference over its runs, against the standard deviation of the block means.

| Survey | Comparator | Blocks | Median difference | Holm *p*: *t*; permutation; Wilcoxon | Leave one block out | Super-blocks (95% CI); *p* | Confirmatory (95% CI); *p* | MC SE / SD between blocks |
|---|---|---|---|---|---|---|---|---|
| 2000-01 census | Door-to-door | 10 | 3.3 | 0.011; 0.006; 0.006 | 3.3 to 4.4 | - | 4.5 (-0.1, 9.0); 0.0625 | 0.77 / 3.51 |
|  | Static plan | 10 | 2.2 | 0.011; 0.008; 0.010 | 2.3 to 3.3 | - | 4.2 (1.0, 7.5); 0.0625 | 0.60 / 2.67 |
|  | Adaptive | 10 | 1.4 | <0.001; 0.006; 0.006 | 1.2 to 1.4 | - | 1.1 (0.3, 1.9); 0.0625 | 0.41 / 0.67 |
| 2012-13 upazila survey | Door-to-door | 52 | 3.0 | <0.001; <0.001; <0.001 | 7.4 to 8.6 | 7.8 (2.0, 13.6); 0.002 | - | 1.86 / 14.38 |
|  | Static plan | 52 | 1.9 | 0.001; <0.001; <0.001 | 2.9 to 3.7 | 3.5 (0.9, 6.1); <0.001 | - | 1.27 / 6.37 |
|  | Adaptive | 52 | 1.0 | 0.008; <0.001; <0.001 | 1.6 to 2.4 | 2.2 (0.6, 3.9); <0.001 | - | 1.11 / 4.98 |

<!-- spec: L{3.2cm}L{1.9cm}R{1.5cm}R{1.6cm}R{1.6cm}R{1.4cm}R{2.0cm}R{2.0cm} -->
**Table S6.** Estimated field cost per person protected in the simulation at the primary effort (5 team-days per 1,000 wells, 50 µg/L, 100 m; pooled over blocks), under the three costings of Text S1 with 8 persons per well, and under the time-based costing with 5 or 10 persons per well. This is a field cost per simulated person protected, not a programme cost: transport to the area, training, smartphones, software, household communication, programme management and monitoring are excluded.

| Survey | Policy | Tests per team-day | Time-based (US$) | Time plus kit (US$) | Per test (US$) | Time-based, 5 persons per well (US$) | Time-based, 10 persons per well (US$) |
|---|---|---|---|---|---|---|---|
| 2000-01 census | Door-to-door | 17.2 | 0.56 | 0.57 | 0.80 | 0.89 | 0.45 |
|  | Static plan | 16.6 | 0.49 | 0.50 | 0.68 | 0.78 | 0.39 |
|  | Adaptive | 16.0 | 0.41 | 0.41 | 0.54 | 0.65 | 0.32 |
|  | Learning | 16.2 | 0.35 | 0.35 | 0.47 | 0.55 | 0.28 |
| 2012-13 upazila survey | Door-to-door | 17.4 | 0.62 | 0.65 | 0.91 | 1.00 | 0.50 |
|  | Static plan | 16.6 | 0.55 | 0.56 | 0.75 | 0.87 | 0.44 |
|  | Adaptive | 15.9 | 0.49 | 0.50 | 0.65 | 0.79 | 0.39 |
|  | Learning | 15.7 | 0.41 | 0.42 | 0.53 | 0.65 | 0.33 |
| Census, field realism | Door-to-door | 14.1 | 0.66 | 0.67 | 0.78 | 1.06 | 0.53 |
|  | Static plan | 13.1 | 0.58 | 0.58 | 0.63 | 0.93 | 0.46 |
|  | Adaptive | 12.7 | 0.53 | 0.53 | 0.56 | 0.85 | 0.42 |
|  | Learning | 12.5 | 0.48 | 0.49 | 0.50 | 0.77 | 0.39 |
| Census, about 12 tests per day | Door-to-door | 12.0 | 0.89 | 0.89 | 0.89 | 1.42 | 0.71 |
|  | Static plan | 11.6 | 0.64 | 0.63 | 0.61 | 1.02 | 0.51 |
|  | Adaptive | 11.1 | 0.57 | 0.56 | 0.52 | 0.91 | 0.45 |
|  | Learning | 11.3 | 0.50 | 0.49 | 0.47 | 0.79 | 0.40 |
| 2012-13, about 12 tests per day | Door-to-door | 12.1 | 0.92 | 0.92 | 0.93 | 1.47 | 0.74 |
|  | Static plan | 11.5 | 0.81 | 0.81 | 0.78 | 1.30 | 0.65 |
|  | Adaptive | 11.0 | 0.78 | 0.78 | 0.72 | 1.25 | 0.63 |
|  | Learning | 10.9 | 0.63 | 0.63 | 0.57 | 1.01 | 0.50 |

<!-- spec: L{2.0cm}L{2.4cm}R{1.2cm}L{1.8cm}R{1.4cm}R{1.2cm}R{1.45cm}L{2.2cm}R{1.0cm}R{0.9cm} -->
**Table S7.** Sensitivity of the primary comparisons (5 team-days per 1,000 wells, 100 m) to measurement assumptions of the Gaussian process and to the spatial separation of fitting and evaluated wells: kit readings of 0 set to 5 µg/L (half the lowest non-zero category) instead of 1 µg/L, in both surveys; and the kit-error variance of the 944 kit-laboratory pairs (0.113 in squared $\log_{10}$ units) added to the census nugget (Text S1); and a 600 m exclusion buffer, removing fitting wells within 600 m of any evaluated well (both surveys, 50 µg/L). Same design as the main analysis; paired *t*-test over blocks, unadjusted.

| Survey | Analysis | Threshold (µg/L) | Comparator | Learning, main analysis (%) | Learning (%) | Comparator (%) | Difference (95% CI) | *p* | Blocks |
|---|---|---|---|---|---|---|---|---|---|
| 2000-01 census | kit reading 0 set to 5 µg/L | 50 | Door-to-door | 10.3 | 10.3 | 6.3 | 4.0 (1.5, 6.6) | 0.006 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.3 | 7.4 | 2.9 (1.0, 4.7) | 0.007 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.3 | 9.0 | 1.4 (0.8, 1.9) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 8.1 | 4.4 | 3.7 (1.9, 5.4) | <0.001 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 8.1 | 5.9 | 2.2 (0.7, 3.6) | 0.008 | 9/10 |
|  |  | 10 | Adaptive | 8.2 | 8.1 | 7.6 | 0.4 (-0.1, 1.0) | 0.102 | 8/10 |
| 2012-13 upazila survey | kit reading 0 set to 5 µg/L | 50 | Door-to-door | 15.6 | 15.7 | 7.2 | 8.5 (4.5, 12.4) | <0.001 | 44/52 |
|  |  | 50 | Static plan | 15.6 | 15.7 | 12.0 | 3.7 (2.2, 5.1) | <0.001 | 41/52 |
|  |  | 50 | Adaptive | 15.6 | 15.7 | 13.2 | 2.5 (1.3, 3.7) | <0.001 | 42/52 |
|  |  | 10 | Door-to-door | 10.0 | 10.1 | 5.9 | 4.3 (2.7, 5.8) | <0.001 | 48/52 |
|  |  | 10 | Static plan | 10.0 | 10.1 | 7.0 | 3.1 (1.9, 4.3) | <0.001 | 45/52 |
|  |  | 10 | Adaptive | 10.0 | 10.1 | 8.4 | 1.8 (0.9, 2.6) | <0.001 | 42/52 |
| 2000-01 census | kit-error variance added to nugget | 50 | Door-to-door | 10.3 | 10.2 | 6.3 | 4.0 (1.4, 6.5) | 0.006 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.2 | 7.4 | 2.8 (0.9, 4.7) | 0.009 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.2 | 9.0 | 1.3 (0.9, 1.7) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 8.2 | 4.4 | 3.8 (2.1, 5.5) | <0.001 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 8.2 | 5.9 | 2.3 (0.8, 3.8) | 0.006 | 9/10 |
|  |  | 10 | Adaptive | 8.2 | 8.2 | 7.6 | 0.6 (-0.0, 1.2) | 0.053 | 8/10 |
|  | 600 m exclusion buffer around evaluated wells | 50 | Door-to-door | 10.3 | 10.4 | 6.3 | 4.1 (1.7, 6.5) | 0.004 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.4 | 7.4 | 3.0 (1.3, 4.7) | 0.003 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.4 | 8.7 | 1.7 (0.8, 2.6) | 0.002 | 10/10 |
| 2012-13 upazila survey | 600 m exclusion buffer around evaluated wells | 50 | Door-to-door | 15.6 | 15.5 | 7.2 | 8.3 (4.3, 12.2) | <0.001 | 44/52 |
|  |  | 50 | Static plan | 15.6 | 15.5 | 11.8 | 3.6 (2.0, 5.2) | <0.001 | 39/52 |
|  |  | 50 | Adaptive | 15.6 | 15.5 | 13.4 | 2.0 (0.7, 3.4) | 0.003 | 41/52 |

<!-- spec: L{5.0cm}R{1.6cm}R{1.4cm}R{2.6cm}R{2.0cm} -->
**Table S8.** Uncertainty of the imputed laboratory truth in the 2012-13 upazila survey. The 944 kit-laboratory pairs were resampled with replacement. The share of the 46,976 wells truly safe is from 200 bootstrap samples, and the policy comparisons (5 team-days per 1,000 wells, 50 µg/L, 100 m; mean over 52 blocks) are from 20 bootstrap replicates of the campaigns, each with its own resampled pairs shared by all blocks and policies.

| Quantity | Replicates | Mean | 2.5-97.5 percentile | Replicates positive |
|---|---|---|---|---|
| truly safe at 50 µg/L (%) | 200 | 60.4 | 59.1 to 61.8 | 200 |
| truly safe at 10 µg/L (%) | 200 | 42.0 | 40.3 to 43.3 | 200 |
| learning protected (%) | 20 | 15.6 | 14.7 to 16.8 | 20 |
| gain vs door-to-door (pp) | 20 | 8.5 | 7.1 to 9.7 | 20 |
| relative gain vs door-to-door (%) | 20 | 53.6 | 36.0 to 70.8 | 20 |
| gain vs static plan (pp) | 20 | 3.9 | 2.9 to 5.0 | 20 |
| relative gain vs static plan (%) | 20 | 34.0 | 26.8 to 45.4 | 20 |
| gain vs adaptive (pp) | 20 | 2.4 | 1.4 to 3.6 | 20 |
| relative gain vs adaptive (%) | 20 | 19.2 | 15.2 to 23.9 | 20 |

<!-- spec: L{2.2cm}R{1.2cm}R{1.2cm}L{1.2cm}R{1.4cm}R{1.2cm}R{1.2cm}R{1.2cm}R{1.3cm}R{1.3cm} -->
**Table S9.** Held-out calibration experiment for the predicted probability that a well is safe (split 0, both directions of cross-fitting, 3 repetitions). The tested wells were chosen at random, not by an adaptive policy: a random 5% or 20% of the wells of each block were treated as tested, and the Gaussian process (GP) fitted on the other half, or the depth prior alone, predicted the remaining wells. Lower Brier score and log loss are better. Reliability diagrams are in Figure S2.

| Survey | Threshold (µg/L) | Wells tested (%) | Layer | Predictions | Truly safe (%) | Brier, GP | Brier, prior | Log loss, GP | Log loss, prior |
|---|---|---|---|---|---|---|---|---|---|
| 2000-01 census | 10 | 5 | all | 18810 | 26.4 | 0.152 | 0.164 | 0.513 | 0.515 |
|  |  |  | shallow | 15880 | 18.4 | 0.139 | 0.148 | 0.489 | 0.480 |
|  |  |  | deep | 2930 | 69.8 | 0.225 | 0.254 | 0.641 | 0.701 |
|  |  | 20 | all | 15837 | 26.4 | 0.135 | 0.165 | 0.462 | 0.517 |
|  |  |  | shallow | 13374 | 18.4 | 0.123 | 0.148 | 0.438 | 0.483 |
|  |  |  | deep | 2463 | 70.0 | 0.204 | 0.255 | 0.594 | 0.703 |
|  | 50 | 5 | all | 18810 | 47.5 | 0.187 | 0.218 | 0.559 | 0.626 |
|  |  |  | shallow | 15877 | 41.1 | 0.197 | 0.230 | 0.585 | 0.652 |
|  |  |  | deep | 2933 | 81.9 | 0.132 | 0.150 | 0.418 | 0.483 |
|  |  | 20 | all | 15837 | 47.9 | 0.167 | 0.217 | 0.505 | 0.625 |
|  |  |  | shallow | 13336 | 41.5 | 0.176 | 0.230 | 0.528 | 0.652 |
|  |  |  | deep | 2501 | 81.7 | 0.118 | 0.152 | 0.382 | 0.486 |
| 2012-13 upazila survey | 10 | 5 | all | 133959 | 42.2 | 0.148 | 0.190 | 0.463 | 0.571 |
|  |  |  | shallow | 98993 | 30.3 | 0.151 | 0.194 | 0.470 | 0.581 |
|  |  |  | deep | 34966 | 76.0 | 0.140 | 0.180 | 0.444 | 0.544 |
|  |  | 20 | all | 112806 | 42.2 | 0.131 | 0.190 | 0.419 | 0.570 |
|  |  |  | shallow | 83357 | 30.3 | 0.133 | 0.193 | 0.423 | 0.580 |
|  |  |  | deep | 29449 | 76.0 | 0.126 | 0.180 | 0.409 | 0.543 |
|  | 50 | 5 | all | 133959 | 60.5 | 0.166 | 0.199 | 0.501 | 0.583 |
|  |  |  | shallow | 98967 | 50.7 | 0.194 | 0.234 | 0.573 | 0.661 |
|  |  |  | deep | 34992 | 88.2 | 0.085 | 0.102 | 0.295 | 0.362 |
|  |  | 20 | all | 112806 | 60.5 | 0.149 | 0.199 | 0.457 | 0.582 |
|  |  |  | shallow | 83316 | 50.7 | 0.175 | 0.233 | 0.525 | 0.660 |
|  |  |  | deep | 29490 | 88.0 | 0.077 | 0.103 | 0.266 | 0.364 |

![**Figure S2.** Reliability of the Gaussian-process probability that a well is safe on held-out blocks: observed share of truly safe wells against the mean predicted probability, by decile of prediction (deciles with at least 30 wells), for 5% and 20% of wells tested and both thresholds.](figures/figS2_calibration.png)

<!-- spec: R{2.2cm}R{1.4cm}R{2.8cm}R{2.6cm}R{2.6cm} -->
**Table S10.** Laboratory arsenic by field-kit category in the 944 kit-laboratory pairs used for the kit-error model (census) and for imputing the laboratory truth (upazila survey). Readings of 999 and 1000 µg/L are the top category, coded both ways in the source data.

| Kit reading (µg/L) | Pairs | Median laboratory value (µg/L) | Laboratory ≤10 µg/L (%) | Laboratory ≤50 µg/L (%) |
|---|---|---|---|---|
| 0 | 144 | 0.5 | 95.8 | 100.0 |
| 10 | 62 | 6.7 | 75.8 | 100.0 |
| 25 | 108 | 17.6 | 14.8 | 97.2 |
| 50 | 135 | 33.5 | 3.0 | 80.7 |
| 100 | 196 | 59.6 | 0.5 | 32.7 |
| 200 | 118 | 108.3 | 0.8 | 5.1 |
| 300 | 74 | 172.4 | 0.0 | 1.4 |
| 500 | 71 | 299.6 | 0.0 | 0.0 |
| 999 | 30 | 375.9 | 0.0 | 10.0 |
| 1000 | 6 | 541.8 | 0.0 | 0.0 |

<!-- spec: L{2.8cm}L{2.0cm}R{1.3cm}L{1.8cm}R{1.4cm}R{1.2cm}R{1.4cm}L{2.2cm}R{1.0cm}R{0.9cm} -->
**Table S11.** Analyses added in revision that change the probabilities used by the learning policy (Text S1). Same design as the main analysis (5 team-days per 1,000 wells, 100 m); difference between the learning policy and each comparator in percentage points, next to the difference in the main analysis; paired *t*-test over blocks, unadjusted.

| Analysis | Survey | Threshold (µg/L) | Comparator | Learning, main analysis (%) | Learning (%) | Main difference | Difference (95% CI) | *p* | Blocks |
|---|---|---|---|---|---|---|---|---|---|
| joint look-ahead (spatial dependence) | 2000-01 census | 50 | Door-to-door | 10.3 | 10.5 | 4.0 | 4.2 (1.7, 6.7) | 0.004 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.5 | 2.8 | 3.1 (1.2, 4.9) | 0.005 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.5 | 1.3 | 1.5 (1.0, 2.1) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 8.2 | 3.8 | 3.8 (2.0, 5.6) | <0.001 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 8.2 | 2.2 | 2.3 (0.7, 3.8) | 0.010 | 8/10 |
|  |  | 10 | Adaptive | 8.2 | 8.2 | 0.5 | 0.5 (-0.1, 1.2) | 0.075 | 8/10 |
| separate covariance for deep wells | 2000-01 census | 50 | Door-to-door | 10.3 | 10.5 | 4.0 | 4.2 (1.8, 6.6) | 0.003 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.5 | 2.8 | 3.0 (1.3, 4.8) | 0.004 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.5 | 1.3 | 1.5 (1.0, 2.1) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 7.7 | 3.8 | 3.3 (1.5, 5.0) | 0.003 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 7.7 | 2.2 | 1.7 (0.2, 3.3) | 0.028 | 8/10 |
|  |  | 10 | Adaptive | 8.2 | 7.7 | 0.5 | 0.0 (-0.6, 0.7) | 0.920 | 5/10 |
|  | 2012-13 upazila survey | 50 | Door-to-door | 15.6 | 15.7 | 8.4 | 8.5 (4.5, 12.6) | <0.001 | 43/52 |
|  |  | 50 | Static plan | 15.6 | 15.7 | 3.5 | 3.6 (2.0, 5.2) | <0.001 | 40/52 |
|  |  | 50 | Adaptive | 15.6 | 15.7 | 2.2 | 2.3 (0.8, 3.8) | 0.003 | 41/52 |
|  |  | 10 | Door-to-door | 10.0 | 10.3 | 4.1 | 4.4 (2.6, 6.2) | <0.001 | 44/52 |
|  |  | 10 | Static plan | 10.0 | 10.3 | 2.3 | 2.6 (1.5, 3.8) | <0.001 | 42/52 |
|  |  | 10 | Adaptive | 10.0 | 10.3 | 1.4 | 1.7 (0.9, 2.5) | <0.001 | 41/52 |
| recalibrated probabilities | 2000-01 census | 50 | Door-to-door | 10.3 | 10.3 | 4.0 | 4.0 (1.7, 6.4) | 0.004 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.3 | 2.8 | 2.9 (1.1, 4.7) | 0.005 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.3 | 1.3 | 1.4 (0.9, 1.8) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 8.3 | 3.8 | 3.8 (2.1, 5.6) | <0.001 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 8.3 | 2.2 | 2.3 (0.7, 4.0) | 0.011 | 9/10 |
|  |  | 10 | Adaptive | 8.2 | 8.3 | 0.5 | 0.6 (-0.1, 1.3) | 0.074 | 8/10 |
|  | 2012-13 upazila survey | 50 | Door-to-door | 15.6 | 15.9 | 8.4 | 8.7 (4.6, 12.8) | <0.001 | 43/52 |
|  |  | 50 | Static plan | 15.6 | 15.9 | 3.5 | 3.8 (1.7, 5.8) | <0.001 | 40/52 |
|  |  | 50 | Adaptive | 15.6 | 15.9 | 2.2 | 2.5 (0.8, 4.2) | 0.004 | 41/52 |
|  |  | 10 | Door-to-door | 10.0 | 10.0 | 4.1 | 4.1 (2.4, 5.7) | <0.001 | 46/52 |
|  |  | 10 | Static plan | 10.0 | 10.0 | 2.3 | 2.3 (1.3, 3.3) | <0.001 | 42/52 |
|  |  | 10 | Adaptive | 10.0 | 10.0 | 1.4 | 1.3 (0.6, 2.1) | 0.001 | 39/52 |
| kit readings on the laboratory scale | 2000-01 census | 50 | Door-to-door | 10.3 | 10.3 | 4.0 | 4.0 (1.5, 6.4) | 0.005 | 9/10 |
|  |  | 50 | Static plan | 10.3 | 10.3 | 2.8 | 2.8 (0.8, 4.8) | 0.011 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.3 | 1.3 | 1.3 (0.8, 1.8) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 8.3 | 3.8 | 3.9 (2.2, 5.5) | <0.001 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 8.3 | 2.2 | 2.4 (0.8, 3.9) | 0.006 | 9/10 |
|  |  | 10 | Adaptive | 8.2 | 8.3 | 0.5 | 0.6 (-0.0, 1.3) | 0.053 | 6/10 |
|  | 2012-13 upazila survey | 50 | Door-to-door | 15.6 | 15.7 | 8.4 | 8.5 (4.4, 12.7) | <0.001 | 41/52 |
|  |  | 50 | Static plan | 15.6 | 15.7 | 3.5 | 4.1 (2.4, 5.7) | <0.001 | 39/52 |
|  |  | 50 | Adaptive | 15.6 | 15.7 | 2.2 | 2.3 (0.8, 3.7) | 0.002 | 43/52 |
|  |  | 10 | Door-to-door | 10.0 | 9.9 | 4.1 | 4.0 (2.3, 5.7) | <0.001 | 46/52 |
|  |  | 10 | Static plan | 10.0 | 9.9 | 2.3 | 2.5 (1.4, 3.6) | <0.001 | 43/52 |
|  |  | 10 | Adaptive | 10.0 | 9.9 | 1.4 | 1.5 (0.6, 2.3) | 0.001 | 38/52 |
| laboratory scale and separate deep-well covariance | 2000-01 census | 50 | Door-to-door | 10.3 | 10.4 | 4.0 | 4.1 (1.8, 6.4) | 0.003 | 10/10 |
|  |  | 50 | Static plan | 10.3 | 10.4 | 2.8 | 2.9 (1.1, 4.8) | 0.006 | 9/10 |
|  |  | 50 | Adaptive | 10.3 | 10.4 | 1.3 | 1.4 (0.9, 1.9) | <0.001 | 10/10 |
|  |  | 10 | Door-to-door | 8.2 | 8.1 | 3.8 | 3.7 (1.9, 5.5) | 0.001 | 10/10 |
|  |  | 10 | Static plan | 8.2 | 8.1 | 2.2 | 2.2 (0.6, 3.7) | 0.011 | 9/10 |
|  |  | 10 | Adaptive | 8.2 | 8.1 | 0.5 | 0.4 (-0.1, 0.9) | 0.073 | 7/10 |
|  | 2012-13 upazila survey | 50 | Door-to-door | 15.6 | 15.8 | 8.4 | 8.6 (4.5, 12.8) | <0.001 | 40/52 |
|  |  | 50 | Static plan | 15.6 | 15.8 | 3.5 | 4.1 (2.6, 5.7) | <0.001 | 39/52 |
|  |  | 50 | Adaptive | 15.6 | 15.8 | 2.2 | 2.4 (1.1, 3.6) | <0.001 | 43/52 |
|  |  | 10 | Door-to-door | 10.0 | 9.9 | 4.1 | 4.0 (2.3, 5.8) | <0.001 | 46/52 |
|  |  | 10 | Static plan | 10.0 | 9.9 | 2.3 | 2.5 (1.5, 3.5) | <0.001 | 42/52 |
|  |  | 10 | Adaptive | 10.0 | 9.9 | 1.4 | 1.5 (0.7, 2.3) | <0.001 | 38/52 |

<!-- spec: L{2.0cm}R{1.3cm}L{2.8cm}L{2.4cm}R{1.5cm}R{1.6cm}R{1.2cm}R{1.0cm}R{1.0cm}R{1.4cm} -->
**Table S12.** Calibration of the probability that a well is safe within campaigns run by the learning policy itself, where the tested wells are chosen adaptively (100 m; split 0). Brier, prior: Brier score of the depth prior on the same wells; calibration error: mean absolute difference between predicted probability and observed share over ten equal-width bins, weighted by the number of predictions.

| Survey | Threshold (µg/L) | Probabilities | Wells | Predictions | Mean predicted safe (%) | Truly safe (%) | Brier | Brier, prior | Calibration error |
|---|---|---|---|---|---|---|---|---|---|
| 2000-01 census | 50 | main analysis | chosen by the policy | 9684 | 33.2 | 34.5 | 0.187 | 0.244 | 0.038 |
|  |  |  | untested, 5% tested | 18783 | 54.6 | 48.8 | 0.203 | 0.218 | 0.058 |
|  |  |  | untested, 20% tested | 15819 | 56.4 | 53.2 | 0.186 | 0.214 | 0.035 |
|  |  | recalibrated | chosen by the policy | 9744 | 34.2 | 33.3 | 0.181 | 0.241 | 0.009 |
|  |  |  | untested, 5% tested | 18783 | 53.8 | 48.8 | 0.202 | 0.217 | 0.059 |
|  |  |  | untested, 20% tested | 15819 | 54.8 | 53.0 | 0.185 | 0.214 | 0.032 |
|  |  | laboratory scale and separate deep-well covariance | chosen by the policy | 9627 | 42.8 | 31.3 | 0.193 | 0.239 | 0.115 |
|  |  |  | untested, 5% tested | 18783 | 56.5 | 49.0 | 0.207 | 0.217 | 0.076 |
|  |  |  | untested, 20% tested | 15819 | 63.5 | 53.7 | 0.194 | 0.214 | 0.099 |
|  | 10 | main analysis | chosen by the policy | 9649 | 14.8 | 25.7 | 0.151 | 0.177 | 0.109 |
|  |  |  | untested, 5% tested | 18783 | 19.0 | 26.6 | 0.157 | 0.165 | 0.078 |
|  |  |  | untested, 20% tested | 15819 | 18.4 | 27.9 | 0.143 | 0.167 | 0.095 |
|  |  | recalibrated | chosen by the policy | 9706 | 22.4 | 22.1 | 0.132 | 0.160 | 0.038 |
|  |  |  | untested, 5% tested | 18783 | 32.5 | 26.8 | 0.153 | 0.165 | 0.072 |
|  |  |  | untested, 20% tested | 15819 | 31.2 | 28.5 | 0.141 | 0.170 | 0.055 |
|  |  | laboratory scale and separate deep-well covariance | chosen by the policy | 9669 | 18.6 | 23.9 | 0.135 | 0.169 | 0.053 |
|  |  |  | untested, 5% tested | 18783 | 19.2 | 26.7 | 0.157 | 0.165 | 0.077 |
|  |  |  | untested, 20% tested | 15819 | 20.6 | 28.3 | 0.142 | 0.169 | 0.077 |
| 2012-13 upazila survey | 50 | main analysis | chosen by the policy | 47710 | 49.8 | 45.9 | 0.153 | 0.214 | 0.043 |
|  |  |  | untested, 5% tested | 133809 | 68.6 | 61.5 | 0.182 | 0.197 | 0.078 |
|  |  |  | untested, 20% tested | 88440 | 73.2 | 65.3 | 0.162 | 0.185 | 0.079 |
|  |  | recalibrated | chosen by the policy | 47920 | 48.1 | 46.7 | 0.150 | 0.215 | 0.027 |
|  |  |  | untested, 5% tested | 133809 | 63.3 | 61.4 | 0.177 | 0.197 | 0.027 |
|  |  |  | untested, 20% tested | 88440 | 67.7 | 65.2 | 0.156 | 0.184 | 0.025 |
|  |  | laboratory scale and separate deep-well covariance | chosen by the policy | 47698 | 57.4 | 45.2 | 0.164 | 0.241 | 0.122 |
|  |  |  | untested, 5% tested | 133809 | 73.6 | 61.5 | 0.192 | 0.205 | 0.121 |
|  |  |  | untested, 20% tested | 88440 | 77.6 | 65.5 | 0.172 | 0.190 | 0.122 |
|  | 10 | main analysis | chosen by the policy | 48435 | 32.1 | 33.7 | 0.123 | 0.175 | 0.020 |
|  |  |  | untested, 5% tested | 133809 | 44.0 | 42.7 | 0.167 | 0.190 | 0.030 |
|  |  |  | untested, 20% tested | 88440 | 46.7 | 46.4 | 0.150 | 0.187 | 0.020 |
|  |  | recalibrated | chosen by the policy | 48468 | 32.7 | 33.5 | 0.121 | 0.174 | 0.020 |
|  |  |  | untested, 5% tested | 133809 | 44.4 | 42.8 | 0.166 | 0.190 | 0.032 |
|  |  |  | untested, 20% tested | 88440 | 47.3 | 46.5 | 0.154 | 0.187 | 0.017 |
|  |  | laboratory scale and separate deep-well covariance | chosen by the policy | 48503 | 35.0 | 33.5 | 0.120 | 0.178 | 0.023 |
|  |  |  | untested, 5% tested | 133809 | 45.4 | 42.8 | 0.166 | 0.190 | 0.033 |
|  |  |  | untested, 20% tested | 88440 | 49.0 | 46.5 | 0.155 | 0.186 | 0.026 |

<!-- spec: L{2.4cm}L{3.0cm}R{1.8cm}R{1.6cm}R{1.4cm}R{2.0cm}L{3.0cm}R{1.0cm} -->
**Table S13.** Longer campaigns: exposed households protected (%) by the local share of safe wells (tertiles as in Table S3), for door-to-door testing, the learning policy, and the learning policy for 20 team-days per 1,000 wells followed by door-to-door testing (50 µg/L, 100 m; 2 splits; 4 runs per split in the census and 2 in the upazila survey). Door-to-door testing has tested every well by 60 team-days. Blocks without exposed households in a third are left out of that row. One upazila block has no exposed households at 50 µg/L, so 51 of the 52 blocks remain (Text S1). Values at 5 team-days also differ slightly from Table 2 because fewer runs were made.

| Survey | Households | Team-days per 1,000 wells | Door-to-door (%) | Learning (%) | Learning, then door to door (%) | Learning minus door-to-door (95% CI) | Blocks |
|---|---|---|---|---|---|---|---|
| 2000-01 census | all exposed | 5 | 5.9 | 10.5 | 10.5 | 4.6 (1.4, 7.8) | 10 |
|  |  | 10 | 12.1 | 21.5 | 21.5 | 9.4 (3.8, 14.9) | 10 |
|  |  | 20 | 26.3 | 40.1 | 40.1 | 13.7 (6.9, 20.5) | 10 |
|  |  | 30 | 38.9 | 54.4 | 48.7 | 15.5 (9.1, 21.9) | 10 |
|  |  | 40 | 52.1 | 64.3 | 57.7 | 12.3 (7.2, 17.3) | 10 |
|  |  | 50 | 65.5 | 71.0 | 65.7 | 5.5 (4.3, 6.7) | 10 |
|  |  | 60 | 75.0 | 74.5 | 74.9 | -0.4 (-0.7, -0.2) | 10 |
|  | third with fewest safe wells | 5 | 5.2 | 11.8 | 11.8 | 6.6 (0.8, 12.4) | 10 |
|  |  | 10 | 10.4 | 23.6 | 23.6 | 13.2 (3.5, 22.9) | 10 |
|  |  | 20 | 21.5 | 39.4 | 39.4 | 17.9 (8.0, 27.7) | 10 |
|  |  | 30 | 29.5 | 49.6 | 44.0 | 20.2 (10.9, 29.5) | 10 |
|  |  | 40 | 40.8 | 55.9 | 50.1 | 15.1 (5.9, 24.2) | 10 |
|  |  | 50 | 53.7 | 59.9 | 54.7 | 6.1 (2.4, 9.9) | 10 |
|  |  | 60 | 63.0 | 62.6 | 62.9 | -0.4 (-0.7, -0.0) | 10 |
|  | third with most safe wells | 5 | 9.4 | 5.5 | 5.5 | -3.9 (-11.3, 3.6) | 10 |
|  |  | 10 | 14.3 | 9.0 | 9.0 | -5.3 (-14.0, 3.4) | 10 |
|  |  | 20 | 29.8 | 18.6 | 18.6 | -11.1 (-25.6, 3.3) | 10 |
|  |  | 30 | 47.8 | 37.1 | 38.0 | -10.7 (-23.2, 1.8) | 10 |
|  |  | 40 | 63.4 | 60.7 | 55.8 | -2.8 (-9.8, 4.3) | 10 |
|  |  | 50 | 75.2 | 77.4 | 74.8 | 2.2 (-2.4, 6.8) | 10 |
|  |  | 60 | 88.9 | 86.4 | 88.9 | -2.5 (-5.2, 0.2) | 10 |
| 2012-13 upazila survey | all exposed | 5 | 6.7 | 15.6 | 15.6 | 8.9 (4.6, 13.2) | 51 |
|  |  | 10 | 14.0 | 28.9 | 28.9 | 14.9 (9.8, 20.0) | 51 |
|  |  | 20 | 27.8 | 48.4 | 48.4 | 20.5 (15.2, 25.9) | 51 |
|  |  | 30 | 41.9 | 63.2 | 58.7 | 21.3 (16.7, 25.9) | 51 |
|  |  | 40 | 55.7 | 74.2 | 67.3 | 18.5 (14.4, 22.6) | 51 |
|  |  | 50 | 71.4 | 81.2 | 75.7 | 9.8 (6.7, 12.9) | 51 |
|  |  | 60 | 84.7 | 84.3 | 84.5 | -0.4 (-0.7, -0.1) | 51 |
|  | third with fewest safe wells | 5 | 5.9 | 18.0 | 18.0 | 12.1 (7.2, 16.9) | 51 |
|  |  | 10 | 12.5 | 33.1 | 33.1 | 20.6 (15.3, 25.9) | 51 |
|  |  | 20 | 24.8 | 55.3 | 55.3 | 30.6 (24.9, 36.2) | 51 |
|  |  | 30 | 37.2 | 68.3 | 63.2 | 31.1 (25.8, 36.5) | 51 |
|  |  | 40 | 49.9 | 74.4 | 68.3 | 24.5 (19.6, 29.4) | 51 |
|  |  | 50 | 66.2 | 77.7 | 73.3 | 11.6 (8.0, 15.1) | 51 |
|  |  | 60 | 79.1 | 78.8 | 78.9 | -0.3 (-0.6, 0.1) | 51 |
|  | third with most safe wells | 5 | 7.7 | 3.2 | 3.2 | -4.5 (-6.8, -2.3) | 43 |
|  |  | 10 | 14.1 | 7.3 | 7.3 | -6.8 (-10.9, -2.7) | 43 |
|  |  | 20 | 31.0 | 16.5 | 16.5 | -14.4 (-20.5, -8.4) | 43 |
|  |  | 30 | 45.3 | 30.4 | 30.3 | -15.0 (-20.8, -9.2) | 43 |
|  |  | 40 | 61.6 | 54.1 | 51.5 | -7.4 (-13.8, -1.1) | 43 |
|  |  | 50 | 77.1 | 76.2 | 73.0 | -1.0 (-5.2, 3.2) | 43 |
|  |  | 60 | 90.5 | 89.6 | 90.4 | -0.9 (-1.3, -0.4) | 43 |

<!-- spec: L{3.2cm}L{1.8cm}R{1.4cm}R{3.2cm}R{2.4cm}R{1.6cm}R{1.6cm}R{1.6cm} -->
**Table S14.** Break-even analysis at the primary effort (50 µg/L, 100 m). Extra cost per team-day at which the learning policy still costs no more per person protected than the comparator, with a shared field cost of US$28.80 per team-day, and the number of team-days after which a fixed extra cost (software, phones, training) would be offset if there is no extra daily cost and the gain at the primary effort persists. The gain narrows as testing nears completion (Table S13; Text S1), so these are estimates, not money recovered.

| Setting | Comparator | Relative gain (%) | Break-even extra cost per team-day (US$, 95% CI) | Same, if a team-day costs twice as much (US$) | Team-days to recover US$5,000 | Team-days to recover US$20,000 | Team-days to recover US$50,000 |
|---|---|---|---|---|---|---|---|
| 2000-01 census | Door-to-door | 61 | 17.6 (11.0, 24.8) | 35.2 | 284 | 1135 | 2838 |
|  | Static plan | 41 | 11.9 (5.6, 19.7) | 23.8 | 421 | 1684 | 4210 |
| 2012-13 upazila survey | Door-to-door | 53 | 15.3 (10.0, 22.2) | 30.5 | 328 | 1311 | 3278 |
|  | Static plan | 33 | 9.6 (6.2, 13.7) | 19.3 | 518 | 2074 | 5184 |
| Census, field realism | Door-to-door | 36 | 10.4 (2.4, 25.5) | 20.9 | 479 | 1917 | 4792 |
|  | Static plan | 20 | 5.6 (-0.1, 15.5) | 11.3 | 886 | 3545 | 8862 |
| Census, about 12 tests per day | Door-to-door | 79 | 22.7 (13.3, 37.3) | 45.4 | 220 | 882 | 2205 |
|  | Static plan | 28 | 8.1 (1.0, 19.9) | 16.1 | 619 | 2477 | 6192 |
| 2012-13, about 12 tests per day | Door-to-door | 46 | 13.3 (7.4, 21.1) | 26.5 | 377 | 1508 | 3770 |
|  | Static plan | 28 | 8.2 (4.4, 12.5) | 16.3 | 612 | 2447 | 6117 |

<!-- spec: L{4.4cm}L{3.0cm}L{1.8cm}R{1.6cm}R{1.0cm}R{1.6cm}R{1.4cm}R{1.4cm} -->
**Table S15.** Conditions under which the learning policy gains most: correlation over the 52 upazila blocks between the gain (percentage points, primary effort, 50 µg/L, 100 m) and features of the block, and mean gain in thirds of the blocks. Clustering: observed minus expected share of neighbours within 100 m with the same status. Exploratory; *p* unadjusted.

| Feature of the block | Median (range) | Gain over | Spearman correlation | *p* | Mean gain, lowest third | Middle third | Highest third |
|---|---|---|---|---|---|---|---|
| share of wells safe | 0.50 (0.09 to 1.00) | Door-to-door | 0.57 | <0.001 | 0.9 | 3.6 | 21.0 |
|  |  | Static plan | 0.26 | 0.063 | 0.9 | 3.7 | 6.0 |
| median number of wells within 100 m | 29 (15 to 51) | Door-to-door | 0.02 | 0.901 | 7.5 | 8.8 | 8.9 |
|  |  | Static plan | -0.06 | 0.685 | 4.3 | 4.4 | 1.7 |
| share of deep wells | 0.12 (0.01 to 1.00) | Door-to-door | 0.47 | <0.001 | 2.8 | 2.1 | 20.5 |
|  |  | Static plan | 0.27 | 0.051 | 1.6 | 2.3 | 6.5 |
| clustering of safe and unsafe wells | 0.11 (-0.00 to 0.27) | Door-to-door | -0.14 | 0.335 | 17.1 | 3.5 | 4.1 |
|  |  | Static plan | 0.14 | 0.335 | 4.6 | 1.9 | 3.9 |
| share of unsafe wells with no safe well within 100 m | 0.08 (0.00 to 0.69) | Door-to-door | -0.37 | 0.008 | 16.3 | 5.4 | 3.0 |
|  |  | Static plan | -0.23 | 0.108 | 6.4 | 2.1 | 1.7 |
| number of wells | 886 (151 to 2639) | Door-to-door | 0.20 | 0.151 | 8.9 | 12.1 | 4.1 |
|  |  | Static plan | 0.33 | 0.019 | 2.4 | 4.5 | 3.6 |

<!-- spec: L{3.4cm}R{1.2cm}R{1.2cm}R{1.8cm}R{1.8cm}R{1.4cm}R{1.4cm}R{1.8cm}R{2.6cm} -->
**Table S16.** Time for one complete step of the learning policy (model update, prediction for all untested wells and choice of the next well) on a smartphone in airplane mode (Samsung Galaxy S23 Ultra, Android 16) in the largest block of each survey. Two earlier runs on the same phone gave medians of 0.7 and 2.1 ms, a longest step of 11.1 ms and the same wells.

| Block | Wells | Tests | Median time per step (ms) | 95th percentile (ms) | Longest (ms) | Set-up (ms) | Model memory (MB) | Same wells chosen as in the simulator |
|---|---|---|---|---|---|---|---|---|
| 2000-01 census | 1203 | 328 | 0.6 | 0.9 | 1.7 | 8 | 3.2 | 328/328 |
| 2012-13 upazila survey | 2639 | 325 | 2.1 | 2.4 | 4.4 | 24 | 6.9 | 325/325 |
