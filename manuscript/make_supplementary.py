"""Write manuscript/supplementary.md (Text S1, Figures S1-S2, Tables S1-S16) from the results.

    python -X utf8 manuscript/make_supplementary.py

The Supplementary Materials are a separate file (built by build_supplementary.py). Table rows come from results/*.csv.
A line '<!-- spec: ... -->' before a table gives the LaTeX column specification; tables longer than 40 rows are set
as longtable.
"""
import pathlib
import pandas as pd

M = pathlib.Path(__file__).resolve().parent
R = M.parent / "results"

SHORT = {"Door-to-door sweep": "Door-to-door", "Static depth plan": "Static plan", "Re-planning only": "Re-planning",
         "Uncertainty sampling": "Uncertainty", "Adaptive (depth + results)": "Adaptive",
         "Oracle (perfect knowledge)": "Oracle", "Learning: random forest": "Random forest",
         "Learning: LightGBM": "LightGBM", "Learning: kNN": "kNN"}
ANALYSIS = {"2000-01 census": "2000-01 census", "2012-13 upazila survey": "2012-13 upazila survey",
            "2012-13, blocks outside the census area": "2012-13, 38 blocks outside census area",
            "field realism (daily return, 15% absent)": "Census, field realism",
            "advise if kit ≤ ½ threshold": "Census, safe if kit ≤ half threshold", "radius": "Census, other radius",
            "no kit error": "Census, no kit error", "thinned": "Census, thinned wells", "10 min per test": "Census, 10 min per test",
            "2012-13 with 2000-01 survey": "2012-13 with 2000-01 values (11 blocks)",
            "2000-01 census; outcome prot_cap_share": "Census, capacity 5 households",
            "2000-01 census; outcome prot_cap_opt_share": "Census, capacity 5, optimal assignment",
            "2012-13 upazila survey; outcome prot_cap_opt_share": "2012-13, capacity 5, optimal assignment",
            "about 12 tests per day (29 min per test)": "Census, about 12 tests per day",
            "2012-13, about 12 tests per day": "2012-13, about 12 tests per day",
            "2000-01 census; outcome switch_share": "Census, expected switching",
            "2012-13 upazila survey; outcome prot_cap_share": "2012-13, capacity 5 households",
            "2012-13 upazila survey; outcome switch_share": "2012-13, expected switching"}


def p(v):
    if pd.isna(v):
        return "-"                               # no variation between blocks (all wells tested)
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def ci(d, lo, hi):
    return f"{d:.1f} ({lo:.1f}, {hi:.1f})"


def table(caption, spec, df, blank_repeats=()):
    df = df.copy()
    df = df.astype(str)
    orig = df.copy()
    for k, c in enumerate(blank_repeats):        # show a grouping value only when it (or an outer group) changes
        cols = list(blank_repeats[:k + 1])
        prev = None
        for i in df.index:
            cur = tuple(orig.loc[i, cols])
            if cur == prev:
                df.at[i, c] = ""
            prev = cur
    lines = [f"<!-- spec: {spec} -->", caption, "", "| " + " | ".join(df.columns) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


TEXT_A = r"""# Text S1. Details of the Score, the Gaussian Process, the Costings and the Inference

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
"""

HISTORY = [
    ("v1 (pilot)", "Outcome 'access' (household with a tested-safe well within 100 m); test counts, no travel; random forest learner", "Development blocks only", "Replaced: the outcome counted households whose own well was already safe"),
    ("v2", "Access outcome; 10 min per test, then amended (before viewing test results) to 20 min and a 10-day horizon; random-forest headline; uncertainty sampling", "Five test blocks (first test-block evaluation)", "Seeding error found by internal review; re-run as v3"),
    ("v3", "As v2 with shared random numbers; oracle, risk-map plan, capacity and distance-decay analyses", "Five test blocks (second look)", "Replaced: access outcome judged inappropriate for public health"),
    ("v4", "Cross-fitting run of v3 started on the other half", "Stopped before completion", "Superseded by the v5 outcome change"),
    ("v5", "Protection outcome; look-ahead score (weight 0.1 for all policies); Gaussian-process headline (chosen on development blocks); uncertainty sampling and risk-map plan dropped; 10 runs, 20 days", "10 census blocks (cross-fitted); 2012-13 upazila survey (first look, kit readings as truth)", "Replaced after a second internal review"),
    ("v6 (this paper)", "Per-policy look-ahead weight; uncertainty sampling restored; repeated random splits; primary endpoint (5 team-days per 1,000 wells, Holm) declared before final runs; 2012-13 truth imputed from kit-laboratory pairs; 100 m link check; field realism, capacity and switching outcomes; non-overlap set defined as ≥20 wells within 100 m of a census well", "10 census blocks (5 splits); 52 upazila blocks (2 splits; second look)", "Reported"),
]


def main():
    out = [TEXT_A]
    # A1: all comparisons
    S1 = pd.read_csv(R / "f1_v6_table_S1.csv")
    S1["Analysis"] = S1.setting.map(ANALYSIS).fillna(S1.setting)
    S1["Setting"] = [f"{int(t)} µg/L, {int(r)} m" + ("" if th >= 1 else f", {int(100 * th)}% of wells")
                     for t, r, th in zip(S1.thr, S1.radius, S1.thin)]
    S1["Effort"] = S1.horizon.replace({"5 d/1000 wells": "primary", "5 days": "5 days", "10 days": "10 days", "20 days": "20 days"})
    A1 = pd.DataFrame({"Analysis": S1.Analysis, "Setting": S1.Setting, "Effort": S1.Effort,
                       "Comparator": S1.comparator.map(SHORT).fillna(S1.comparator),
                       "Learning (%)": S1.a_pct.map("{:.1f}".format), "Comparator (%)": S1.b_pct.map("{:.1f}".format),
                       "Difference (95% CI)": [ci(*x) for x in zip(S1["diff"], S1.lo, S1.hi)], "*p*": S1.p.map(p),
                       "Blocks": S1.units_positive, "Relative gain (%)": S1.rel_pooled.map("{:+.0f}".format)})
    out.append(table("**Table S1.** All comparisons of the learning policy (Gaussian process) with other policies. Effort 'primary' is 5 team-days per 1,000 wells; the capacity and expected-switching outcomes are after ten team-days. Difference in percentage points of exposed households protected (mean over blocks, 95% *t*-interval); *p*, paired *t*-test over blocks (unadjusted); blocks favouring learning; relative gain in the well-weighted share.",
                     r"L{3.0cm}L{2.0cm}L{1.0cm}L{1.6cm}R{1.0cm}R{1.4cm}L{2.4cm}R{0.9cm}R{0.8cm}R{1.1cm}", A1, blank_repeats=("Analysis",)))
    # A2: learners
    S2 = pd.read_csv(R / "f1_v6_table_S2.csv")
    A2 = pd.DataFrame({"Threshold (µg/L)": S2.thr.astype(int), "Learner compared": S2.comparator.map(SHORT).fillna(S2.comparator),
                       "Gaussian process (%)": S2.a_pct.map("{:.1f}".format), "Other learner (%)": S2.b_pct.map("{:.1f}".format),
                       "Difference (95% CI)": [ci(*x) for x in zip(S2["diff"], S2.lo, S2.hi)], "*p*": S2.p.map(p),
                       "Blocks": S2.units_positive})
    out.append(table("**Table S2.** The Gaussian-process learner compared with the other learners (2000-01 census, 100 m, kit error, primary effort; separate run with 2 random splits and 4 runs per block).",
                     r"L{1.6cm}L{2.4cm}R{1.6cm}R{1.6cm}L{2.4cm}R{1.0cm}R{1.0cm}", A2, blank_repeats=("Threshold (µg/L)",)))
    # A3: equity
    S3 = pd.read_csv(R / "f1_v6_table_S3.csv")
    A3 = pd.DataFrame({"Survey": S3.survey, "Threshold (µg/L)": S3.thr.astype(int), "Tertile": S3.tertile,
                       "Comparator": S3.comparator.map(SHORT).fillna(S3.comparator),
                       "Learning (%)": S3.a_pct.map("{:.1f}".format), "Comparator (%)": S3.b_pct.map("{:.1f}".format),
                       "Difference (95% CI)": [ci(*x) for x in zip(S3["diff"], S3.lo, S3.hi)], "*p*": S3.p.map(p),
                       "Blocks": S3.units_positive})
    out.append(table("**Table S3.** Exposed households protected after ten team-days, by tertile (within each block) of the local share of safe wells within 200 m; learning compared with door-to-door testing and the static plan.",
                     r"L{2.6cm}R{1.2cm}L{1.6cm}L{1.8cm}R{1.2cm}R{1.4cm}L{2.4cm}R{1.0cm}R{1.0cm}", A3, blank_repeats=("Survey",)))
    # A4: history
    A4 = pd.DataFrame(HISTORY, columns=["Version", "Design", "Evaluated on", "Status"])
    out.append(table("**Table S4.** Design and analysis history. Earlier versions were evaluated on held-out blocks before the present design was fixed. The outcome, score and comparators changed between versions as shown. The primary endpoint of v6 was declared before its final runs. Note: the Scopus search cited in the Introduction used TITLE-ABS-KEY(arsenic AND (well∗ OR tubewell∗) AND (test∗ OR screening OR sampling)), 1995-2026, retrieved 24 November 2026 (5,348 records, 5,212 with reference lists).",
                     r"L{1.6cm}L{8.0cm}L{3.8cm}L{3.6cm}", A4))
    # A5: further tests
    T5 = pd.read_csv(R / "f1_v6_table_S5.csv")
    A5 = pd.DataFrame({"Survey": T5.survey, "Comparator": T5.comparator.map(SHORT).fillna(T5.comparator), "Blocks": T5.blocks,
                       "Median difference": T5["median"].map("{:.1f}".format),
                       "Holm *p*: *t*; permutation; Wilcoxon": [f"{p(a)}; {p(b)}; {p(c)}" for a, b, c in zip(T5.p_t_holm, T5.p_perm_holm, T5.p_wilcoxon_holm)],
                       "Leave one block out": [f"{a:.1f} to {b:.1f}" for a, b in zip(T5.loo_min, T5.loo_max)],
                       "Super-blocks (95% CI); *p*": [f"{ci(d, lo, hi)}; {p(q)}" if pd.notna(d) else "-" for d, lo, hi, q in zip(T5.super_diff, T5.super_lo, T5.super_hi, T5.super_p_perm)],
                       "Confirmatory (95% CI); *p*": [f"{ci(d, lo, hi)}; {q:.4f}" if pd.notna(d) else "-" for d, lo, hi, q in zip(T5.conf_diff, T5.conf_lo, T5.conf_hi, T5.conf_p_perm)],
                       "MC SE / SD between blocks": [f"{a:.2f} / {b:.2f}" for a, b in zip(T5.mc_se, T5.sd_between)]})
    out.append(table("**Table S5.** Further tests of the six primary comparisons (learning against each comparator; 5 team-days per 1,000 wells, 50 µg/L, 100 m), in percentage points. Permutation: paired sign-flip test, exact for the 10 census blocks, 200,000 random patterns otherwise; Holm adjustment over the six comparisons for each test. Super-blocks: 17 upazila cells of 4 km × 4 km, permutation *p*. Confirmatory: the five census blocks never used for a design choice, exact permutation *p* (smallest attainable 0.0625). MC SE: Monte Carlo standard error of a block's mean difference over its runs, against the standard deviation of the block means.",
                     r"L{1.8cm}L{1.6cm}R{0.8cm}R{1.1cm}L{2.4cm}L{1.5cm}L{2.4cm}L{2.4cm}L{1.4cm}", A5, blank_repeats=("Survey",)))
    # A6: costs
    rows = []
    for tag, lab in (("main", "2000-01 census"), ("bd2012", "2012-13 upazila survey"), ("field", "Census, field realism"),
                     ("t29", "Census, about 12 tests per day"), ("bd2012_t29", "2012-13, about 12 tests per day")):
        c = pd.read_csv(R / f"f1_v6_cost_{tag}.csv", index_col=0)
        for arm, name in (("sweep:-", "Door-to-door"), ("static:-", "Static plan"), ("adaptive:-", "Adaptive"), ("learning:gp", "Learning")):
            r = c.loc[arm]
            rows.append({"Survey": lab, "Policy": name, "Tests per team-day": f"{r.tests_per_day:.1f}",
                         "Time-based (US$)": f"{r.time_based:.2f}", "Time plus kit (US$)": f"{r.mixed:.2f}", "Per test (US$)": f"{r.per_test:.2f}",
                         "Time-based, 5 persons per well (US$)": f"{r.time_based * 8 / 5:.2f}",
                         "Time-based, 10 persons per well (US$)": f"{r.time_based * 8 / 10:.2f}"})
    out.append(table("**Table S6.** Estimated field cost per person protected in the simulation at the primary effort (5 team-days per 1,000 wells, 50 µg/L, 100 m; pooled over blocks), under the three costings of Text S1 with 8 persons per well, and under the time-based costing with 5 or 10 persons per well. This is a field cost per simulated person protected, not a programme cost: transport to the area, training, smartphones, software, household communication, programme management and monitoring are excluded.",
                     r"L{3.2cm}L{1.9cm}R{1.5cm}R{1.6cm}R{1.6cm}R{1.4cm}R{2.0cm}R{2.0cm}", pd.DataFrame(rows), blank_repeats=("Survey",)))
    # A7: sensitivity
    T7 = pd.read_csv(R / "f1_v6_table_S7.csv")
    A7 = pd.DataFrame({"Survey": T7.survey, "Analysis": T7.analysis.str.replace("ug/L", "µg/L"), "Threshold (µg/L)": T7.thr.astype(int),
                       "Comparator": T7.comparator.map(SHORT).fillna(T7.comparator),
                       "Learning, main analysis (%)": T7.learning_base.map("{:.1f}".format), "Learning (%)": T7.a_pct.map("{:.1f}".format),
                       "Comparator (%)": T7.b_pct.map("{:.1f}".format),
                       "Difference (95% CI)": [ci(*x) for x in zip(T7["diff"], T7.lo, T7.hi)], "*p*": T7.p.map(p), "Blocks": T7.units_positive})
    out.append(table("**Table S7.** Sensitivity of the primary comparisons (5 team-days per 1,000 wells, 100 m) to measurement assumptions of the Gaussian process and to the spatial separation of fitting and evaluated wells: kit readings of 0 set to 5 µg/L (half the lowest non-zero category) instead of 1 µg/L, in both surveys; and the kit-error variance of the 944 kit-laboratory pairs (0.113 in squared $\\log_{10}$ units) added to the census nugget (Text S1); and a 600 m exclusion buffer, removing fitting wells within 600 m of any evaluated well (both surveys, 50 µg/L). Same design as the main analysis; paired *t*-test over blocks, unadjusted.",
                     r"L{2.0cm}L{2.4cm}R{1.2cm}L{1.8cm}R{1.4cm}R{1.2cm}R{1.45cm}L{2.2cm}R{1.0cm}R{0.9cm}", A7, blank_repeats=("Survey", "Analysis")))
    # A8: bootstrap of the calibration pairs
    T8 = pd.read_csv(R / "f1_v6_table_S8.csv")
    fmt = lambda v: f"{v:.1f}"
    A8 = pd.DataFrame({"Quantity": T8.quantity.str.replace("ug/L", "µg/L"), "Replicates": T8.replicates,
                       "Mean": T8["mean"].map(fmt), "2.5-97.5 percentile": [f"{a:.1f} to {b:.1f}" for a, b in zip(T8.lo, T8.hi)],
                       "Replicates positive": T8.positive})
    out.append(table("**Table S8.** Uncertainty of the imputed laboratory truth in the 2012-13 upazila survey. The 944 kit-laboratory pairs were resampled with replacement. The share of the 46,976 wells truly safe is from 200 bootstrap samples, and the policy comparisons (5 team-days per 1,000 wells, 50 µg/L, 100 m; mean over 52 blocks) are from 20 bootstrap replicates of the campaigns, each with its own resampled pairs shared by all blocks and policies.",
                     r"L{5.0cm}R{1.6cm}R{1.4cm}R{2.6cm}R{2.0cm}", A8))
    # A9: calibration of P(safe)
    T9 = pd.read_csv(R / "f1_v6_calibration.csv")
    T9 = T9.sort_values(["area", "thr", "frac", "layer"], key=lambda s: s.map({"all": 0, "shallow": 1, "deep": 2}) if s.name == "layer" else s)
    A9 = pd.DataFrame({"Survey": T9.area.map({"census": "2000-01 census", "upazila": "2012-13 upazila survey"}),
                       "Threshold (µg/L)": T9.thr.astype(int), "Wells tested (%)": (100 * T9.frac).astype(int),
                       "Layer": T9.layer, "Predictions": T9.n.astype(int), "Truly safe (%)": (100 * T9.safe_share).map(fmt),
                       "Brier, GP": T9.brier_gp.map("{:.3f}".format), "Brier, prior": T9.brier_prior.map("{:.3f}".format),
                       "Log loss, GP": T9.logloss_gp.map("{:.3f}".format), "Log loss, prior": T9.logloss_prior.map("{:.3f}".format)})
    out.append(table("**Table S9.** Held-out calibration experiment for the predicted probability that a well is safe (split 0, both directions of cross-fitting, 3 repetitions). The tested wells were chosen at random, not by an adaptive policy: a random 5% or 20% of the wells of each block were treated as tested, and the Gaussian process (GP) fitted on the other half, or the depth prior alone, predicted the remaining wells. Lower Brier score and log loss are better. Reliability diagrams are in Figure S2.",
                     r"L{2.2cm}R{1.2cm}R{1.2cm}L{1.2cm}R{1.4cm}R{1.2cm}R{1.2cm}R{1.2cm}R{1.3cm}R{1.3cm}", A9,
                     blank_repeats=("Survey", "Threshold (µg/L)", "Wells tested (%)")))
    out.append("![**Figure S2.** Reliability of the Gaussian-process probability that a well is safe on held-out blocks: observed share of truly safe wells against the mean predicted probability, by decile of prediction (deciles with at least 30 wells), for 5% and 20% of wells tested and both thresholds.](figures/figS2_calibration.png)\n")
    # A10: kit categories of the calibration pairs
    T10 = pd.read_csv(R / "f1_v6_table_S10.csv")
    A10 = pd.DataFrame({"Kit reading (µg/L)": T10.kit.astype(int), "Pairs": T10.n.astype(int),
                        "Median laboratory value (µg/L)": T10["median"].map(fmt),
                        "Laboratory ≤10 µg/L (%)": (100 * T10.safe10).map(fmt), "Laboratory ≤50 µg/L (%)": (100 * T10.safe50).map(fmt)})
    out.append(table("**Table S10.** Laboratory arsenic by field-kit category in the 944 kit-laboratory pairs used for the kit-error model (census) and for imputing the laboratory truth (upazila survey). Readings of 999 and 1000 µg/L are the top category, coded both ways in the source data.",
                     r"R{2.2cm}R{1.4cm}R{2.8cm}R{2.6cm}R{2.6cm}", A10))
    # S11: analyses added in revision
    T = pd.read_csv(R / "f1_v6_revision_sensitivity.csv")
    f2 = "{:.2f}".format
    order = {n: i for i, n in enumerate(("joint look-ahead (spatial dependence)", "separate covariance for deep wells", "recalibrated probabilities",
                                         "kit readings on the laboratory scale", "laboratory scale and separate deep-well covariance"))}
    T = T.assign(o=T.analysis.map(order), s=T.survey.ne("2000-01 census")).sort_values(["o", "s", "thr"], ascending=[True, True, False], kind="stable")
    A = pd.DataFrame({"Analysis": T.analysis, "Survey": T.survey, "Threshold (µg/L)": T.thr.astype(int),
                      "Comparator": T.comparator.map(SHORT).fillna(T.comparator), "Learning, main analysis (%)": T.learning_base.map(fmt),
                      "Learning (%)": T.a_pct.map(fmt), "Main difference": T.base_diff.map(fmt),
                      "Difference (95% CI)": [ci(*x) for x in zip(T["diff"], T.lo, T.hi)], "*p*": T.p.map(p), "Blocks": T.units_positive})
    out.append(table("**Table S11.** Analyses added in revision that change the probabilities used by the learning policy (Text S1). Same design as the main analysis (5 team-days per 1,000 wells, 100 m); difference between the learning policy and each comparator in percentage points, next to the difference in the main analysis; paired *t*-test over blocks, unadjusted.",
                     r"L{2.8cm}L{2.0cm}R{1.3cm}L{1.8cm}R{1.4cm}R{1.2cm}R{1.4cm}L{2.2cm}R{1.0cm}R{0.9cm}", A, blank_repeats=("Analysis", "Survey")))
    # S12: calibration within the policy
    T = pd.read_csv(R / "f1_v6_policy_calibration.csv")
    mo = {"gp": "main analysis", "recalibrated": "recalibrated", "corrected": "laboratory scale and separate deep-well covariance"}
    so = {"chosen": 0, "remaining 5%": 1, "remaining 20%": 2}
    T = T.assign(m=T.model.map({k: i for i, k in enumerate(mo)}), o=T.set.map(so)).sort_values(["area", "thr", "m", "o"], ascending=[True, False, True, True])
    A = pd.DataFrame({"Survey": T.area.map({"census": "2000-01 census", "upazila": "2012-13 upazila survey"}), "Threshold (µg/L)": T.thr.astype(int),
                      "Probabilities": T.model.map(mo), "Wells": T.set.map({"chosen": "chosen by the policy", "remaining 5%": "untested, 5% tested", "remaining 20%": "untested, 20% tested"}),
                      "Predictions": T.n.astype(int), "Mean predicted safe (%)": (100 * T.predicted).map(fmt), "Truly safe (%)": (100 * T.observed).map(fmt),
                      "Brier": T.brier.map("{:.3f}".format), "Brier, prior": T.brier_prior.map("{:.3f}".format), "Calibration error": T.ece.map("{:.3f}".format)})
    out.append(table("**Table S12.** Calibration of the probability that a well is safe within campaigns run by the learning policy itself, where the tested wells are chosen adaptively (100 m; split 0). Brier, prior: Brier score of the depth prior on the same wells; calibration error: mean absolute difference between predicted probability and observed share over ten equal-width bins, weighted by the number of predictions.",
                     r"L{2.0cm}R{1.3cm}L{2.8cm}L{2.4cm}R{1.5cm}R{1.6cm}R{1.2cm}R{1.0cm}R{1.0cm}R{1.4cm}", A, blank_repeats=("Survey", "Threshold (µg/L)", "Probabilities")))
    # S13: longer campaigns
    T = pd.read_csv(R / "f1_v6_long_summary.csv")
    T = T[T.effort.isin([5, 10, 20, 30, 40, 50, 60])].assign(o=lambda x: x.group.map({"all": 0, "t0": 1, "t1": 2, "t2": 3})).sort_values(["area", "o", "effort"])
    T = T[T.group != "t1"]
    A = pd.DataFrame({"Survey": T.area.map({"araihazar": "2000-01 census", "bd2012": "2012-13 upazila survey"}),
                      "Households": T.group.map({"all": "all exposed", "t0": "third with fewest safe wells", "t2": "third with most safe wells"}),
                      "Team-days per 1,000 wells": T.effort.astype(int), "Door-to-door (%)": T.sweep.map(fmt), "Learning (%)": T.learning.map(fmt),
                      "Learning, then door to door (%)": T.mixed20.map(fmt), "Learning minus door-to-door (95% CI)": [ci(*x) for x in zip(T["diff"], T.lo, T.hi)], "Blocks": T.blocks})
    out.append(table("**Table S13.** Longer campaigns: exposed households protected (%) by the local share of safe wells (tertiles as in Table S3), for door-to-door testing, the learning policy, and the learning policy for 20 team-days per 1,000 wells followed by door-to-door testing (50 µg/L, 100 m; 2 splits; 4 runs per split in the census and 2 in the upazila survey). Door-to-door testing has tested every well by 60 team-days. Blocks without exposed households in a third are left out of that row. One upazila block has no exposed households at 50 µg/L, so 51 of the 52 blocks remain (Text S1). Values at 5 team-days also differ slightly from Table 2 because fewer runs were made.",
                     r"L{2.4cm}L{3.0cm}R{1.8cm}R{1.6cm}R{1.4cm}R{2.0cm}L{3.0cm}R{1.0cm}", A, blank_repeats=("Survey", "Households")))
    # S14: break-even
    T = pd.read_csv(R / "f1_v6_breakeven.csv")
    A = pd.DataFrame({"Setting": T.setting, "Comparator": T.comparator, "Relative gain (%)": T.rel_gain.map("{:.0f}".format),
                      "Break-even extra cost per team-day (US$, 95% CI)": [ci(*x) for x in zip(T.extra_per_day, T.extra_lo, T.extra_hi)],
                      "Same, if a team-day costs twice as much (US$)": T.extra_per_day_double.map(fmt),
                      **{f"Team-days to recover US${F:,}": T[f"days_to_recover_{F}"].map("{:.0f}".format) for F in (5000, 20000, 50000)}})
    out.append(table("**Table S14.** Break-even analysis at the primary effort (50 µg/L, 100 m). Extra cost per team-day at which the learning policy still costs no more per person protected than the comparator, with a shared field cost of US$28.80 per team-day, and the number of team-days after which a fixed extra cost (software, phones, training) would be offset if there is no extra daily cost and the gain at the primary effort persists. The gain narrows as testing nears completion (Table S13; Text S1), so these are estimates, not money recovered.",
                     r"L{3.2cm}L{1.8cm}R{1.4cm}R{3.2cm}R{2.4cm}R{1.6cm}R{1.6cm}R{1.6cm}", A, blank_repeats=("Setting",)))
    # S15: conditions for the gain
    T = pd.read_csv(R / "f1_v6_block_drivers.csv")
    fl = {"safe_share": "share of wells safe", "neighbours": "median number of wells within 100 m", "deep_share": "share of deep wells",
          "clustering": "clustering of safe and unsafe wells", "no_safe_well": "share of unsafe wells with no safe well within 100 m", "wells": "number of wells"}
    A = pd.DataFrame({"Feature of the block": T.feature.map(fl), "Median (range)": [f"{a:.2f} ({b:.2f} to {c:.2f})" if c <= 1 else f"{a:.0f} ({b:.0f} to {c:.0f})" for a, b, c in zip(T["median"], T["min"], T["max"])],
                      "Gain over": T.outcome.map({"gain_sweep": "Door-to-door", "gain_static": "Static plan"}), "Spearman correlation": T.rho.map(f2), "*p*": T.p.map(p),
                      "Mean gain, lowest third": T.low_third.map(fmt), "Middle third": T.mid_third.map(fmt), "Highest third": T.high_third.map(fmt)})
    out.append(table("**Table S15.** Conditions under which the learning policy gains most: correlation over the 52 upazila blocks between the gain (percentage points, primary effort, 50 µg/L, 100 m) and features of the block, and mean gain in thirds of the blocks. Clustering: observed minus expected share of neighbours within 100 m with the same status. Exploratory; *p* unadjusted.",
                     r"L{4.4cm}L{3.0cm}L{1.8cm}R{1.6cm}R{1.0cm}R{1.6cm}R{1.4cm}R{1.4cm}", A, blank_repeats=("Feature of the block", "Median (range)")))
    # S16: computing
    T = pd.read_csv(R / "f1_v6_phone_timing.csv")
    A = pd.DataFrame({"Block": T.block, "Wells": T.wells, "Tests": T.tests, "Median time per step (ms)": T.median_ms, "95th percentile (ms)": T.p95_ms, "Longest (ms)": T.max_ms,
                      "Set-up (ms)": T.setup_ms, "Model memory (MB)": T.memory_mb, "Same wells chosen as in the simulator": T.same})
    out.append(table(f"**Table S16.** Time for one complete step of the learning policy (model update, prediction for all untested wells and choice of the next well) on a smartphone in airplane mode ({T.device[0]}) in the largest block of each survey. Two earlier runs on the same phone gave medians of 0.7 and 2.1 ms, a longest step of 11.1 ms and the same wells.",
                     r"L{3.4cm}R{1.2cm}R{1.2cm}R{1.8cm}R{1.8cm}R{1.4cm}R{1.4cm}R{1.8cm}R{2.6cm}", A))
    (M / "supplementary.md").write_text("\n".join(out), encoding="utf-8")
    print("supplementary.md written:", sum(len(x.splitlines()) for x in out), "lines")


if __name__ == "__main__":
    main()
