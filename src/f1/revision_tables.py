"""Compare the revision's sensitivity runs with the main analysis.   python -X utf8 src/f1/revision_tables.py
Writes results/f1_v6_revision_sensitivity.csv (primary effort, 100 m, both thresholds)."""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figures6 import load, effort, unit_means, compare, ARMS, HEAD, RES

RUNS = (
        ("2000-01 census", "v6_main", "v6_kitscale", "kit readings on the laboratory scale"),
        ("2012-13 upazila survey", "v6_bd2012", "v6_bd2012_kitscale", "kit readings on the laboratory scale"),
        ("2000-01 census", "v6_main", "v6_corrected", "laboratory scale and separate deep-well covariance"),
        ("2012-13 upazila survey", "v6_bd2012", "v6_bd2012_corrected", "laboratory scale and separate deep-well covariance"),
        ("2000-01 census", "v6_main", "v6_layergp", "separate covariance for deep wells"),
        ("2012-13 upazila survey", "v6_bd2012", "v6_bd2012_layergp", "separate covariance for deep wells"),
        ("2000-01 census", "v6_main", "v6_recal", "recalibrated probabilities"),
        ("2012-13 upazila survey", "v6_bd2012", "v6_bd2012_recal", "recalibrated probabilities"),
        ("2000-01 census", "v6_main", "v6_joint", "joint look-ahead (spatial dependence)"))

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rows = []
    for survey, base, tag, name in RUNS:
        if not (RES / f"f1_{tag}.json").exists():
            continue
        s, b = effort(load(tag)), effort(load(base))
        for thr in (50, 10):
            ss, bb = s[s.thr == thr], b[b.thr == thr]
            if ss.empty:
                continue
            um = lambda e, a: 100 * unit_means(e, "protected_share").query("arm == @a").set_index("unit").protected_share
            for c in ("sweep:-", "static:-", "adaptive:-"):       # comparators must reproduce the main runs exactly
                if not ("bd2012" in tag and ("kitscale" in tag or "corrected" in tag)):   # there the depth prior changes too
                    assert np.allclose(um(ss, c), um(bb, c)), (tag, thr, c)
                r = compare(ss, HEAD, c); r0 = compare(bb, HEAD, c)
                chg = um(ss, HEAD) - um(bb, HEAD)
                rows.append(dict(survey=survey, analysis=name, thr=thr, comparator=ARMS[c][0], learning_base=um(bb, HEAD).mean(),
                                 change=chg.mean(), change_se=chg.std(ddof=1) / np.sqrt(len(chg)), base_diff=r0["diff"], **r))
    T = pd.DataFrame(rows); T.to_csv(RES / "f1_v6_revision_sensitivity.csv", index=False)
    print(T[["survey", "analysis", "thr", "comparator", "learning_base", "a_pct", "change", "change_se", "base_diff", "diff", "lo", "hi", "p",
             "units_positive", "rel_pooled"]].round(3).to_string())
