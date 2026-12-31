"""Break-even costs and block-level drivers of the gain (added in revision).   python -X utf8 src/f1/practice.py

Break-even. For the same field effort, learning and door-to-door testing need the same team-days and any cost per team-day
that both share. With R = households protected by learning / door-to-door (pooled) and c the cost of a team-day, learning
stays cheaper per person protected while its extra cost per team-day is below c (R - 1). A fixed extra cost F (software,
phones, training) is recovered after F / (c (R - 1)) team-days. Writes f1_v6_breakeven.csv.
Drivers. Spearman correlation over the 52 upazila blocks between the gain over door-to-door testing (percentage points, primary
effort, 50 ug/L) and features of the block. Writes f1_v6_block_drivers.csv and f1_v6_block_features.csv.
Break-even by effort (second revision). The gain R - 1 falls as a campaign nears completion. For a campaign over all wells of a
survey, the fixed cost offset after D team-days is c D (R(D) - 1). Writes f1_v6_breakeven_by_effort.csv.
Block without exposed households (second revision). One upazila block has none at 50 ug/L and counts as zero for every policy;
the primary comparisons are repeated without it. Writes f1_v6_zero_block.csv.
"""
import pathlib, sys
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from figures6 import load, effort, unit_means, compare, HEAD, RES
from inference import USD_PER_TEST_ALLIN, TESTS_PER_DAY_FIELD

DAY = USD_PER_TEST_ALLIN * TESTS_PER_DAY_FIELD
SETS = (("2000-01 census", "v6_main"), ("2012-13 upazila survey", "v6_bd2012"), ("Census, field realism", "v6_field"),
        ("Census, about 12 tests per day", "v6_t29"), ("2012-13, about 12 tests per day", "v6_bd2012_t29"))


def breakeven():
    rows = []
    for lab, tag in SETS:
        e = effort(load(tag)); e = e[e.thr == 50]
        for c, cl in (("sweep:-", "Door-to-door"), ("static:-", "Static plan")):
            r = compare(e, HEAD, c); R = r["rel_pooled"] / 100
            u = unit_means(e, "protected_share").pivot(index="unit", columns="arm", values=["protected_share", "exposed"])
            a, b, w = u["protected_share"][HEAD], u["protected_share"][c], u["exposed"][HEAD]
            rng = np.random.default_rng(0)                              # bootstrap over blocks
            ix = rng.integers(0, len(a), (5000, len(a)))
            bs = (a.values * w.values)[ix].sum(1) / (b.values * w.values)[ix].sum(1) - 1
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row = dict(setting=lab, comparator=cl, rel_gain=100 * R, rel_lo=100 * lo, rel_hi=100 * hi, extra_per_day=DAY * R,
                       extra_lo=DAY * lo, extra_hi=DAY * hi, extra_per_day_double=2 * DAY * R)
            for F in (5000, 20000, 50000):
                row[f"days_to_recover_{F}"] = F / (DAY * R)
            rows.append(row)
    B = pd.DataFrame(rows); B.to_csv(RES / "f1_v6_breakeven.csv", index=False)
    print(B.round(1).to_string())


def drivers():
    from data_ext import load_bd2012
    d = load_bd2012()
    e = effort(load("v6_bd2012")); e = e[e.thr == 50]
    u = unit_means(e, "protected_share").pivot(index="unit", columns="arm", values="protected_share")
    F = []
    for b, g in d.groupby("block"):
        X = g[["x", "y"]].to_numpy(); safe = (g.as_ppb <= 50).to_numpy(); tree = cKDTree(X)
        nb = tree.query_ball_point(X, 100)
        loc = np.array([safe[v].mean() for v in nb])
        k = [v for v in nb if len(v) > 1]
        same = np.mean([np.mean(safe[[j for j in v if j != i]] == safe[i]) for i, v in enumerate(nb) if len(v) > 1])
        F.append(dict(unit="bd2012/" + b, wells=len(g), safe_share=safe.mean(), neighbours=np.median([len(v) - 1 for v in nb]),
                      deep_share=g.deep.mean(), clustering=same - (safe.mean() ** 2 + (1 - safe.mean()) ** 2),
                      no_safe_well=np.mean([not safe[v].any() for i, v in enumerate(nb) if not safe[i]] or [0.0])))
    F = pd.DataFrame(F).set_index("unit")
    F["gain_sweep"], F["gain_static"], F["learning"] = 100 * (u[HEAD] - u["sweep:-"]), 100 * (u[HEAD] - u["static:-"]), 100 * u[HEAD]
    F.to_csv(RES / "f1_v6_block_features.csv")
    rows = []
    for f in ("safe_share", "neighbours", "deep_share", "clustering", "no_safe_well", "wells"):
        for y in ("gain_sweep", "gain_static"):
            r = stats.spearmanr(F[f], F[y]); q = pd.Series("", F.index)
            for lab, ix in zip(("low", "mid", "high"), np.array_split(F[f].sort_values(kind="stable").index, 3)):   # 18, 17, 17 blocks
                q[ix] = lab
            m, n = F.groupby(q, observed=True)[y].mean(), F.assign(p=F[y] > 0).groupby(q, observed=True).p.sum()
            rows.append(dict(feature=f, median=F[f].median(), min=F[f].min(), max=F[f].max(), outcome=y, rho=r.statistic, p=r.pvalue,
                             **{f"{k}_third": m[k] for k in m.index}, **{f"{k}_positive": n[k] for k in n.index}))
    D = pd.DataFrame(rows); D.to_csv(RES / "f1_v6_block_drivers.csv", index=False); print(D.round(3).to_string())


def long_summary():
    """Protection by tertile when campaigns continue (experiment_long.py): learning, alone or finished door to door, against
    door-to-door testing; block means, 95% t-intervals of the paired difference. Writes f1_v6_long_summary.csv."""
    d = pd.read_csv(RES / "f1_v6_long.csv")
    cols = {"all": ("protected", "exposed"), **{f"t{k}": (f"prot_t{k}", f"exp_t{k}") for k in range(3)}}
    for c, (a, b) in cols.items():
        d[c] = 100 * d[a] / d[b].where(d[b] > 0)
    u = d.groupby(["area", "effort", "arm", "block"])[list(cols)].mean()
    rows = []
    for area in ("araihazar", "bd2012"):
        for e in sorted(d.effort.unique()):
            for g in cols:
                L, S = u.loc[(area, e, "learning")][g], u.loc[(area, e, "sweep")][g]
                q = (L - S).dropna(); half = stats.t.ppf(0.975, len(q) - 1) * q.sem()
                M = u.loc[(area, e, "learning20_sweep")][g]
                rows.append(dict(area=area, effort=e, group=g, blocks=len(q), learning=L[q.index].mean(), sweep=S[q.index].mean(),
                                 mixed20=M[q.index].mean(), diff=q.mean(), lo=q.mean() - half, hi=q.mean() + half))
    T = pd.DataFrame(rows); T.to_csv(RES / "f1_v6_long_summary.csv", index=False); print(T.round(1).to_string())


def breakeven_by_effort():
    from data import load_wells
    from data_ext import load_bd2012
    wells = {"araihazar": len(load_wells()), "bd2012": len(load_bd2012())}
    d = pd.read_csv(RES / "f1_v6_long.csv")
    m = d.groupby(["area", "effort", "arm", "block"])[["protected", "exposed"]].mean().groupby(["area", "effort", "arm"]).sum()
    s = (m.protected / m.exposed).unstack()
    T = (s["learning"] / s["sweep"] - 1).rename("rel").reset_index()
    T["wells"] = T.area.map(wells); T["team_days"] = T.effort * T.wells / 1000
    T["extra_per_day"] = DAY * T.rel; T["offset_usd"] = T.team_days * T.extra_per_day; T["rel_gain"] = 100 * T.pop("rel")
    T.to_csv(RES / "f1_v6_breakeven_by_effort.csv", index=False); print(T.round(1).to_string())


def zero_block():
    e = effort(load("v6_bd2012")); e = e[e.thr == 50]
    x = e.groupby("unit").exposed.max(); empty = list(x.index[x == 0]); rows = []
    for c in ("sweep:-", "static:-", "adaptive:-"):
        for lab, q in (("all blocks", e), ("without the block", e[~e.unit.isin(empty)])):
            rows.append(dict(comparator=c, blocks=q.unit.nunique(), set=lab, excluded=" ".join(empty), **compare(q, HEAD, c)))
    T = pd.DataFrame(rows); T.to_csv(RES / "f1_v6_zero_block.csv", index=False); print(T.round(4).to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    breakeven(); drivers(); long_summary(); breakeven_by_effort(); zero_block()
