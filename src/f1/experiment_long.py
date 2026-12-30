"""Who benefits, and when, if a campaign continues until nearly every well is tested (added in revision).

    python -X utf8 src/f1/experiment_long.py

Same simulator, fitting halves, kit model, imputation and look-ahead weights as experiment4.py, 50 ug/L and 100 m, but run
to 80 team-days per 1,000 wells. Two mixed policies start with the learning policy and finish door to door after 10 or 20
team-days per 1,000 wells. Writes results/f1_v6_long.csv (campaign level, at fixed team-days per 1,000 wells).
"""
import pathlib, sys, zlib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from data import load_wells, load_kit, ROOT
from data_ext import load_bd2012
from sim2 import Campaign, KitModel, Field
from sim4 import run4
from experiment import build_models
from experiment3 import tertiles
from experiment4 import resplit, impute_lab
from gp_variants import IncGP

EFFORTS = (5, 10, 20, 30, 40, 50, 60, 80)
POLICIES = {"sweep": ("sweep", 0, None), "static": ("static", 0.05, None), "adaptive": ("adaptive", 0.1, None),
            "learning": ("learning", 0.1, None), "learning10_sweep": ("learning", 0.1, 10), "learning20_sweep": ("learning", 0.1, 20)}


def one(area, split, name, blk, prior, par, arm, seed, kit, kit_df):
    key, thr = zlib.crc32(f"{area}/{name}".encode()), 50
    rng = np.random.default_rng([seed, key, 100, thr, split, 1000])
    b = blk
    if area == "bd2012":
        b = blk.copy()
        b["kit_obs"] = b["as_ppb"].to_numpy()
        b["as_ppb"] = impute_lab(kit_df, b["kit_obs"].to_numpy(), rng)
    camp = Campaign(b, prior, 100, thr, rng, kit=kit)
    policy, lam, after = POLICIES[arm]
    k = camp.n / 1000
    tert = tertiles(b, thr)
    out, n_exp = run4(camp, policy, IncGP(par), np.random.default_rng([seed, key, 7, split]), Field(test_min=20), days=80 * k, lam=lam,
                      tertile=tert, marks_days=[e * k for e in EFFORTS], sweep_after=None if after is None else after * k)
    nt = [int(((tert == t) & ~camp.truth_safe).sum()) for t in range(3)]
    return [dict(area=area, split=split, block=name, seed=seed, arm=arm, effort=e, n=camp.n, exposed=n_exp, tests=r["tests"],
                 protected=r["protected"], **{f"prot_t{t}": r[f"prot_t{t}"] for t in range(3)},
                 **{f"exp_t{t}": nt[t] for t in range(3)}) for e, r in zip(EFFORTS, out)]


def main():
    kit_df, jobs = load_kit(), []
    for area, d0, seeds in (("araihazar", load_wells(), 4), ("bd2012", load_bd2012(), 2)):
        kit = KitModel(kit_df) if area == "araihazar" else None
        for split in range(2):
            d = resplit(d0, split)
            H = {s: {b: g.reset_index(drop=True) for b, g in d[d.split == s].groupby("block")} for s in ("dev", "test")}
            for fit, ev in (("dev", "test"), ("test", "dev")):
                prior, m = build_models(list(H[fit].values()), 50, 0, ["gp"])
                g = m["gp"]
                jobs += [(area, split, b, blk, prior, (g.sill, g.range_m, g.nugget), arm, s, kit, kit_df)
                         for b, blk in H[ev].items() for s in range(seeds) for arm in POLICIES]
    jobs.sort(key=lambda j: -len(j[3]))
    print(len(jobs), "campaigns", flush=True)
    R = pd.DataFrame([r for rr in Parallel(n_jobs=12, verbose=1)(delayed(one)(*j) for j in jobs) for r in rr])
    R.to_csv(ROOT / "results" / "f1_v6_long.csv", index=False)
    for k in range(3):
        R[f"t{k}"] = 100 * R[f"prot_t{k}"] / R[f"exp_t{k}"].clip(lower=1)
    R["all"] = 100 * R.protected / R.exposed
    R["tested"] = 100 * R.tests / R.n
    u = R.groupby(["area", "effort", "arm", "block"])[["tested", "all", "t0", "t1", "t2"]].mean()
    print(u.groupby(["area", "effort", "arm"]).mean().round(1).to_string())


if __name__ == "__main__":
    main()
