"""Calibration of P(safe) inside the learning policy itself (added in revision).   python -X utf8 src/f1/policy_calibration.py

The learning policy is run as in the main analysis (split 0, both directions of cross-fitting, 3 runs per block, 20 days).
Two sets of predictions are kept: for each well the policy chose, P(safe) just before its test ('chosen'); and for the wells
still untested once the policy had tested 5% or 20% of the block ('remaining'). They are scored against the true status, for
the Gaussian process, two variants with their own runs (recalibrated; kit scale and deep wells corrected) and the depth prior. Writes f1_v6_policy_calibration*.csv(.gz).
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
from experiment4 import impute_lab
from gp_variants import IncGP, RecalGP, fit_deep, fit_recal, kit_to_lab, to_lab_scale

RES, FRACS = ROOT / "results", (0.05, 0.2)


class Recorder:
    def __init__(self, gp):
        self.gp, self.prev, self.rows, self.done = gp, None, [], set()

    def predict(self, camp, tested, untested):
        p = self.gp.predict(camp, tested, untested)
        if self.prev is not None:
            for j in np.setdiff1d(tested, self.prev[0]):
                self.rows.append(("chosen", self.prev[1][j], camp.p_prior[j], int(camp.truth_safe[j]), int(camp.layer[j])))
        full = np.full(camp.n, np.nan); full[untested] = p
        self.prev = (tested.copy(), full)
        for f in FRACS:
            if f not in self.done and len(tested) >= f * camp.n:
                self.done.add(f)
                self.rows += [(f"remaining {int(100 * f)}%", a, b, int(y), int(l)) for a, b, y, l in
                              zip(p, camp.p_prior[untested], camp.truth_safe[untested], camp.layer[untested])]
        return p


def one(area, thr, name, blk, prior, par, ab, model, rep, kit, kit_df):
    rng = np.random.default_rng([rep, zlib.crc32(f"{area}/{name}".encode()), int(thr), 77])
    b = blk
    if area == "upazila":
        b = blk.copy()
        b["kit_obs"] = b["as_ppb"].to_numpy()
        b["as_ppb"] = impute_lab(kit_df, b["kit_obs"].to_numpy(), rng)
    camp = Campaign(b, prior, 100, thr, rng, kit=kit)
    if model == "corrected":
        camp.kit_log = to_lab_scale(camp.kit_log, kit_to_lab(kit_df))
    rec = Recorder(RecalGP(IncGP(par), *ab) if model == "recalibrated" else IncGP(par, ab if model == "corrected" else None))
    run4(camp, "learning", rec, rng, Field(test_min=20), days=20, lam=0.1, marks_days=(20,))
    d = pd.DataFrame(rec.rows, columns=["set", "p", "p_prior", "y", "deep"])
    return d.assign(area=area, thr=thr, block=name, model=model, rep=rep)


def score(g):
    p, q, y = np.clip(g.p, 1e-6, 1 - 1e-6), g.p_prior, g.y
    bins = np.minimum((p * 10).astype(int), 9)
    b = pd.DataFrame(dict(b=bins, p=p, y=y)).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return pd.Series(dict(n=len(g), predicted=p.mean(), observed=y.mean(), brier=((p - y) ** 2).mean(),
                          brier_prior=((q - y) ** 2).mean(), ece=(b.n * (b.p - b.y).abs()).sum() / b.n.sum()))


def main():
    kit_df, jobs = load_kit(), []
    for area, d in (("census", load_wells()), ("upazila", load_bd2012())):
        kit = KitModel(kit_df) if area == "census" else None
        H = {s: {b: g.reset_index(drop=True) for b, g in d[d.split == s].groupby("block")} for s in ("dev", "test")}
        for thr in (50, 10):
            for fit, ev in (("dev", "test"), ("test", "dev")):
                fb = list(H[fit].values())
                prior, m = build_models(fb, thr, 0, ["gp"])
                g = m["gp"]; par = (g.sill, g.range_m, g.nugget)
                ab = fit_recal(fb, prior, IncGP(par), thr, kit, kit_df, area == "upazila")
                print(area, thr, fit, "recalibration", np.round(ab, 3), flush=True)
                # 'corrected': readings and (2012-13) fitting data on the laboratory scale, separate deep-well covariance
                fl = [b.assign(log_as=np.log10(np.clip(impute_lab(kit_df, b.as_ppb.to_numpy(), np.random.default_rng([944, i])), 1, None)))
                      for i, b in enumerate(fb)] if area == "upazila" else fb
                prior2, m2 = build_models(fl, thr, 0, ["gp"])
                g2 = m2["gp"]; par2 = (g2.sill, g2.range_m, g2.nugget); deep2 = fit_deep(pd.concat(fl), prior2)
                jobs += [(area, thr, b, blk, pr, pa, x, model, rep, kit, kit_df) for b, blk in H[ev].items() for rep in range(3)
                         for model, pr, pa, x in (("gp", prior, par, None), ("recalibrated", prior, par, ab),
                                                  ("corrected", prior2, par2, deep2))]
    jobs.sort(key=lambda j: -len(j[3]))
    P = pd.concat(Parallel(n_jobs=12)(delayed(one)(*j) for j in jobs), ignore_index=True)
    P.to_csv(RES / "f1_v6_policy_calibration_predictions.csv.gz", index=False, float_format="%.5f", compression="gzip")
    S = P.groupby(["area", "thr", "model", "set"]).apply(score, include_groups=False).reset_index()
    S.to_csv(RES / "f1_v6_policy_calibration.csv", index=False)
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
