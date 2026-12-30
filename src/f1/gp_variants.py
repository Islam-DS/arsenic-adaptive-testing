"""Gaussian-process variants used in the sensitivity analyses added in revision.

IncGP      the GP of sim2.GPLearner with exact one-row-per-test updates (same predictions, much faster), optionally with
           separate covariance parameters for shallow and deep wells; can also draw joint samples of the safety status
           of all untested wells, which keep the spatial dependence between neighbouring wells.
RecalGP    any learner followed by a logistic recalibration of its probabilities fitted on the fitting half.
"""
import numpy as np
from scipy.stats import norm
from scipy.special import expit, logit

EPS = 1e-6


class IncGP:
    name = "gp"

    def __init__(self, shallow, deep=None):
        self.par = (tuple(shallow), tuple(deep or shallow))      # (sill, range_m, nugget) for layer 0 and layer 1
        self.camp = None

    def _reset(self, camp):
        self.camp, self.done = camp, np.zeros(camp.n, bool)
        self.idx = [np.flatnonzero(camp.layer == L) for L in (0, 1)]
        self.pos = np.empty(camp.n, int)
        for ix in self.idx:
            self.pos[ix] = np.arange(len(ix))
        self.V = [np.empty((64, len(ix))) for ix in self.idx]    # rows of chol(K_tt)^-1 K_t.
        self.m = [0, 0]
        self.mu = [np.zeros(len(ix)) for ix in self.idx]
        self.var = [np.full(len(ix), self.par[L][0]) for L, ix in enumerate(self.idx)]

    def _add(self, t):
        c, L = self.camp, int(self.camp.layer[t])
        sill, rng_m, nug = self.par[L]
        ix, it, m = self.idx[L], self.pos[t], self.m[L]
        if m == len(self.V[L]):
            self.V[L] = np.vstack([self.V[L], np.empty_like(self.V[L])])
        V = self.V[L]
        k = sill * np.exp(-np.sqrt(((c.X[ix] - c.X[t]) ** 2).sum(1)) / rng_m)
        v = V[:m, it].copy()
        ell = np.sqrt(sill + nug - v @ v)
        row = (k - v @ V[:m]) / ell
        self.mu[L] += row * ((c.obs_log[t] - c.m0[t] - self.mu[L][it]) / ell)
        self.var[L] -= row ** 2
        V[m] = row
        self.m[L] += 1
        self.done[t] = True

    def update(self, camp, tested):
        if camp is not self.camp or self.done.sum() > len(tested) or not np.isin(np.flatnonzero(self.done), tested).all():
            self._reset(camp)
        for t in tested[~self.done[tested]]:
            self._add(t)

    def predict(self, camp, tested, untested):
        self.update(camp, tested)
        p = camp.p_prior.copy()
        for L in (0, 1):
            if self.m[L] == 0:
                continue
            sill, _, nug = self.par[L]
            ix = self.idx[L]
            scale = camp.sd0[ix] / np.sqrt(sill + nug)
            sd = np.sqrt(np.maximum(self.var[L], 1e-6) + nug) * scale
            p[ix] = norm.cdf((np.log10(camp.thr) - camp.m0[ix] - self.mu[L]) / sd)
        return p[untested]

    def sample_safe(self, camp, tested, M, rng):
        """M joint draws (M x n, bool) of 'well is safe' for the untested wells; tested wells are False."""
        self.update(camp, tested)
        S = np.zeros((M, camp.n), bool)
        for L in (0, 1):
            sill, rng_m, nug = self.par[L]
            keep = ~self.done[self.idx[L]]
            u = self.idx[L][keep]
            if not len(u):
                continue
            X = camp.X[u]
            sq = (X ** 2).sum(1)
            D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
            C = sill * np.exp(-D / rng_m)
            if self.m[L]:
                Vu = self.V[L][:self.m[L]][:, keep]
                C -= Vu.T @ Vu
            C[np.diag_indices(len(u))] += nug + 1e-9
            z = rng.standard_normal((M, len(u))) @ np.linalg.cholesky(C).T
            y = camp.m0[u] + (self.mu[L][keep] if self.m[L] else 0) + z * camp.sd0[u] / np.sqrt(sill + nug)
            S[:, u] = y <= np.log10(camp.thr)
        return S


class RecalGP:
    name = "gp"

    def __init__(self, base, a, b):
        self.base, self.a, self.b = base, a, b

    def predict(self, camp, tested, untested):
        p = np.clip(self.base.predict(camp, tested, untested), EPS, 1 - EPS)
        return expit(self.a + self.b * logit(p))


def fit_deep(fit, prior, seed=0):
    """(sill, range, nugget) by maximum likelihood on up to 1,500 deep wells, as sim.fit_gp does for shallow wells."""
    from sim import fit_gp
    e = fit[fit.deep == 1].copy()
    e["deep"] = 0                                 # fit_gp takes the wells flagged as shallow
    g = fit_gp(e, prior, seed=seed)
    return g.sill, g.range_m, g.nugget


def fit_recal(blocks, prior, gp, thr, kit, kit_df, impute, reps=2):
    """Intercept and slope of the logistic recalibration, from random 5% and 20% samples of the fitting blocks."""
    from sklearn.linear_model import LogisticRegression
    from sim2 import Campaign
    from experiment4 import impute_lab
    P, Y = [], []
    for i, blk in enumerate(blocks):
        for rep in range(reps):
            rng = np.random.default_rng([99, i, rep, int(thr)])
            b = blk
            if impute:
                b = blk.copy()
                b["kit_obs"] = b["as_ppb"].to_numpy()
                b["as_ppb"] = impute_lab(kit_df, b["kit_obs"].to_numpy(), rng)
            camp = Campaign(b.reset_index(drop=True), prior, 100, thr, rng, kit=kit)
            for frac in (0.05, 0.2):
                t = np.sort(rng.choice(camp.n, max(1, int(frac * camp.n)), replace=False))
                u = np.setdiff1d(np.arange(camp.n), t)
                P.append(gp.predict(camp, t, u)); Y.append(camp.truth_safe[u])
    x = logit(np.clip(np.concatenate(P), EPS, 1 - EPS))[:, None]
    m = LogisticRegression(C=1e6).fit(x, np.concatenate(Y))
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def kit_to_lab(kit_df):
    """Mean log10 laboratory value (>= 1 ug/L) of the kit-laboratory pairs in each kit category."""
    ll = np.log10(kit_df["lab"].clip(lower=1))
    cat = kit_df["kit"].replace(999, 1000)            # the top category is coded both ways
    return ll.groupby(cat).mean().to_dict()


def to_lab_scale(kit_log, table):
    """Convert log10 kit readings (0 stands for a reading of 0) to the expected log10 laboratory value.

    The kit reads about 1.5 times the laboratory value on average, while the depth prior and the GP describe laboratory
    values; without the conversion every reading pushes the predicted concentration of its neighbours upwards."""
    r = np.round(10 ** np.asarray(kit_log, float))
    r = np.where(r == 1, 0, np.where(r == 999, 1000, r))
    keys = np.array(sorted(table))
    near = keys[np.abs(r[:, None] - keys[None]).argmin(1)]
    return np.array([table[k] for k in near])
