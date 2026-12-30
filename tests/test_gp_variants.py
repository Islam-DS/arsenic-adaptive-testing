"""Tests of the GP variants and simulator options added in revision.   python -X utf8 -m pytest tests -q"""
import numpy as np, pandas as pd
from test_sim4 import block, campaign, kit_model, go, FIELD
from sim2 import GPLearner
from sim4 import run4
from gp_variants import IncGP, RecalGP, kit_to_lab, to_lab_scale

PAR = (0.2, 300.0, 0.1)


def two_layers(seed=0):
    b = block(seed=seed)
    b["deep"] = (np.arange(len(b)) % 4 == 0).astype(int)
    b["depth_ft"] = np.where(b.deep == 1, 160.0, 40.0)
    return b


def test_incremental_gp_equals_batch_gp():
    camp = campaign(two_layers(3), kit=kit_model())
    inc, gp, rng = IncGP(PAR), GPLearner(*PAR), np.random.default_rng(0)
    order = rng.permutation(camp.n)
    for k in (0, 1, 5, 40, 120):
        t = np.sort(order[:k]); u = np.setdiff1d(np.arange(camp.n), t)
        assert np.allclose(inc.predict(camp, t, u), gp.predict(camp, t, u), atol=1e-9)


def test_campaign_identical_with_incremental_gp():
    a, _ = go(campaign(two_layers(4), kit=kit_model()), learner=GPLearner(*PAR))
    b, _ = go(campaign(two_layers(4), kit=kit_model()), learner=IncGP(PAR))
    pd.testing.assert_frame_equal(a, b)


def test_deep_parameters_change_only_deep_predictions():
    camp = campaign(two_layers(5), kit=kit_model())
    t = np.arange(0, 60); u = np.arange(60, camp.n)
    p, q = IncGP(PAR).predict(camp, t, u), IncGP(PAR, (0.4, 1000.0, 0.1)).predict(camp, t, u)
    deep = camp.layer[u] == 1
    assert np.allclose(p[~deep], q[~deep]) and not np.allclose(p[deep], q[deep])


def test_joint_samples_match_marginals_and_exclude_tested():
    camp = campaign(two_layers(6), kit=kit_model())
    gp, t = IncGP(PAR), np.arange(0, 50)
    S = gp.sample_safe(camp, t, 6000, np.random.default_rng(1)); u = np.arange(50, camp.n)
    assert not S[:, t].any()
    assert np.abs(S[:, u].mean(0) - gp.predict(camp, t, u)).max() < 0.035


def test_identity_recalibration_changes_nothing():
    camp = campaign(two_layers(7), kit=kit_model()); t = np.arange(30); u = np.arange(30, camp.n)
    assert np.allclose(RecalGP(IncGP(PAR), 0.0, 1.0).predict(camp, t, u), np.clip(IncGP(PAR).predict(camp, t, u), 1e-6, 1 - 1e-6))


def test_sweep_after_zero_is_the_sweep_and_joint_runs():
    r = lambda pol, **k: run4(campaign(two_layers(8), kit=kit_model()), pol, IncGP(PAR), np.random.default_rng(0), FIELD,
                              days=3, marks_days=(1, 2, 3), **k)[0]
    assert r("learning", sweep_after=0) == r("sweep")
    assert r("learning", joint=100)[-1]["tests"] > 0


def test_kit_readings_convert_to_mean_log_laboratory_value():
    pairs = pd.DataFrame(dict(kit=[0, 0, 10, 10, 999, 1000], lab=[0.5, 10, 1, 100, 100, 10000]))
    t = kit_to_lab(pairs)
    assert np.allclose(to_lab_scale(np.log10([1, 10, 1000, 999]), t), [0.5, 1.0, 3.0, 3.0])
