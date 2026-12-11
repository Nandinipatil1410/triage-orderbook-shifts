import numpy as np

from triage.online_baselines import AdaptiveForestADWIN, OnlineSGDADWIN


def test_online_baselines_adapt_after_concept_flip():
    rng = np.random.default_rng(7)
    n_tr = 3000
    Xtr = rng.normal(size=(n_tr, 6))
    ytr = np.where(Xtr[:, 0] > 0.6, 2, np.where(Xtr[:, 0] < -0.6, 0, 1))

    # Stream: 60 s matching training, then 120 s with up/down inverted
    n_pre, n_post = 600, 1200
    Xs = rng.normal(size=(n_pre + n_post, 6))
    ys_raw = np.where(Xs[:, 0] > 0.6, 2, np.where(Xs[:, 0] < -0.6, 0, 1))
    ys = np.r_[ys_raw[:n_pre], 2 - ys_raw[n_pre:]]

    sgd = OnlineSGDADWIN(6, seed=42).warm_start(Xtr, ytr)
    res_sgd = sgd.simulate_stream(Xs, ys)
    assert res_sgd["P"].shape == (len(ys), 3)
    assert np.allclose(res_sgd["P"].sum(1), 1.0, atol=1e-5)
    assert res_sgd["resets"] >= 1

    arf = AdaptiveForestADWIN(n_trees=5, min_bg_rows=300, seed=42).warm_start(Xtr, ytr)
    res_arf = arf.simulate_stream(Xs, ys)
    assert res_arf["P"].shape == (len(ys), 3)
    assert np.allclose(res_arf["P"].sum(1), 1.0, atol=1e-5)
    assert res_arf["swaps"] >= 1
