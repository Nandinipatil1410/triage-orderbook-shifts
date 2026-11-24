from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from triage.features import FEATURES, compute_features
from triage.grid import LEVELS
from triage.stream_features import StreamingFeatures

GRID = Path("data/grid/tardis/2026-11-01.feather")


@pytest.mark.skipif(not GRID.exists(), reason="needs the Tardis grid for 2026-11-01")
def test_streaming_features_match_batch():
    g = pd.read_feather(GRID).iloc[:12000].reset_index(drop=True)
    g = g.drop(index=range(7000, 7013)).reset_index(drop=True)  # a 1.3 s gap -> new segment
    batch = compute_features(g)[FEATURES].to_numpy()
    sf = StreamingFeatures()
    cols = lambda p: [f"{p}{i}" for i in range(LEVELS)]  # noqa: E731
    bp, bq, ap, aq = (g[cols(p)].to_numpy() for p in ("bp", "bq", "ap", "aq"))
    ts, buy, sell = g["ts"].to_numpy(), g["buy_qty"].to_numpy(), g["sell_qty"].to_numpy()
    stream = np.array([sf.update(int(ts[i]), list(bp[i]), list(bq[i]), list(ap[i]), list(aq[i]),
                                 float(buy[i]), float(sell[i])) for i in range(len(g))])
    assert np.array_equal(np.isnan(batch), np.isnan(stream))
    ok = ~np.isnan(batch)
    np.testing.assert_allclose(stream[ok], batch[ok], rtol=1e-6, atol=1e-6)
