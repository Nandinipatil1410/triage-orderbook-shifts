from triage.book import GAP, NOT_SYNCED, OK, STALE, OrderBook


def snap(uid=100):
    return {"lastUpdateId": uid, "bids": [["10.0", "1"], ["9.9", "2"]], "asks": [["10.1", "1"], ["10.2", "3"]]}


def ev(U, u, pu, b=(), a=()):
    return {"U": U, "u": u, "pu": pu, "b": list(b), "a": list(a)}


def test_not_synced_before_snapshot():
    assert OrderBook().apply(ev(1, 2, 0)) == NOT_SYNCED


def test_stale_then_straddle_then_chain():
    bk = OrderBook()
    bk.load_snapshot(snap(100))
    assert bk.apply(ev(90, 95, 89)) == STALE
    assert bk.apply(ev(96, 105, 95, b=[["10.0", "0"], ["10.05", "4"]])) == OK  # straddles 100
    assert bk.apply(ev(106, 110, 105, a=[["10.1", "0"]])) == OK
    assert bk.best() == (10.05, 10.2)
    assert bk.top(1) == ([(10.05, 4.0)], [(10.2, 3.0)])


def test_snapshot_too_old_is_gap():
    bk = OrderBook()
    bk.load_snapshot(snap(100))
    assert bk.apply(ev(101, 110, 100)) == GAP  # first event starts after snapshot
    assert not bk.synced


def test_broken_pu_chain_is_gap():
    bk = OrderBook()
    bk.load_snapshot(snap(100))
    assert bk.apply(ev(99, 101, 98)) == OK
    assert bk.apply(ev(103, 104, 102)) == GAP  # pu should be 101
    assert bk.apply(ev(105, 106, 104)) == NOT_SYNCED
