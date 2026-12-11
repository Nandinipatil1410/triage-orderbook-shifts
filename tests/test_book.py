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


def test_two_tier_book_matches_full_sorted_across_large_price_move():
    s = {
        "lastUpdateId": 100,
        "bids": [[f"{100.0 - i * 0.1:.1f}", str(i + 1)] for i in range(40)],
        "asks": [[f"{100.1 + i * 0.1:.1f}", str(i + 1)] for i in range(40)],
    }
    bk_fast = OrderBook(hot_bps=20.0)
    bk_full = OrderBook(hot_bps=None)
    bk_fast.load_snapshot(s)
    bk_full.load_snapshot(s)
    # Remove top 15 bids to force hot-zone recentering, and mutate far levels
    dels = [[f"{100.0 - i * 0.1:.1f}", "0"] for i in range(15)]
    e1 = ev(99, 101, 98, b=dels + [["97.0", "99"]], a=[["103.5", "50"], ["100.1", "0"]])
    assert bk_fast.apply(e1) == OK
    assert bk_full.apply(e1) == OK
    assert bk_fast.top(10) == bk_full.top(10)
    assert bk_fast.best() == bk_full.best()
    # Second event after recentering
    e2 = ev(102, 103, 101, b=[["98.5", "0"], ["98.45", "7"]], a=[["100.15", "8"]])
    assert bk_fast.apply(e2) == OK
    assert bk_full.apply(e2) == OK
    assert bk_fast.top(10) == bk_full.top(10)
    assert bk_fast.best() == bk_full.best()
