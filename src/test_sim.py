import numpy as np
from sim import run_market

T = 10
bid = np.full(T, 0.40); ask = np.full(T, 0.41); mid = np.full(T, 0.405)
ON = np.ones(T, np.bool_); OFF = np.zeros(T, np.bool_); Z = np.zeros(T, np.int64)


def run(tt, tp, ts, ty, wb=ON, wa=OFF, lat=0.5, queue=50.0, size=100.0, cap=1e9, mid_=mid):
    return run_market(np.array(tt, float), np.array(tp, float), np.array(ts, float), np.array(ty, np.bool_),
                      bid, ask, mid_, wb, wa, Z, Z, lat, np.full(T, queue), np.full(T, queue), size, cap, 1.0, 3)


def test_queue_consumed_before_fill():
    side, px, q, k, *_ = run([1.0, 1.1, 1.2], [0.40] * 3, [30, 30, 30], [False] * 3)  # placed at 0, live at 0.5
    assert side.tolist() == [1, 1] and q.tolist() == [10.0, 30.0]


def test_latency_order_not_live_yet():
    side, *_ = run([0.2], [0.40], [500], [False])  # trade before order is live at 0.5
    assert len(side) == 0


def test_trade_through_fills_fully():
    side, px, q, *_ = run([1.0], [0.39], [5], [False])
    assert q.tolist() == [100.0] and px.tolist() == [0.40]


def test_cancel_takes_latency():
    wb = ON.copy(); wb[2:] = False  # decide to cancel at k=2, effective 2.5
    side, px, q, k, *_ = run([2.2, 2.7], [0.39, 0.39], [5, 5], [False, False], wb=wb, queue=0)
    assert q.tolist() == [100.0] and k.tolist() == [3]  # first trade fills (still live), second does not


def test_inventory_cap():
    side, px, q, *_ = run([1.0, 2.6], [0.39, 0.39], [5, 5], [False, False], cap=150.0, queue=0)
    assert q.sum() == 150.0


def test_markout_and_ask_side():
    m = mid.copy(); m[4:] = 0.45
    side, px, q, k, mko, pnl = run([1.0], [0.42], [5], [True], wb=OFF, wa=ON, queue=0, mid_=m)
    assert side.tolist() == [-1] and np.isclose(mko[0], -1 * (0.45 - 0.41) * 100) and np.isclose(pnl[0], (0.41 - 1.0) * 100)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
