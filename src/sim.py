"""Event-driven maker simulator replayed against real Kalshi trades.

Each second k the policy says whether to quote the bid / ask and how many ticks behind the best price
(0 = join, 1 = step back). A change (new price, cancel, re-quote) takes effect LAT seconds later; until then
the old order stays live and can be filled. A newly placed order joins behind QUEUE contracts.

Fill rules for a resting bid at price p (we buy YES); the ask is symmetric:
  * a trade where the taker SOLD YES at exactly p first consumes the queue ahead, then fills us;
  * a trade where the taker sold YES strictly below p is a trade-through: we are filled in full.
Makers pay no fee on this series. Inventory is capped at +/-CAP contracts (then only the reducing side quotes).
Per fill we record the 60 s markout against the proxy mid and the settlement PnL (outcome - price for a buy).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def run_market(tr_t, tr_p, tr_s, tr_y, bid, ask, mid, want_b, want_a, off_b, off_a,
               lat, q_b, q_a, size, cap, outcome, mk_h, dt=1.0):
    # q_b / q_a: contracts ahead of a bid / ask placed at second k (constant or measured depth)
    T = bid.shape[0]
    n_fill_max = 4096
    f_side = np.zeros(n_fill_max, np.int8); f_px = np.zeros(n_fill_max); f_q = np.zeros(n_fill_max)
    f_k = np.zeros(n_fill_max, np.int64); nf = 0
    # live orders: price (nan = none), queue ahead, remaining
    b_px = np.nan; b_q = 0.0; b_rem = 0.0
    a_px = np.nan; a_q = 0.0; a_rem = 0.0
    # pending changes: (effective time, new price or nan for cancel)
    pb_t = -1.0; pb_px = np.nan; pa_t = -1.0; pa_px = np.nan; pb_q = 0.0; pa_q = 0.0
    inv = 0.0
    j = 0; ntr = tr_t.shape[0]
    for k in range(T):
        t = k * dt
        # 1) replay trades in (k-1, k], applying pending changes when they become effective
        while j < ntr and tr_t[j] <= t:
            tt = tr_t[j]
            if pb_t >= 0 and pb_t <= tt:
                b_px = pb_px; b_q = pb_q; b_rem = size; pb_t = -1.0
            if pa_t >= 0 and pa_t <= tt:
                a_px = pa_px; a_q = pa_q; a_rem = size; pa_t = -1.0
            p = tr_p[j]; s = tr_s[j]
            if not tr_y[j]:  # taker sold YES -> hits bids
                if not np.isnan(b_px) and b_rem > 0 and inv < cap:
                    fill = 0.0
                    if p < b_px - 1e-9:
                        fill = b_rem
                    elif abs(p - b_px) < 1e-9:
                        if s > b_q:
                            fill = min(b_rem, s - b_q); b_q = 0.0
                        else:
                            b_q -= s
                    fill = min(fill, cap - inv)
                    if fill > 0 and nf < n_fill_max:
                        f_side[nf] = 1; f_px[nf] = b_px; f_q[nf] = fill; f_k[nf] = k; nf += 1
                        b_rem -= fill; inv += fill
            else:  # taker bought YES -> lifts asks
                if not np.isnan(a_px) and a_rem > 0 and inv > -cap:
                    fill = 0.0
                    if p > a_px + 1e-9:
                        fill = a_rem
                    elif abs(p - a_px) < 1e-9:
                        if s > a_q:
                            fill = min(a_rem, s - a_q); a_q = 0.0
                        else:
                            a_q -= s
                    fill = min(fill, cap + inv)
                    if fill > 0 and nf < n_fill_max:
                        f_side[nf] = -1; f_px[nf] = a_px; f_q[nf] = fill; f_k[nf] = k; nf += 1
                        a_rem -= fill; inv -= fill
            j += 1
        if pb_t >= 0 and pb_t <= t:
            b_px = pb_px; b_q = pb_q; b_rem = size; pb_t = -1.0
        if pa_t >= 0 and pa_t <= t:
            a_px = pa_px; a_q = pa_q; a_rem = size; pa_t = -1.0
        # 2) policy decision at second k
        if np.isnan(bid[k]) or np.isnan(ask[k]):
            continue
        tb = np.nan
        if want_b[k] and inv < cap:
            tb = round((bid[k] - 0.01 * off_b[k]) * 100) / 100
        ta = np.nan
        if want_a[k] and inv > -cap:
            ta = round((ask[k] + 0.01 * off_a[k]) * 100) / 100
        # bid: re-quote if target differs from live (or live order exhausted); skip if a change is already pending
        cur_b = pb_px if pb_t >= 0 else b_px
        exhausted_b = (not np.isnan(b_px)) and b_rem <= 0 and pb_t < 0
        if (np.isnan(tb) != np.isnan(cur_b)) or (not np.isnan(tb) and abs(tb - cur_b) > 1e-9) or exhausted_b:
            pb_t = t + lat; pb_px = tb; pb_q = q_b[k]
        cur_a = pa_px if pa_t >= 0 else a_px
        exhausted_a = (not np.isnan(a_px)) and a_rem <= 0 and pa_t < 0
        if (np.isnan(ta) != np.isnan(cur_a)) or (not np.isnan(ta) and abs(ta - cur_a) > 1e-9) or exhausted_a:
            pa_t = t + lat; pa_px = ta; pa_q = q_a[k]
    # markouts
    mko = np.zeros(nf); pnl = np.zeros(nf)
    for i in range(nf):
        kk = min(f_k[i] + mk_h, T - 1)
        m = mid[kk]
        if np.isnan(m): m = mid[f_k[i]]
        mko[i] = f_side[i] * (m - f_px[i]) * f_q[i]
        pnl[i] = f_side[i] * (outcome - f_px[i]) * f_q[i]
    return f_side[:nf], f_px[:nf], f_q[:nf], f_k[:nf], mko, pnl


def simulate(mk, trades, want_b, want_a, off_b=None, off_a=None, lat=0.5, queue=2000.0, size=100.0,
             cap=500.0, mk_h=60, q_b=None, q_a=None, dt=1.0):
    """mk: panel rows for one market (sorted by k). trades: dict with t (sec since open), p, s, y arrays."""
    T = len(mk)
    off_b = np.zeros(T, np.int64) if off_b is None else off_b.astype(np.int64)
    off_a = np.zeros(T, np.int64) if off_a is None else off_a.astype(np.int64)
    return run_market(trades["t"], trades["p"], trades["s"], trades["y"],
                      mk.bid.to_numpy(float), mk.ask.to_numpy(float), mk.mid.to_numpy(float),
                      want_b.astype(np.bool_), want_a.astype(np.bool_), off_b, off_a,
                      float(lat), np.full(T, float(queue)) if q_b is None else q_b.astype(float),
                      np.full(T, float(queue)) if q_a is None else q_a.astype(float), float(size), float(cap), float(mk.yes.iloc[0]), int(round(mk_h / dt)), float(dt))


def sticky_offsets(best, n, side, active=None):
    """Offsets (ticks behind the best price) for a maker that keeps its resting order instead of chasing the best.

    A plain joiner re-quotes whenever the best price moves, so it always re-enters at the back of the queue. The
    sticky maker leaves its order where it is while that price is 0..n ticks behind the best, so when the best
    comes back the order still has the queue position it earned. It re-joins the best only if its price would be
    more than n ticks behind, or better than the best (the proxy moved through it), or after `active` was False.
    best: best bid (side=+1) or best ask (side=-1) per step. Returns an int array for simulate(off_b= / off_a=).
    """
    c = np.round(np.asarray(best, float) * 100)
    off = np.zeros(len(c), np.int64); cur = np.nan
    for k in range(len(c)):
        if np.isnan(c[k]) or (active is not None and not active[k]):
            cur = np.nan; continue
        d = side * (c[k] - cur)  # ticks our resting price is behind the best
        if np.isnan(cur) or d < 0 or d > n:
            cur = c[k]; d = 0
        off[k] = int(d)
    return off
