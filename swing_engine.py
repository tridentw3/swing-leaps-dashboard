"""Swing-LEAPS engine: ground-truth pivots, indicator ensemble, per-stock tuning,
anchored walk-forward validation, option economics and suitability scoring.

Not investment advice.
"""
import math
import numpy as np
import pandas as pd

SCORE_START = pd.Timestamp("2023-01-01")
FOLDS = [
    dict(name="2025", fit_end="2024-12-31", test_start="2025-01-01", test_end="2025-12-31"),
    dict(name="2026", fit_end="2025-12-31", test_start="2026-01-01", test_end=None),
]
P_GRID = [0.05, 0.10, 0.20]
T_GRID = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20]
W_GRID = [1.0, 1.5, 2.0, 3.0, 5.0]  # weekly-vote weight (daily votes weigh 1)
CD_GRID = [10, 20]  # same-side cooldown (trading days)
DEFAULT = (0.10, 8, 2.0, 10)
MIN_LOWS_FIT = 3  # ground truth must contain >=3 lows inside the Fold-1 tuning window
TOL_DAYS, TOL_PX = 10, 0.06
BETA = {"low": 0.5, "high": 2.0}
CAPTURE, CONTRACT, RFR, IV_MULT = 0.60, 100, 0.04, 1.1
TRAIL_GAIN = 0.15
DAILY = ["rsi", "wr", "stoch", "pctb", "cci", "z50", "roc"]
WEEKLY = ["wrsi", "wstoch", "wmacd", "wwr", "wpctb", "wcci", "wz", "wroc"]
SIDE_COLS = {"low": DAILY + ["dd"], "high": DAILY + ["ext"]}  # structure cue: drawdown / extension (126d)
SIDE_WK = {"low": WEEKLY + ["wdd"], "high": WEEKLY + ["wext"]}  # + 52-week drawdown / extension
LABELS = {
    "dd": "Drawdown from 126d high", "ext": "Extension above 126d low",
    "rsi": "RSI(14)", "wr": "Williams %R(14)", "stoch": "Stoch %K(14,3)", "pctb": "Bollinger %B(20,2)",
    "cci": "CCI(20)", "z50": "50-DMA z-score", "roc": "ROC(10)",
    "wrsi": "Weekly RSI(14)", "wstoch": "Weekly Stoch(14,3)", "wmacd": "Weekly MACD hist",
    "wwr": "Weekly Williams %R(14)", "wpctb": "Weekly Bollinger %B(20,2)", "wcci": "Weekly CCI(20)",
    "wz": "Weekly 10-wk z-score", "wroc": "Weekly ROC(4)",
    "wdd": "Drawdown from 52-wk high", "wext": "Extension above 52-wk low",
}


# ----------------------------------------------------------------- indicators
def _rsi(c, n=14):
    d = c.diff()
    ru = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rd = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    r = 100 - 100 / (1 + ru / rd.replace(0, np.nan))
    return r.where(~((rd == 0) & ru.notna()), 100.0)


def _stoch(h, l, c, n=14, s=3):
    hh, ll = h.rolling(n).max(), l.rolling(n).min()
    raw = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    return raw, raw.rolling(s).mean()


def compute_indicators(df):
    c, h, l = df["Close"], df["High"], df["Low"]
    ind = pd.DataFrame(index=df.index)
    ind["rsi"] = _rsi(c)
    raw, k = _stoch(h, l, c)
    ind["wr"] = raw - 100
    ind["stoch"] = k
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    ind["pctb"] = (c - (ma - 2 * sd)) / (4 * sd).replace(0, np.nan)
    tp = (h + l + c) / 3
    md = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    ind["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * md).replace(0, np.nan)
    ind["z50"] = (c - c.rolling(50).mean()) / c.rolling(50).std().replace(0, np.nan)
    ind["roc"] = c / c.shift(10) - 1
    ind["dd"] = c / c.rolling(126, min_periods=60).max() - 1
    ind["ext"] = c / c.rolling(126, min_periods=60).min() - 1

    w = df.resample("W-FRI").agg({"High": "max", "Low": "min", "Close": "last"}).dropna()
    wi = pd.DataFrame(index=w.index)
    wi["wrsi"] = _rsi(w["Close"])
    wi["wstoch"] = _stoch(w["High"], w["Low"], w["Close"])[1]
    macd = w["Close"].ewm(span=12, adjust=False).mean() - w["Close"].ewm(span=26, adjust=False).mean()
    wi["wmacd"] = (macd - macd.ewm(span=9, adjust=False).mean()) / w["Close"]
    wi["wwr"] = _stoch(w["High"], w["Low"], w["Close"])[0] - 100
    wma, wsd = w["Close"].rolling(20).mean(), w["Close"].rolling(20).std()
    wi["wpctb"] = (w["Close"] - (wma - 2 * wsd)) / (4 * wsd).replace(0, np.nan)
    wtp = (w["High"] + w["Low"] + w["Close"]) / 3
    wmd = wtp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    wi["wcci"] = (wtp - wtp.rolling(20).mean()) / (0.015 * wmd).replace(0, np.nan)
    wi["wz"] = (w["Close"] - w["Close"].rolling(10).mean()) / w["Close"].rolling(10).std().replace(0, np.nan)
    wi["wroc"] = w["Close"] / w["Close"].shift(4) - 1
    wi["wdd"] = w["Close"] / w["Close"].rolling(52, min_periods=26).max() - 1
    wi["wext"] = w["Close"] / w["Close"].rolling(52, min_periods=26).min() - 1
    # a weekly bar only becomes usable the day after it closes (no look-ahead)
    wi.index = wi.index + pd.Timedelta(days=1)
    wd = wi.reindex(wi.index.union(df.index)).ffill().reindex(df.index)
    ind = pd.concat([ind, wd], axis=1)

    aux = pd.DataFrame(index=df.index)
    for n in (10, 20, 50, 200):
        aux[f"sma{n}"] = c.rolling(n).mean()
    return ind, aux


# ----------------------------------------------------------------- ground truth
def min_swing(close):
    rng = (close.rolling(60).max() / close.rolling(60).min() - 1).dropna()
    return float(np.clip(0.70 * rng.median(), 0.10, 0.35))


SWING_LADDER = [0.35, 0.30, 0.25, 0.20, 0.175, 0.15, 0.125, 0.10, 0.08]


def pick_swing(sclose, close, a, fit1):
    """Per-stock min swing: start from clamp(0.70 x median 60d range, 10%, 35%) and step down
    until the Fold-1 tuning window (2023-24) holds >= MIN_LOWS_FIT confirmed lows."""
    cap = min_swing(sclose)
    for x in [cap] + [v for v in SWING_LADDER if v < cap]:
        piv, _ = zigzag(close[:fit1 + 1], x)
        if sum(1 for i, k in piv if k == "L" and i >= a) >= MIN_LOWS_FIT:
            return x, cap
    return SWING_LADDER[-1], cap


def zigzag(c, x):
    """Confirmed pivots [(idx, 'L'|'H')] plus the pending (unconfirmed) extreme."""
    piv, trend, hi, lo = [], 0, 0, 0
    for i in range(1, len(c)):
        if trend == 0:
            if c[i] > c[hi]:
                hi = i
            if c[i] < c[lo]:
                lo = i
            if c[i] >= c[lo] * (1 + x) and lo < i:
                piv.append((lo, "L")); trend, hi = 1, i
            elif c[i] <= c[hi] * (1 - x) and hi < i:
                piv.append((hi, "H")); trend, lo = -1, i
        elif trend == 1:
            if c[i] > c[hi]:
                hi = i
            elif c[i] <= c[hi] * (1 - x):
                piv.append((hi, "H")); trend, lo = -1, i
        else:
            if c[i] < c[lo]:
                lo = i
            elif c[i] >= c[lo] * (1 + x):
                piv.append((lo, "L")); trend, hi = 1, i
    pending = (hi, "H") if trend == 1 else ((lo, "L") if trend == -1 else None)
    return piv, pending


# ----------------------------------------------------------------- detector
def build_votes(ind, fit_end):
    """Thresholds are percentiles of each indicator over data up to fit_end only."""
    hist = ind.loc[:fit_end]
    out = {"low": {}, "high": {}}
    for p in P_GRID:
        lv = ind <= hist.quantile(p)
        hv = ind >= hist.quantile(1 - p)
        for side, v in (("low", lv), ("high", hv)):
            out[side][p] = (v[SIDE_COLS[side]].sum(axis=1).values.astype(float),
                            v[SIDE_WK[side]].sum(axis=1).values.astype(float))
    return out


def thresholds(ind, fit_end, p, side):
    hist = ind.loc[:fit_end]
    q = (lambda k: float(hist[k].quantile(p))) if side == "low" else (lambda k: float(hist[k].quantile(1 - p)))
    return {k: q(k) for k in SIDE_COLS[side] + SIDE_WK[side]}


def gen_signals(score, T, cooldown):
    """Fire on the day the ensemble score first reaches T (no turn confirmation: the
    signal is meant to appear while the low is forming), then respect the cooldown."""
    out, last = [], -10 ** 9
    for i in np.flatnonzero(score >= T):
        if i - last >= cooldown:
            out.append(int(i)); last = i
    return out


def score_series(votes, side, params):
    p, T, w, cd = params
    d, wk = votes[side][p]
    return d + w * wk


def signals_for(votes, side, params):
    return gen_signals(score_series(votes, side, params), params[1], params[3])


def fbeta(prec, rec, beta):
    if not prec or not rec:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * prec * rec / (b2 * prec + rec)


def score_side(sig, side, piv, close, a, b, horizon):
    """Score signals against confirmed pivots inside window [a, b]."""
    t = "L" if side == "low" else "H"
    pv = [(i, close[i]) for i, k in piv if k == t and a <= i <= b]
    used, labels, tp_lags = set(), [], []
    for i in sig:
        if not (a <= i <= b):
            continue
        if i > horizon:
            labels.append(dict(i=i, label="PEND", pivot=None)); continue
        best = None
        for k, (pi, pp) in enumerate(pv):
            if k in used:
                continue
            if abs(i - pi) <= TOL_DAYS and abs(close[i] / pp - 1) <= TOL_PX:
                if best is None or abs(i - pi) < best[0]:
                    best = (abs(i - pi), k)
        if best:
            used.add(best[1]); labels.append(dict(i=i, label="TP", pivot=pv[best[1]][0]))
            tp_lags.append(i - pv[best[1]][0])
        else:
            labels.append(dict(i=i, label="FP", pivot=None))
    tp = sum(1 for x in labels if x["label"] == "TP")
    fp = sum(1 for x in labels if x["label"] == "FP")
    npv = len(pv)
    fn = npv - tp
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / npv if npv else None
    neg_days = max(1, (b - a + 1) - npv * (2 * TOL_DAYS + 1))
    scored = [x for x in labels if x["label"] in ("TP", "FP")]
    exc = []
    for x in scored:
        seg = close[x["i"] + 1: x["i"] + 41]
        if len(seg):
            exc.append(seg.min() / close[x["i"]] - 1 if side == "low" else seg.max() / close[x["i"]] - 1)
    return dict(
        tp=tp, fp=fp, fn=fn, pending=sum(1 for x in labels if x["label"] == "PEND"), n_pivots=npv,
        precision=prec, recall=rec, fpr=fp / neg_days, fbeta=fbeta(prec, rec, BETA[side]),
        lag=float(np.mean(tp_lags)) if tp_lags else None,
        exc_mean=float(np.mean(exc)) if exc else None,
        exc_worst=(float(np.min(exc)) if side == "low" else float(np.max(exc))) if exc else None,
    ), labels


SMOOTH = True


def tune_side(side, votes, piv, close, a, b, horizon):
    """Grid search maximising F-beta. With SMOOTH the objective is averaged over neighbouring
    (p, T, w) cells so a lucky isolated spike on ~10 pivots does not win (robustness)."""
    shp = (len(P_GRID), len(T_GRID), len(W_GRID), len(CD_GRID))
    F = np.zeros(shp)
    for ip, p in enumerate(P_GRID):
        for iw, w in enumerate(W_GRID):
            for ic, cd in enumerate(CD_GRID):
                for it, T in enumerate(T_GRID):
                    sig = signals_for(votes, side, (p, T, w, cd))
                    m, _ = score_side(sig, side, piv, close, a, b, horizon)
                    F[ip, it, iw, ic] = m["fbeta"]
    G = F
    if SMOOTH:
        pad = np.pad(F, ((1, 1), (1, 1), (1, 1), (0, 0)), mode="edge")
        G = np.zeros(shp)
        for dp in range(3):
            for dt in range(3):
                for dw in range(3):
                    G += pad[dp:dp + shp[0], dt:dt + shp[1], dw:dw + shp[2], :]
        G = G / 27.0
        G = 0.5 * G + 0.5 * F  # keep the cell's own score in the mix
    if G.max() <= 1e-12:
        return DEFAULT, 0.0
    # ties -> stricter threshold (higher T), then lower percentile cut
    best = None
    for ip in range(shp[0]):
        for it in range(shp[1] - 1, -1, -1):
            for iw in range(shp[2]):
                for ic in range(shp[3]):
                    if best is None or G[ip, it, iw, ic] > best[0] + 1e-12:
                        best = (G[ip, it, iw, ic], ip, it, iw, ic)
    _, ip, it, iw, ic = best
    return (P_GRID[ip], T_GRID[it], W_GRID[iw], CD_GRID[ic]), float(F[ip, it, iw, ic])


def bs_call(S, K, T, r, sigma):
    if sigma <= 0:
        return max(S - K * math.exp(-r * T), 0)
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return S * N(d1) - K * math.exp(-r * T) * N(d2)


def premium(S, realized_vol):
    return bs_call(S, S, 2.0, RFR, IV_MULT * realized_vol) * CONTRACT


def option_gain(entry, exit_, prem):
    return max(-prem, CAPTURE * (exit_ - entry) * CONTRACT)


def simulate(dates, close, sma20, lows, highs, start, end, vol):
    lows, highs = set(lows), set(highs)
    pos, trades = None, []

    def close_trade(i, reason, open_=False):
        e = pos["i"]
        prem = premium(close[e], vol[e])
        g = option_gain(close[e], close[i], prem)
        trades.append(dict(entry=str(dates[e].date()), entry_px=round(float(close[e]), 2),
                           exit=str(dates[i].date()), exit_px=round(float(close[i]), 2), reason=reason,
                           ret=float(close[i] / close[e] - 1), premium=round(prem, 0), gain=round(g, 0),
                           roi=float(g / prem) if prem else 0.0, days=int(i - e), open=open_))

    for i in range(start, end + 1):
        if pos is None:
            if i in lows:
                pos = dict(i=i, peak=close[i])
            continue
        pos["peak"] = max(pos["peak"], close[i])
        reason = None
        if i in highs:
            reason = "HIGH signal"
        elif pos["peak"] >= close[pos["i"]] * (1 + TRAIL_GAIN) and close[i] < sma20[i]:
            reason = "trailing stop"
        if reason:
            close_trade(i, reason); pos = None
    if pos is not None:
        close_trade(end, "open", True)
    return trades


def trade_stats(trades, years):
    if not trades:
        return dict(n=0, win=None, avg_ret=None, avg_roi=None, roi_per_year=None)
    closed = [t for t in trades]
    return dict(n=len(closed), win=float(np.mean([t["gain"] > 0 for t in closed])),
                avg_ret=float(np.mean([t["ret"] for t in closed])),
                avg_roi=float(np.mean([t["roi"] for t in closed])),
                roi_per_year=float(np.sum([t["roi"] for t in closed]) / years) if years else None)


# ----------------------------------------------------------------- suitability
def suitability(m):
    comp, reasons, strengths = {}, [], []

    def add(key, label, val, mx, bad_txt, good_txt):
        comp[key] = dict(label=label, pts=round(val, 1), max=mx)
        if val < 0.5 * mx:
            reasons.append(bad_txt)
        elif val >= 0.8 * mx:
            strengths.append(good_txt)

    spy = m["swings_per_year"]
    add("swings", "Swings / yr", min(1, spy / 2) * 15, 15, f"only {spy:.1f} swings/yr", f"{spy:.1f} swings/yr")
    roi = m["roi_per_swing"]
    add("roi", "ROI per swing vs premium", float(np.clip(roi / 0.6, 0, 1)) * 25, 25,
        f"avg swing too small vs LEAP premium (ROI/swing {roi * 100:.0f}%)", f"ROI/swing {roi * 100:.0f}%")
    cv = m["swing_cv"]
    add("regular", "Swing-size regularity", float(np.clip(1 - cv, 0, 1)) * 10, 10,
        f"irregular swing sizes (CV {cv:.2f})", "regular swing sizes")
    pr = m["oos_buy_precision"]
    add("precision", "OOS buy precision", float(np.clip((pr or 0) / 0.65, 0, 1)) * 20, 20,
        "OOS buy precision " + ("n/a (no signals)" if pr is None else f"{pr:.2f}"), f"OOS buy precision {pr:.2f}" if pr is not None else "")
    tr = m["oos_trade_roi"]
    add("trades", "OOS realised trade ROI", float(np.clip((tr or 0) / 0.3, 0, 1)) * 15, 15,
        "OOS realised trades " + ("n/a" if tr is None else f"avg ROI {tr * 100:.0f}%"), f"OOS trades avg ROI {tr * 100:.0f}%" if tr is not None else "")
    ae = m["buy_exc_mean"]
    add("adverse", "Drawdown after buy", float(np.clip(1 - abs(ae or 0) / 0.15, 0, 1)) * 5, 5,
        f"avg further drop after buy {ae * 100:.0f}%" if ae is not None else "no adverse-excursion data", "shallow drawdown after buy")
    t200 = m["pct_above_200"]
    add("trend", "Time above 200-DMA", float(np.clip((t200 - 0.4) / 0.3, 0, 1)) * 10, 10,
        f"below 200-DMA {100 - t200 * 100:.0f}% of the time (downtrend risk)", f"above 200-DMA {t200 * 100:.0f}% of the time")
    score = sum(c["pts"] for c in comp.values())
    verdict = "Good" if score >= 70 else ("Watch" if score >= 50 else "Risky")
    return dict(score=round(score, 1), verdict=verdict, reasons=reasons, strengths=[s for s in strengths if s], components=comp)


# ----------------------------------------------------------------- analysis
def _pos_le(dates, ts):
    return int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(ts)), side="right") - 1)


def _round(x, n=4):
    return None if x is None or (isinstance(x, float) and (math.isnan(x))) else round(float(x), n)


def _clean(d):
    return {k: (_round(v) if isinstance(v, float) else v) for k, v in d.items()}


def analyze(ticker, df, asof=None):
    df = df.dropna(subset=["Close"]).copy()
    if asof is not None:
        df = df.loc[:asof]
    dates = df.index
    close = df["Close"].values.astype(float)
    n = len(df)
    ind, aux = compute_indicators(df)
    sma20 = aux["sma20"].values
    logret = np.log(df["Close"]).diff()
    vol = (logret.rolling(252, min_periods=120).std() * math.sqrt(252)).bfill().values

    a = int(np.searchsorted(dates.values, np.datetime64(SCORE_START)))
    last = n - 1
    fit1 = _pos_le(dates, FOLDS[0]["fit_end"])
    x, x_cap = pick_swing(df["Close"], close, a, fit1)
    piv, pending = zigzag(close, x)
    horizon = (piv[-1][0] + TOL_DAYS) if piv else -1
    years = (dates[last] - SCORE_START).days / 365.25

    # --- fold tuning + OOS signals
    folds, oos_sig = [], {"low": [], "high": []}
    wf_sig = {"low": [], "high": []}  # walk-forward view (training years use fold-1 params)
    for fi, f in enumerate(FOLDS):
        fit_b = _pos_le(dates, f["fit_end"])
        ts = _pos_le(dates, f["test_start"]) + 1
        te = _pos_le(dates, f["test_end"]) if f["test_end"] else last
        votes = build_votes(ind, f["fit_end"])
        piv_f, _pf = zigzag(close[:fit_b + 1], x)  # causal labels: only data up to fit_end
        hor_f = (piv_f[-1][0] + TOL_DAYS) if piv_f else -1
        params = {}
        for side in ("low", "high"):
            params[side], fit_f = tune_side(side, votes, piv_f, close, a, fit_b, hor_f)
            sig = signals_for(votes, side, params[side])
            oos_sig[side] += [i for i in sig if ts <= i <= te]
            wf_sig[side] += [i for i in sig if ts <= i <= te]
            if fi == 0:
                wf_sig[side] += [i for i in sig if a <= i < ts]
        folds.append(dict(name=f["name"], fit_end=f["fit_end"], test_start=str(dates[ts].date()),
                          params={s: dict(p=params[s][0], T=params[s][1], w=params[s][2], cd=params[s][3]) for s in params}))

    # --- final (live) params: tuned on everything up to the last bar
    votes_f = build_votes(ind, str(dates[last].date()))
    live, live_sig = {}, {}
    for side in ("low", "high"):
        live[side], _ = tune_side(side, votes_f, piv, close, a, last, horizon)
        live_sig[side] = signals_for(votes_f, side, live[side])

    # --- metrics
    def mets(sigs, win):
        out, lab = {}, {}
        for side in ("low", "high"):
            m, l = score_side(sigs[side], side, piv, close, win[0], win[1], horizon)
            out[side], lab[side] = _clean(m), l
        return out, lab

    o25 = (_pos_le(dates, "2025-01-01") + 1, _pos_le(dates, "2025-12-31"))
    o26 = (_pos_le(dates, "2026-01-01") + 1, last)
    metrics, labels = {}, {}
    metrics["IS"], labels["IS"] = mets(live_sig, (a, last))
    metrics["OOS2025"], _ = mets(oos_sig, o25)
    metrics["OOS2026"], _ = mets(oos_sig, o26)
    metrics["OOS"], labels["OOS"] = mets(oos_sig, (o25[0], last))
    metrics["WF"], labels["WF"] = mets(wf_sig, (a, last))

    # --- ground-truth swings & economics
    swings = []
    pv = [(i, k) for i, k in piv if i >= a]
    for j in range(len(pv) - 1):
        (i1, k1), (i2, k2) = pv[j], pv[j + 1]
        if k1 == "L" and k2 == "H":
            prem = premium(close[i1], vol[i1])
            g = CAPTURE * (close[i2] - close[i1]) * CONTRACT
            swings.append(dict(low_d=str(dates[i1].date()), low_px=round(close[i1], 2), high_d=str(dates[i2].date()),
                               high_px=round(close[i2], 2), delta=round(close[i2] - close[i1], 2),
                               pct=float(close[i2] / close[i1] - 1), premium=round(prem, 0), gain=round(g, 0),
                               roi=float(g / prem), days=int(i2 - i1)))
    amp = np.array([s["pct"] for s in swings]) if swings else np.array([])
    rois = np.array([s["roi"] for s in swings]) if swings else np.array([])
    prem_now = premium(close[last], vol[last])
    econ = dict(
        n_swings=len(swings), swings_per_year=len(swings) / years if years else 0.0,
        avg_delta=float(np.mean([s["delta"] for s in swings])) if swings else 0.0,
        avg_pct=float(amp.mean()) if len(amp) else 0.0,
        swing_cv=float(amp.std() / amp.mean()) if len(amp) > 1 and amp.mean() else 1.0,
        roi_per_swing=float(rois.mean()) if len(rois) else 0.0,
        annual_roi=float(sum(s["gain"] for s in swings) / (np.mean([s["premium"] for s in swings]) * years)) if swings and years else 0.0,
        worst_swing_pct=float(amp.min()) if len(amp) else 0.0,
        premium_now=round(prem_now, 0), premium_pct=float(prem_now / CONTRACT / close[last]),
        vol=float(vol[last]), min_swing=x, min_swing_cap=x_cap,
        expected_gain_now=round(CAPTURE * (np.mean([s["delta"] for s in swings]) if swings else 0) * CONTRACT, 0),
    )

    # --- realised (detector) trades
    trades = {}
    yrs_is = years
    trades["IS"] = simulate(dates, close, sma20, live_sig["low"], live_sig["high"], a, last, vol)
    trades["OOS"] = simulate(dates, close, sma20, oos_sig["low"], oos_sig["high"], o25[0], last, vol)
    yrs_oos = (dates[last] - dates[o25[0]]).days / 365.25
    tstats = dict(IS=trade_stats(trades["IS"], yrs_is), OOS=trade_stats(trades["OOS"], yrs_oos))

    # --- suitability
    oos_low = metrics["OOS"]["low"]
    is_low = metrics["IS"]["low"]
    sm = dict(
        swings_per_year=econ["swings_per_year"], roi_per_swing=econ["roi_per_swing"], swing_cv=econ["swing_cv"],
        oos_buy_precision=oos_low["precision"], oos_trade_roi=tstats["OOS"]["avg_roi"],
        buy_exc_mean=oos_low["exc_mean"] if oos_low["exc_mean"] is not None else is_low["exc_mean"],
        pct_above_200=float(np.nanmean((close[a:] > aux["sma200"].values[a:])[~np.isnan(aux["sma200"].values[a:])])),
    )
    suit = suitability(sm)
    overfit = bool(is_low["precision"] is not None and oos_low["precision"] is not None
                   and oos_low["tp"] + oos_low["fp"] >= 3 and is_low["precision"] - oos_low["precision"] >= 0.25)

    # --- today
    def days_since(sig):
        return int(last - sig[-1]) if sig else None

    ds_low, ds_high = days_since(live_sig["low"]), days_since(live_sig["high"])
    last_closed = [t for t in trades["IS"] if not t["open"]]
    stop_recent = bool(last_closed and last_closed[-1]["reason"] == "trailing stop" and last - dates.get_loc(pd.Timestamp(last_closed[-1]["exit"])) <= 5)
    status = "HOLD"
    if ds_low is not None and ds_low <= 5 and (ds_high is None or ds_high > ds_low):
        status = "BUY"
    elif (ds_high is not None and ds_high <= 5) or stop_recent:
        status = "SELL"
    open_pos = next((t for t in trades["IS"] if t["open"]), None)
    sl = score_series(votes_f, "low", live["low"])
    sh = score_series(votes_f, "high", live["high"])
    today = dict(
        asof=str(dates[last].date()), close=round(close[last], 2), status=status,
        low_signal_d=str(dates[live_sig["low"][-1]].date()) if live_sig["low"] else None, low_days=ds_low,
        high_signal_d=str(dates[live_sig["high"][-1]].date()) if live_sig["high"] else None, high_days=ds_high,
        low_score=float(sl[last]), high_score=float(sh[last]),
        low_T=live["low"][1], high_T=live["high"][1],
        stop_hit=stop_recent, open_position=open_pos,
        rsi=_round(float(ind["rsi"].iloc[-1]), 1), pct_from_50=_round(float(close[last] / aux["sma50"].iloc[-1] - 1)),
        dd_from_high=_round(float(close[last] / close[max(0, last - 252):].max() - 1)),
    )

    def lab_out(lab):
        out = []
        for side in ("low", "high"):
            for x_ in lab[side]:
                out.append(dict(d=str(dates[x_["i"]].date()), px=round(close[x_["i"]], 2), side=side,
                                label=x_["label"], pivot_d=str(dates[x_["pivot"]].date()) if x_["pivot"] is not None else None))
        return sorted(out, key=lambda z: z["d"])

    fe = str(dates[last].date())
    thr = thresholds(ind, fe, live["low"][0], "low")
    thr_h = thresholds(ind, fe, live["high"][0], "high")
    ind_now = {}
    for k in dict.fromkeys(SIDE_COLS["low"] + SIDE_COLS["high"] + SIDE_WK["low"] + SIDE_WK["high"]):
        ind_now[k] = dict(name=LABELS[k], value=_round(float(ind[k].iloc[-1]), 3),
                          low_thr=_round(thr.get(k), 3) if k in thr else None,
                          high_thr=_round(thr_h.get(k), 3) if k in thr_h else None)

    ch0 = max(0, a - 60)
    chart = dict(d=[str(d.date()) for d in dates[ch0:]], c=[round(v, 2) for v in close[ch0:]],
                 s50=[_round(v, 2) for v in aux["sma50"].values[ch0:]],
                 s200=[_round(v, 2) for v in aux["sma200"].values[ch0:]])
    return dict(
        ticker=ticker, asof=today["asof"], score_start=str(SCORE_START.date()),
        min_swing=x, pivots=[dict(d=str(dates[i].date()), px=round(close[i], 2), t=k) for i, k in piv if i >= a - 60],
        pending=dict(d=str(dates[pending[0]].date()), px=round(close[pending[0]], 2), t=pending[1]) if pending else None,
        swings=swings, econ=_clean(econ), folds=folds,
        live_params={s: dict(p=live[s][0], T=live[s][1], w=live[s][2], cd=live[s][3]) for s in live},
        metrics=metrics, trades_stats=tstats, trades=dict(IS=trades["IS"][-12:], OOS=trades["OOS"]),
        signals=dict(WF=lab_out(labels["WF"]), IS=lab_out(labels["IS"])),
        suit=suit, overfit=overfit, today=today, indicators=ind_now, chart=chart,
    )
