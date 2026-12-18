"""Nightly scan: universe -> prices -> per-stock analysis -> data/*.json for the static site."""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

import swing_engine as E

SRC = "https://raw.githubusercontent.com/tridentw3/oversold-dashboard/main/data/portfolios.json"
PORTS = [
    ("tipranks", "TipRanks Buy", "TipRanks Buy portfolio"),
    ("ai", "AI stock ranker", "AI stock ranker"),
    ("biotech", "Commercial biotech", "Commercial biotech"),
    ("indices", "Market indices", "Market indices"),
]
START = "2020-12-01"
YF = {"SPX": "^GSPC", "NDX": "^NDX", "COMP": "^IXIC", "DJI": "^DJI"}  # membership symbol -> Yahoo symbol
MIN_HISTORY_BARS = 650  # ~2.6y: below this the percentile thresholds / warm-up are unreliable
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_universe():
    j = json.load(urllib.request.urlopen(SRC, timeout=60))
    mem = j["membership"]
    ids = [p[0] for p in PORTS]
    uni = {}
    for t, ps in mem.items():
        keep = [p for p in ps if p in ids]
        if keep:
            uni[t] = keep
    return uni


def download(tickers):
    frames = {}
    for i in range(0, len(tickers), 40):
        chunk = [YF.get(t, t) for t in tickers[i:i + 40]]
        for attempt in range(3):
            try:
                d = yf.download(chunk, start=START, auto_adjust=True, progress=False, group_by="ticker", threads=True)
                break
            except Exception as e:  # noqa: BLE001
                print("download retry", attempt, e, file=sys.stderr)
                time.sleep(3)
        else:
            continue
        for t in chunk:
            try:
                x = d[t] if len(chunk) > 1 else d
                if isinstance(x.columns, pd.MultiIndex):
                    x.columns = x.columns.get_level_values(0)
                x = x.dropna(subset=["Close"])
                if len(x):
                    frames[{v: k for k, v in YF.items()}.get(t, t)] = x
            except Exception:  # noqa: BLE001
                pass
    return frames


MKEYS = ("IS", "OOS2025", "OOS2026", "OOS")


def compact_metrics(m):
    keys = ("tp", "fp", "fn", "n_pivots", "precision", "recall", "fpr", "fbeta", "lag", "exc_mean", "exc_worst")
    return {k: {s: {q: m[k][s].get(q) for q in keys} for s in ("low", "high")} for k in MKEYS}


def aggregate(rows):
    """Simple and swing-weighted (weights = ground-truth pivots) averages plus pooled counts."""
    out = {"n": len(rows)}
    for k in MKEYS:
        out[k] = {}
        for s in ("low", "high"):
            res = {}
            for q in ("precision", "recall", "fpr", "fbeta"):
                vals = [(r["m"][k][s][q], r["m"][k][s]["n_pivots"] or 0) for r in rows if r["m"][k][s][q] is not None]
                res[q] = float(np.mean([v for v, _ in vals])) if vals else None
                wsum = sum(w for _, w in vals)
                res[q + "_w"] = float(sum(v * w for v, w in vals) / wsum) if wsum else None
            tp = sum(r["m"][k][s]["tp"] or 0 for r in rows)
            fp = sum(r["m"][k][s]["fp"] or 0 for r in rows)
            fn = sum(r["m"][k][s]["fn"] or 0 for r in rows)
            res.update(tp=tp, fp=fp, fn=fn,
                       precision_pooled=tp / (tp + fp) if tp + fp else None,
                       recall_pooled=tp / (tp + fn) if tp + fn else None)
            out[k][s] = res
    rr = [r for r in rows if r["swing"]["roi_per_swing"] is not None]
    out["avg_roi_per_swing"] = float(np.mean([r["swing"]["roi_per_swing"] for r in rr])) if rr else None
    out["avg_annual_roi"] = float(np.mean([r["swing"]["annual_roi"] for r in rr])) if rr else None
    oo = [r["oos_trade"]["avg_roi"] for r in rows if r["oos_trade"]["avg_roi"] is not None]
    out["avg_oos_trade_roi"] = float(np.mean(oo)) if oo else None
    out["verdicts"] = {v: sum(1 for r in rows if r["suit"]["verdict"] == v) for v in ("Good", "Watch", "Risky")}
    out["status"] = {v: sum(1 for r in rows if r["today"]["status"] == v) for v in ("BUY", "SELL", "HOLD")}
    out["avg_suit"] = float(np.mean([r["suit"]["score"] for r in rows])) if rows else None
    return out


def main():
    os.makedirs(os.path.join(OUT, "s"), exist_ok=True)
    uni = load_universe()
    tickers = sorted(uni)
    print(len(tickers), "tickers")
    frames = download(tickers)
    rows, skipped = [], {}
    for t in tickers:
        df = frames.get(t)
        if df is None:
            skipped[t] = "no price data"
            continue
        if len(df) < MIN_HISTORY_BARS:
            skipped[t] = f"only {len(df)} daily bars (< {MIN_HISTORY_BARS}); insufficient history"
            continue
        try:
            r = E.analyze(t, df)
        except Exception as e:  # noqa: BLE001
            skipped[t] = f"analysis error: {e}"
            continue
        r["portfolios"] = uni[t]
        with open(os.path.join(OUT, "s", t.replace("^", "_") + ".json"), "w") as f:
            json.dump(r, f, separators=(",", ":"), allow_nan=False, default=float)
        td = r["today"]
        rows.append(dict(
            t=t, f=t.replace("^", "_"), ports=uni[t], asof=r["asof"], close=td["close"],
            today={k: td[k] for k in ("status", "low_days", "high_days", "low_signal_d", "high_signal_d",
                                       "low_score", "high_score", "low_T", "high_T", "stop_hit", "rsi", "pct_from_50", "dd_from_high")},
            open_position=td.get("open_position"),
            suit=dict(score=r["suit"]["score"], verdict=r["suit"]["verdict"], reasons=r["suit"]["reasons"],
                      strengths=r["suit"]["strengths"]),
            swing=dict(n=r["econ"]["n_swings"], per_year=r["econ"]["swings_per_year"], avg_pct=r["econ"]["avg_pct"],
                       avg_delta=r["econ"]["avg_delta"], roi_per_swing=r["econ"]["roi_per_swing"],
                       annual_roi=r["econ"]["annual_roi"], worst_pct=r["econ"]["worst_swing_pct"],
                       premium_now=r["econ"]["premium_now"], premium_pct=r["econ"]["premium_pct"],
                       expected_gain=r["econ"]["expected_gain_now"], min_swing=r["econ"]["min_swing"]),
            oos_trade=r["trades_stats"]["OOS"], is_trade=r["trades_stats"]["IS"],
            m=compact_metrics(r["metrics"]), overfit=r["overfit"], params=r["live_params"],
        ))
        print(f"{t:8s} {r['suit']['verdict']:6s} {r['suit']['score']:5.1f} {td['status']}")

    ports = []
    if len(rows) < 0.7 * len(tickers):
        raise SystemExit(f"only {len(rows)}/{len(tickers)} tickers analysed; refusing to publish partial data")
    for pid, short, full in PORTS:
        sub = [r for r in rows if pid in r["ports"]]
        ports.append(dict(id=pid, name=full, short=short, tickers=[r["t"] for r in sub], agg=aggregate(sub)))
    allagg = aggregate(rows)
    asof = max((r["asof"] for r in rows), default=None)
    summary = dict(
        generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), asof=asof,
        score_start=str(E.SCORE_START.date()), folds=E.FOLDS, rows=rows, portfolios=ports, all=allagg,
        skipped=skipped, constants=dict(tol_days=E.TOL_DAYS, tol_px=E.TOL_PX, capture=E.CAPTURE, iv_mult=E.IV_MULT,
                                        rfr=E.RFR, trail_gain=E.TRAIL_GAIN, beta=E.BETA),
    )
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, separators=(",", ":"), allow_nan=False, default=float)
    print("done:", len(rows), "analysed,", len(skipped), "skipped", skipped)


if __name__ == "__main__":
    main()
