"""META milestone: ground truth + detector on one ticker, printed for review."""
import sys
import json
import yfinance as yf
import swing_engine as E

tk = sys.argv[1] if len(sys.argv) > 1 else "META"
df = yf.download(tk, start="2020-12-01", auto_adjust=True, progress=False)
df.columns = df.columns.get_level_values(0)
r = E.analyze(tk, df)
json.dump(r, open(f"data/_{tk}_milestone.json", "w"))

print(f"\n=== {tk}  asof {r['asof']}  min-swing X = {r['min_swing']*100:.1f}% ===")
print("\nGROUND-TRUTH PIVOTS (confirmed ZigZag, scored window):")
for p in r["pivots"]:
    if p["d"] >= r["score_start"]:
        print(f"  {p['t']}  {p['d']}  {p['px']:>8.2f}")
if r["pending"]:
    print(f"  (pending, unconfirmed) {r['pending']['t']} {r['pending']['d']} {r['pending']['px']}")
print("\nSWINGS (low -> next high):")
for s in r["swings"]:
    print(f"  {s['low_d']} {s['low_px']:>7.2f} -> {s['high_d']} {s['high_px']:>7.2f}  d$={s['delta']:>7.2f} ({s['pct']*100:4.0f}%)  "
          f"prem=${s['premium']:,.0f}  gain=${s['gain']:,.0f}  ROI={s['roi']*100:.0f}%")
e = r["econ"]
print(f"  -> {e['n_swings']} swings, avg d$={e['avg_delta']:.0f}, avg {e['avg_pct']*100:.0f}%, "
      f"ROI/swing {e['roi_per_swing']*100:.0f}%, premium now ${e['premium_now']:,.0f} ({e['premium_pct']*100:.0f}% of spot)")

print("\nFOLD PARAMS (p=percentile cut, T=vote threshold, w=weekly weight):")
for f in r["folds"]:
    print(f"  Fold test {f['name']} (fit through {f['fit_end']}): LOW {f['params']['low']}  HIGH {f['params']['high']}")
print(f"  LIVE (all data): LOW {r['live_params']['low']}  HIGH {r['live_params']['high']}")

print("\nMETRICS  (IS = final params over 4y; OOS = walk-forward)")
hdr = f"{'':8}{'side':5}{'TP':>3}{'FP':>3}{'FN':>3}{'pend':>5}{'prec':>7}{'recall':>7}{'FPR':>7}{'Fb':>6}{'lag':>6}{'exc_mean':>9}{'exc_worst':>10}"
print(hdr)
f = lambda v, p=2: "  -  " if v is None else f"{v:.{p}f}"
for k in ("IS", "OOS2025", "OOS2026", "OOS"):
    for side in ("low", "high"):
        m = r["metrics"][k][side]
        print(f"{k:8}{side:5}{m['tp']:>3}{m['fp']:>3}{m['fn']:>3}{m['pending']:>5}{f(m['precision']):>7}{f(m['recall']):>7}"
              f"{f(m['fpr'],3):>7}{f(m['fbeta']):>6}{f(m['lag'],1):>6}{f(m['exc_mean']):>9}{f(m['exc_worst']):>10}")

print("\nSIGNALS (walk-forward view: 2023-24 train / 2025 OOS fold1 / 2026 OOS fold2):")
for s in r["signals"]["WF"]:
    print(f"  {s['d']} {s['side']:4} {s['px']:>8.2f}  {s['label']:4} {('-> pivot ' + s['pivot_d']) if s['pivot_d'] else ''}")

print("\nREALISED TRADES (OOS):")
for t in r["trades"]["OOS"]:
    print(f"  {t['entry']} {t['entry_px']:>7.2f} -> {t['exit']} {t['exit_px']:>7.2f} ({t['reason']:13}) ret {t['ret']*100:5.1f}%  prem ${t['premium']:,.0f} gain ${t['gain']:,.0f} ROI {t['roi']*100:.0f}%")
print("  stats:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["trades_stats"]["OOS"].items()})

print(f"\nSUITABILITY: {r['suit']['score']} -> {r['suit']['verdict']}  overfit={r['overfit']}")
print("  reasons:", r["suit"]["reasons"])
print("  strengths:", r["suit"]["strengths"])
t = r["today"]
print(f"\nTODAY: {t['status']}  close {t['close']}  low_score {t['low_score']}/{t['low_T']}  high_score {t['high_score']}/{t['high_T']}  "
      f"last LOW {t['low_signal_d']} ({t['low_days']}d)  last HIGH {t['high_signal_d']} ({t['high_days']}d)")
