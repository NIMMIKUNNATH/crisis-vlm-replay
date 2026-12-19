"""verified labels that arrive 6 or 24 hours late (CrisisMMD image + text, seeds 0-2), against no delay
(main suite, same seeds). Macro-F1 in 0-6 h, 0-24 h and the first week, and share of critical posts missed."""
import numpy as np
from metrics import load_suite, mf1, CRIT
from replay import load
df, _, _, vlm = load("mmd"); PR = vlm["mm"]["probs"]
def crit_miss(y, p): t = np.isin(y, CRIT); return 100 * (t & ~np.isin(p, CRIT)).sum() / max(1, t.sum())
main, dl = load_suite("mmd", "main"), load_suite("mmd", "delay"); R = {}
for (ev, seed), r in dl.items():
    m0 = main[(ev, seed)]; y, hrs, idx = r["y"], r["hours"], r["idx"]; cl = sorted(np.unique(df.y.values[df.event.values == ev]).tolist())
    runs = {f"{s}|d=0": m0["runs"][f"{s}|mm"] for s in ("human_only", "vlm_random", "full")}
    runs.update({f"{s}|d={d}": r["runs"][f"{s}|mm|delay={d}"] for s in ("human_only", "vlm_random", "full") for d in (6, 24)})
    for nm, run in runs.items():
        P = run["P"].astype(np.float32); preds = {nm: P.argmax(-1)}
        if nm.startswith("full"): dfr = P.max(-1) < .7; preds["routing|" + nm.split("|")[1]] = np.where(dfr, (.5 * P + .5 * PR[idx]).argmax(-1), P.argmax(-1))
        for k, p in preds.items():
            R.setdefault(k, {}).setdefault(ev, []).append([mf1(y[hrs < 6], p[hrs < 6], cl), mf1(y[hrs < 24], p[hrs < 24], cl), mf1(y, p, cl), crit_miss(y, p)])
print(f"events {len(set(e for e, _ in dl))}, runs {len(dl)}")
print("system|delay        F0-6  F0-24  F0-168  critical missed")
for k in sorted(R):
    v = np.array([np.mean(x, 0) for x in R[k].values()]).mean(0); print(f"{k:22s} {v[0]:5.1f} {v[1]:6.1f} {v[2]:7.1f} {v[3]:8.1f}")
for s in ("human_only", "full", "routing"):
    for d in (6, 24):
        a = np.array([np.mean(R[f"{s}|d={d}"][e], 0)[2] - np.mean(R[f"{s}|d=0"][e], 0)[2] for e in R[f"{s}|d=0"]])
        print(f"{s} d={d} - d=0 first week: {a.mean():+.2f} (events lower: {(a < 0).sum()}/{len(a)})")
for d in (0, 6, 24):
    a = np.array([np.mean(R[f"routing|d={d}"][e], 0)[2] - np.mean(R[f"human_only|d={d}"][e], 0)[2] for e in R["routing|d=0"]])
    print(f"routing - human_only at d={d}: {a.mean():+.2f} (better in {(a > 0).sum()}/{len(a)})")
