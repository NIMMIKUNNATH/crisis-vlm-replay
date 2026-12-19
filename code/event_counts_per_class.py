"""Replay analyses (CrisisMMD image + text, main suite, ten seeds):
(a) events whose 0-6 h and 6-24 h macro-F1 reach rho x reference on the same posts, rho in 0.90/0.95/1.00;
(b) per-class precision, recall and F1 over the first week, posts pooled over events, mean over seeds."""
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support as prfs
from metrics import load_suite, mf1
from replay import load
df, _, _, vlm = load("mmd"); L, PR = vlm["mm"]["label"], vlm["mm"]["probs"]
NAMES = ["not humanitarian", "infrastructure", "affected/injured/dead", "missing/found", "rescue/volunteer/donation", "caution", "other relevant"]
rows, pc = [], {}
for (ev, seed), r in load_suite("mmd", "main").items():
    y, hrs, idx = r["y"], r["hours"], r["idx"]; cl = sorted(np.unique(df.y.values[df.event.values == ev]).tolist())
    ref = r["ref"]["mm"].astype(np.float32).argmax(-1); P = r["runs"]["full|mm"]["P"].astype(np.float32); d = P.max(-1) < .7
    S = {"past_only": r["runs"]["past_only|mm"]["P"].astype(np.float32).argmax(-1), "vlm_only": L[idx],
         "human_only": r["runs"]["human_only|mm"]["P"].astype(np.float32).argmax(-1), "full": P.argmax(-1),
         "route_ensemble": np.where(d, (.5 * P + .5 * PR[idx]).argmax(-1), P.argmax(-1)), "reference": ref}
    for nm, p in S.items():
        o = dict(event=ev, seed=seed, run=nm)
        for lo, hi in ((0, 6), (6, 24), (0, 24)):
            m = (hrs >= lo) & (hrs < hi); o[f"F{lo}_{hi}"] = mf1(y[m], p[m], cl); o[f"R{lo}_{hi}"] = mf1(y[m], ref[m], cl)
        rows.append(o)
        pc.setdefault((nm, seed), [[], []]); pc[(nm, seed)][0].append(y); pc[(nm, seed)][1].append(p)
R = pd.DataFrame(rows); e = R.groupby(["run", "event"]).mean(numeric_only=True)
print("events reaching rho x reference (of 7):")
for blk in ("0_6", "6_24", "0_24"):
    for rho in (.90, .95, 1.0):
        print(f"  {blk} rho {rho:.2f}:", (e[f"F{blk}"] >= rho * e[f"R{blk}"]).groupby("run").sum().to_dict())
print("\nper-event 0-6 h macro-F1 (mean of seeds):"); print(e["F0_6"].unstack(0).round(1).to_string())
print("\nper-event 0-6 h reference:"); print(e["R0_6"].unstack(0)["full"].round(1).to_string())
print("\nper-class first week, P / R / F1 (posts pooled over events, mean of 10 seeds), support:")
out = {}
for (nm, seed), (ys, ps) in pc.items():
    yy, pp = np.concatenate(ys), np.concatenate(ps); p_, r_, f_, s_ = prfs(yy, pp, labels=list(range(7)), zero_division=0)
    out.setdefault(nm, []).append(np.stack([p_, r_, f_, s_]))
for nm, v in out.items():
    m = np.mean(v, 0) * np.array([[100], [100], [100], [1]])
    print(nm); [print(f"   {NAMES[k]:26s} P {m[0,k]:5.1f} R {m[1,k]:5.1f} F {m[2,k]:5.1f} n {m[3,k]:.0f}") for k in range(7) if m[3, k] > 0]
