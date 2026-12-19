"""Early-block, critical-class and cost analyses from the saved replay predictions (CrisisMMD, image + text, main suite, ten seeds):
(1) early blocks: macro-F1 and critical recall in 0-6 h and 6-24 h, and events whose 0-6 h score reaches 95% of the reference
    on the same posts; (5) critical set with and without rescue/donation (class 4), critical precision and false alarms per hour;
(6) VLM calls on arrival, in the background and in total, for the default and the deferred-only framework."""
import numpy as np, pandas as pd
from metrics import load_suite, mf1, CRIT
from replay import load
df, _, _, vlm = load("mmd"); L, PR = vlm["mm"]["label"], vlm["mm"]["probs"]
CR4 = tuple(CRIT) + (4,)
def crit(y, p, m, cs):
    t = m & np.isin(y, cs); pp = m & np.isin(p, cs)
    return 100 * (t & np.isin(p, cs)).sum() / max(1, t.sum()), 100 * (pp & np.isin(y, cs)).sum() / max(1, pp.sum()), (pp & ~np.isin(y, cs)).sum()
rows = []
for (ev, seed), r in load_suite("mmd", "main").items():
    y, hrs, idx = r["y"], r["hours"], r["idx"]; cl = sorted(np.unique(df.y.values[df.event.values == ev]).tolist())
    ref = r["ref"]["mm"].astype(np.float32).argmax(-1); full = r["runs"]["full|mm"]; P = full["P"].astype(np.float32); d = P.max(-1) < .7
    S = {"past_only": r["runs"]["past_only|mm"]["P"].astype(np.float32).argmax(-1), "vlm_only": L[idx], "human_only": r["runs"]["human_only|mm"]["P"].astype(np.float32).argmax(-1),
         "full": P.argmax(-1), "route_ensemble": np.where(d, (.5 * P + .5 * PR[idx]).argmax(-1), P.argmax(-1)), "route_replace": np.where(d, L[idx], P.argmax(-1)), "reference": ref}
    for nm, p in S.items():
        o = dict(event=ev, seed=seed, run=nm)
        for lo, hi in ((0, 6), (6, 24), (0, 168)):
            m = (hrs >= lo) & (hrs < hi); o[f"F{lo}_{hi}"] = mf1(y[m], p[m], cl); o[f"Fref{lo}_{hi}"] = mf1(y[m], ref[m], cl); o[f"n{lo}_{hi}"] = m.sum()
            for tag, cs in (("", CRIT), ("4", CR4)):
                o[f"rec{tag}{lo}_{hi}"], o[f"prec{tag}{lo}_{hi}"], fa = crit(y, p, m, cs); o[f"fa{tag}{lo}_{hi}"] = fa / (hi - lo)
        rows.append(o)
    rows[-1]  # cost of the default framework (VLM labels every post at the end of the hour)
    rows.append(dict(event=ev, seed=seed, run="cost_default", imm=100 * d.mean(), bg=100 * (full["vlm_called"] & ~d).mean(), tot=100 * (full["vlm_called"] | d).mean()))
for (ev, seed), r in load_suite("mmd", "cost").items():
    for nm, run in r["runs"].items():
        if "tau=0.7" in nm: dd = run["deferred"]; rows.append(dict(event=ev, seed=seed, run="cost_deferred_only", imm=100 * dd.mean(), bg=100 * (run["vlm_called"] & ~dd).mean(), tot=100 * (run["vlm_called"] | dd).mean()))
R = pd.DataFrame(rows); R.to_csv("../results/early_blocks_and_cost.csv", index=False)
g = R.groupby(["run", "event"]).mean(numeric_only=True).groupby("run").mean()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(g[["F0_6", "Fref0_6", "F6_24", "F0_168", "rec0_6", "rec0_168", "prec0_168", "fa0_168", "rec40_168", "prec40_168", "fa40_168", "rec40_6"]].round(1))
print(g.loc[["cost_default", "cost_deferred_only"], ["imm", "bg", "tot"]].round(1))
e = R[R.run.isin(["past_only", "human_only", "full", "route_ensemble", "vlm_only"])].groupby(["run", "event"]).mean(numeric_only=True)
print("events with 0-6 h F >= 95% of reference on the same posts:", (e.F0_6 >= .95 * e.Fref0_6).groupby("run").sum().to_dict())
print("posts in 0-6 h per event:", R[R.run == "full"].groupby("event").n0_6.first().to_dict())
