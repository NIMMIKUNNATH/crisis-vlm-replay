"""Accuracy at equal VLM budget: stacking, averaging and the rule over a range of thresholds (nested, 3 seeds)."""
import sys, numpy as np
exec(open("rq5_common.py").read().split("for t in sys.argv")[0])
for t in ("q8", "q3"):
    Q = load("mmd", t)[3]["mm"]["probs"].astype(np.float32); out = {}
    for tau in (.4, .5, .6, .7, .8, .9, .95):
        R = {}
        for e in range(E):
            Pp = PAST[e]; up = Pp.max(-1) < tau; past = [o for o in range(E) if o != e]; j = np.concatenate([I[o][up[I[o]]] for o in past]); i = I[e]
            fs = {m: METHODS[m](Pp[j], Q[j], y[j], ev[j]) for m in ("rule", "stacking", "rule_stack")}
            for P in SEEDS:
                ui = P[i].max(-1) < tau
                for m, f in fs.items(): r, k = f(P[i], Q[i], ui); R.setdefault(m, []).append([f1(y[i], r, C[e]), 100 * k.mean()])
                r = np.where(ui, (P[i] + Q[i]).argmax(-1), P[i].argmax(-1)); R.setdefault("average", []).append([f1(y[i], r, C[e]), 100 * ui.mean()])
        print(t, tau, "  ".join(f"{m} {np.mean(v,0)[0]:.1f}@{np.mean(v,0)[1]:.1f}%" for m, v in R.items()), flush=True)
