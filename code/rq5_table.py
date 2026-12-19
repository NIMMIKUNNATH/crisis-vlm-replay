"""Numbers of the paper table on the fine-tuned small model: F over 6, 24 and 168 h, missed critical posts (first week), share sent to the VLM."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from replay import load
from metrics import mcp_rate
from bootstrap import f1
from trust_rule import fit_rule
for ds, md, pat, nf in (("mmd", "mm", "ft_mmd_unseen_f{}", 7), ("hum", "text", "ft_hum_unseen_f{}", 5)):
    df = load(ds, "q8")[0]; P = np.zeros((len(df), 7), np.float32); y = df.y.values; ev = df.event.values; h = df.hour.values; evs = sorted(set(ev)); I = {e: np.where((ev == e) & (h < 168))[0] for e in evs}
    for f in range(nf): z = np.load(f"../results/{pat.format(f)}.npz"); P[z["idx"]] = z["P"]
    u = P.max(-1) < .7; p = P.argmax(-1)
    for t in ("q8", "q3"):
        Q = load(ds, t)[3][md]["probs"]; q = Q.argmax(-1); X = np.concatenate([np.log(P + 1e-3), np.log(Q + 1e-2)], 1); R = {}
        for e in evs:
            i = I[e]; j = np.concatenate([I[o][u[I[o]]] for o in evs if o != e]); ui = u[i]; a, b = p[i], q[i]; N = np.ones((7, 7, 7)) * .05; np.add.at(N, (p[j], q[j], y[j]), 1); c = sorted(set(y[ev == e]))
            K = np.ones((7, 7)); np.add.at(K, (y[j], q[j]), 1); K /= K.sum(1, keepdims=True)
            S = {"never": (a, 0 * ui), "vlm": (b, 0 * ui + 1), "average": (np.where(ui, (P[i] + Q[i]).argmax(-1), a), ui), "BKS": (np.where(ui, N.argmax(-1)[a, b], a), ui), "confusion": (np.where(ui, (P[i] * K[:, b].T).argmax(-1), a), ui),
                 "stacking": (np.where(ui, LogisticRegression(max_iter=300, C=.1).fit(X[j], y[j]).predict(X[i]), a), ui)}
            for cost in (1, 3): s, A = fit_rule(p[j], q[j], y[j], ev[j], cost); k = ui & A[a]; S[f"rule{cost}"] = (np.where(k & s[a, b], b, a), k)
            for n, (r, k) in S.items(): R.setdefault(n, []).append([f1(y[i][h[i] < H], r[h[i] < H], c) for H in (6, 24, 168)] + [mcp_rate(y[i], r, h[i], 168)[0], 100 * np.mean(k)])
        for n, r in R.items(): print(ds, t, "%-10s F6 %.1f F24 %.1f F168 %.1f MCP %.1f asked %.1f" % (n, *np.nanmean(r, 0)))
