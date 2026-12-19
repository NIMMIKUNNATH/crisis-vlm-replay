"""Event-consistent, cost-weighted trust rule versus known combination methods. All fitted on past events only (leave-one-event-out).
ours: for each (small class a, VLM class b) the VLM overrules if its cost-weighted net number of corrections, shrunk by n0, is positive
pooled AND positive in at least two thirds of the past events showing that pair; class a is sent to the VLM only if past gains per call > 0.
Usage: rq5_combinations.py [vlm tags]"""
import json, os, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from replay import load
from metrics import mcp_rate
from bootstrap import f1
TAGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["q8", "q3"]; CR = (1, 2, 3, 4); N0 = 20; out = {}
CR = tuple(getattr(__import__("metrics"), "CRITICAL", CR))
def fit_rule(p, q, y, ev, cost, cons=2 / 3):
    G = np.zeros((7, 7)); n = np.zeros((7, 7)); pos = np.zeros((7, 7)); tot = np.zeros((7, 7)); c = np.where(np.isin(y, CR), cost, 1.0); g = c * ((q == y).astype(float) - (p == y))
    np.add.at(G, (p, q), g); np.add.at(n, (p, q), 1)
    for e in np.unique(ev):
        m = ev == e; Ge = np.zeros((7, 7)); ne = np.zeros((7, 7)); np.add.at(Ge, (p[m], q[m]), g[m]); np.add.at(ne, (p[m], q[m]), 1); pos += Ge > 0; tot += (Ge != 0)
    S = (G / (n + N0) > 0) & (pos >= cons * np.maximum(tot, 1)) & (tot > 0); np.fill_diagonal(S, False)
    return S, (G * S).sum(1) / np.maximum(n.sum(1), 1) > 0
for ds, md, pat, nf in (("mmd", "mm", "ft_mmd_unseen_f{}", 7), ("mmd", "text", "ft_mmd_unseen_f{}", 7), ("hum", "text", "ft_hum_unseen_f{}", 5)):
    df = load(ds, "q8")[0]; P = np.zeros((len(df), 7), np.float32); y = df.y.values; ev = df.event.values; h = df.hour.values; wk = h < 168; evs = sorted(set(ev)); I = {e: np.where((ev == e) & wk)[0] for e in evs}; C = {e: sorted(set(y[ev == e])) for e in evs}
    for f in range(nf): z = np.load(f"../results/{pat.format(f)}.npz"); P[z["idx"]] = z["P"]
    u = P.max(-1) < .7; p = P.argmax(-1)
    for t in TAGS:
        v = load(ds, t)[3]
        if md not in v: continue
        Q = v[md]["probs"]; q = Q.argmax(-1); R = {}; X = np.concatenate([np.log(P + 1e-3), np.log(Q + 1e-2)], 1)
        for e in evs:
            i = I[e]; j = np.concatenate([I[o][u[I[o]]] for o in evs if o != e]); ui = u[i]; a, b = p[i], q[i]
            def add(n, r, ask): R.setdefault(n, []).append((f1(y[i], r, C[e]), mcp_rate(y[i], r, h[i], 168)[0], 100 * ask.mean(), 100 * (r == y[i]).mean()))
            add("never ask", a, ui & False); add("VLM only", b, ui | True); add("replace", np.where(ui, b, a), ui); add("average", np.where(ui, (P[i] + Q[i]).argmax(-1), a), ui)
            N = np.ones((7, 7, 7)) * .05; np.add.at(N, (p[j], q[j], y[j]), 1); add("BKS", np.where(ui, N.argmax(-1)[a, b], a), ui)
            K = np.ones((7, 7)); np.add.at(K, (y[j], q[j]), 1); K /= K.sum(1, keepdims=True); add("Kerrigan", np.where(ui, (P[i] * K[:, b].T).argmax(-1), a), ui)
            m = LogisticRegression(max_iter=300, C=.1).fit(X[j], y[j]); add("stacking", np.where(ui, m.predict(X[i]), a), ui)
            ok = LogisticRegression(max_iter=300, C=.1).fit(np.log(P[j] + 1e-3), np.sign((q[j] == y[j]).astype(int) - (p[j] == y[j]))); pr = ok.predict_proba(np.log(P[i] + 1e-3)); k = list(ok.classes_); s = ui & (pr[:, k.index(1)] > pr[:, k.index(-1)]); add("SRR style", np.where(s, b, a), s)
            T = np.zeros((7, 7)); M = np.zeros((7, 7)); np.add.at(T, (p[j], q[j]), (q[j] == y[j]).astype(float) - (p[j] == y[j])); np.add.at(M, (p[j], q[j]), 1); add("pair rule", np.where(ui & (T[a, b] > 0), b, a), ui)
            for cost in (1, 3):
                S, A = fit_rule(p[j], q[j], y[j], ev[j], cost); s = ui & A[a]; add(f"ours cost {cost}", np.where(s & S[a, b], b, a), s)
        B = np.array([r[0] for r in R["never ask"]]); print("==", ds, md, t)
        for n, r in R.items(): r = np.array(r); d = r[:, 0] - B; print("  %-12s F1 %.2f missed %.1f asked %.1f acc %.1f | %+.2f wins %d/%d worst %+.1f" % (n, *r.mean(0), d.mean(), (d > 1e-9).sum(), len(evs), d.min())); out[f"{ds}|{md}|{t}|{n}"] = r.tolist()
json.dump(out, open(f"../results/rq5_combinations_{'_'.join(TAGS)}.json", "w"))
