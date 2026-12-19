"""Competing methods inside the hourly replay: first 6/24/168 h macro-F1, missed critical posts, VLM calls; paired bootstrap vs ours."""
import json, os, sys
import numpy as np
from metrics import load_suite, mcp_rate
from bootstrap import f1
from replay import load
ds = sys.argv[1]; nb = 400; tag = os.environ.get("VLM_TAG", "q8"); mod = "mm" if ds == "mmd" else "text"; v = load(ds); V = v[3][mod]["probs"]; df = v[0]
M, C = load_suite(ds, "main"), load_suite(ds, "comp"); evs = sorted({e for e, _ in C}); pr, calls, Y, H, CL = {}, {}, {}, {}, {}
for e in evs:
    sd = sorted(s for x, s in C if x == e and (e, s) in M); r0 = M[e, sd[0]]; Y[e], H[e] = r0["y"].astype(int), r0["hours"]; Q = V[r0["idx"]]; CL[e] = sorted(np.unique(df.y.values[df.event.values == e]).tolist()); d, k = {}, {}
    def add(n, p, c): d.setdefault(n, []).append(p); k.setdefault(n, []).append(100 * c)
    for s in sd:
        m, c = M[e, s]["runs"], C[e, s]["runs"]; assert np.array_equal(M[e, s]["idx"], C[e, s]["idx"])
        P = m[f"human_only|{mod}"]["P"].astype(np.float32); u = P.max(-1) < .7; add("OURS: human checks + second opinion", np.where(u, (P + Q).argmax(-1), P.argmax(-1)), u.mean())
        add("human checks only", P.argmax(-1), 0); add("VLM only", Q.argmax(-1), 1)
        for n, r in c.items():
            R = r["P"].astype(np.float32)
            if n.startswith("cache_distil"):
                w = R.max(-1) < .7; add("cascade, VLM also teaches (replace)", np.where(w, Q.argmax(-1), R.argmax(-1)), w.mean()); add("cascade, VLM also teaches (average)", np.where(w, (R + Q).argmax(-1), R.argmax(-1)), w.mean())
            else: add(n, R.argmax(-1), 0)
    pr[e], calls[e] = d, k
names = [n for n in pr[evs[0]] if all(n in pr[e] for e in evs)]; O = names[0]; rng = np.random.default_rng(0); B = {n: np.zeros((len(evs), nb)) for n in names}; pt = {}
for n in names: pt[n] = np.array([[np.mean([f1(Y[e][H[e] < h], p[H[e] < h], CL[e]) for p in pr[e][n]]) for h in (6, 24, 168)] + [np.mean([mcp_rate(Y[e], p, H[e], 168)[0] for p in pr[e][n]]), np.mean(calls[e][n])] for e in evs])
for i, e in enumerate(evs):
    for b in range(nb):
        j = rng.integers(0, len(Y[e]), len(Y[e]))
        for n in names: B[n][i, b] = np.mean([f1(Y[e][j], p[j], CL[e]) for p in pr[e][n][:3]])
dr = rng.integers(0, len(evs), (nb, len(evs))); print("==", ds, tag, len(evs), "events | F1 6h 24h 168h, missed critical, VLM calls %"); out = {}
for n in names:
    x = B[O] - B[n]; tw = [x[dr[b], b].mean() for b in range(nb)]; g = pt[O][:, 2] - pt[n][:, 2]; lo, hi = np.percentile(x.mean(0), [2.5, 97.5]); l2, h2 = np.percentile(tw, [2.5, 97.5])
    print(f"{n:38s}", pt[n].mean(0).round(1), "" if n == O else f"ours {g.mean():+.2f} wins {(g>0).sum()}/{len(evs)} [{lo:+.2f},{hi:+.2f}] events too [{l2:+.2f},{h2:+.2f}]"); out[n] = dict(m=pt[n].mean(0).tolist(), d=g.mean(), w=int((g > 0).sum()), ci=[lo, hi], ci2=[l2, h2])
json.dump(out, open(os.path.join("..", "results", f"comp_{ds}_{tag}.json"), "w"), indent=1)
