"""CrisisMMD, unseen events: does the second opinion help once the text model is fine-tuned? First week, ten student seeds, one text seed.
Threshold .7 and equal averaging fixed in advance (as in the replay). Paired bootstrap over posts and events."""
import glob, json, numpy as np
from replay import load
from metrics import load_suite, mcp_rate
from bootstrap import f1
df, _, _, a = load("mmd", "q8"); V = {"q8": a["mm"]["probs"], "q3": load("mmd", "q3")[3]["mm"]["probs"]}; y = df.y.values; M = load_suite("mmd", "main"); NB = 400; R, B, Y = {}, {}, []
rng = np.random.default_rng(0); evs = []
for f in range(7):
    try: z = np.load(f"../results/ft_mmd_unseen_f{f}.npz")
    except FileNotFoundError: print("missing fold", f); continue
    T = np.zeros((len(df), 7), np.float32); T[z["idx"]] = z["P"]; e = df.event.values[z["idx"][0]]; evs.append(e); c = sorted(set(y[df.event.values == e])); i = M[e, 0]["idx"]; yy = y[i]; D = {}
    for s in range(10):
        r = M[e, s]["runs"]; pa, hu = [r[k + "|mm"]["P"].astype(np.float32) for k in ("past_only", "human_only")]
        for n, P in (("frozen+checks (old ours)", hu), ("text", T[i]), ("text+student", (T[i] + pa) / 2), ("text+student+checks", (T[i] + hu) / 2)):
            D.setdefault(n, []).append(P.argmax(-1)); u = P.max(-1) < .7
            for t, Q in V.items(): D.setdefault(f"{n} +{t}", []).append(np.where(u, (P + Q[i]).argmax(-1), P.argmax(-1)))
            if n == "text+student+checks": D.setdefault("asked", []).append(u.mean())
    for t, Q in V.items(): D["VLM " + t] = [Q[i].argmax(-1)]
    D["frozen in-event reference"] = [M[e, s]["ref"]["mm"].argmax(-1) for s in range(10)]; asked = 100 * np.mean(D.pop("asked")); R.setdefault("asked", []).append(asked)
    js = [rng.integers(0, len(yy), len(yy)) for _ in range(NB)]
    for n, ps in D.items():
        R.setdefault(n, []).append([np.mean([f1(yy, p, c) for p in ps]), np.mean([100 * (p == yy).mean() for p in ps]), np.mean([mcp_rate(yy, p, M[e, 0]["hours"], 168)[0] for p in ps])])
        B.setdefault(n, []).append([np.mean([f1(yy[j], p[j], c) for p in ps[:3]]) for j in js])
n_ = len(evs); dr = rng.integers(0, n_, (NB, n_)); print(n_, "events; VLM asked % ", np.round(np.mean(R.pop("asked")), 1)); R = {k: np.array(v) for k, v in R.items()}; B = {k: np.array(v) for k, v in B.items()}
for n, v in R.items(): print(f"{n:30s} F1 {v[:,0].mean():.1f} acc {v[:,1].mean():.1f} missed {v[:,2].mean():.1f} | per event", v[:, 0].round(1))
out = {k: v.tolist() for k, v in R.items()}; out["events"] = evs; out["diff"] = {}
for x, w in [(m + " +" + t, m) for m in ("text", "text+student", "text+student+checks") for t in V] + [("text+student+checks +" + t, o) for t in V for o in ("frozen+checks (old ours) +" + t, "text+student +" + t, "VLM " + t, "text", "frozen in-event reference")]:
    d = R[x][:, 0] - R[w][:, 0]; q = B[x] - B[w]; tw = [q[dr[b], b].mean() for b in range(NB)]; p, g = np.percentile(q.mean(0), [2.5, 97.5]), np.percentile(tw, [2.5, 97.5])
    print(f"{x}  -  {w}: {d.mean():+.2f} wins {(d>0).sum()}/{n_} posts {p.round(2)} events too {g.round(2)}"); out["diff"][x + " - " + w] = [d.mean(), int((d > 0).sum()), *p, *g]
json.dump(out, open("../results/ft_mmd_unseen_eval.json", "w"), indent=1)
