"""Second opinion on a fine-tuned text model, unseen events (all posts of each held-out event). Threshold .7, equal averaging, fixed in advance."""
import numpy as np, json
from replay import load
from bootstrap import f1
df, _, _, v8 = load("hum", "q8"); v3 = load("hum", "q3")[3]; V = {"q8": v8["text"]["probs"], "q3": v3["text"]["probs"]}
P = np.zeros((len(df), 7), np.float32); seen = np.zeros(len(df), bool)
for f in range(5): z = np.load(f"../results/ft_hum_unseen_f{f}.npz"); P[z["idx"]] = z["P"]; seen[z["idx"]] = True
assert seen.all(); y = df.y.values; ev = df.event.values; evs = sorted(set(ev)); wk = df.hour.values < 168; rng = np.random.default_rng(0); out = {}
u = P.max(-1) < .7; S = {"fine-tuned": P.argmax(-1)}
for t, Q in V.items(): S["VLM " + t] = Q.argmax(-1); S["+opinion " + t] = np.where(u, (P + Q).argmax(-1), P.argmax(-1)); S["+replace " + t] = np.where(u, Q.argmax(-1), P.argmax(-1))
for nm, m in (("first week", wk), ("all posts", np.ones(len(df), bool))):
    I = [np.where((ev == e) & m)[0] for e in evs]; C = [sorted(set(y[ev == e])) for e in evs]; pt = {n: np.array([[f1(y[i], p[i], c), 100 * (y[i] == p[i]).mean()] for i, c in zip(I, C)]) for n, p in S.items()}
    print("==", nm, "deferred % by event mean", round(100 * np.mean([u[i].mean() for i in I]), 1))
    B = {n: np.zeros((19, 500)) for n in S}
    for k, (i, c) in enumerate(zip(I, C)):
        for b in range(500):
            j = rng.choice(i, len(i))
            for n in S: B[n][k, b] = f1(y[j], S[n][j], c)
    dr = rng.integers(0, 19, (500, 19))
    for n in S:
        d = pt[n][:, 0] - pt["fine-tuned"][:, 0]; x = B[n] - B["fine-tuned"]; tw = [x[dr[b], b].mean() for b in range(500)]
        print(f"{n:14s} F1 {pt[n][:,0].mean():.2f} acc {pt[n][:,1].mean():.2f} gain {d.mean():+.2f} wins {(d>0).sum()}/19 posts", np.percentile(x.mean(0), [2.5, 97.5]).round(2), "events too", np.percentile(tw, [2.5, 97.5]).round(2)); out[nm + "|" + n] = [float(pt[n][:, 0].mean()), float(pt[n][:, 1].mean()), float(d.mean())]
json.dump(out, open("../results/ft_hum_unseen_eval.json", "w"), indent=1)
