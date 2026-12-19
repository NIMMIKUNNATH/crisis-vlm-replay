"""Bootstrap of the frozen trust rule (cost 1) against other ways of using the VLM. Interval 1 resamples posts within events, interval 2 also events.
Usage: rq5_bootstrap.py [vlm tags]"""
import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from replay import load
from trust_rule import fit_rule
rng = np.random.default_rng(0); NB = 1000; TAGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["q8", "q3"]
def f1b(y, r, w, c):  # weighted macro-F1 for all bootstrap weights at once; w = posts x draws
    out = 0
    for k in c: tp = w[(y == k) & (r == k)].sum(0); d = w[y == k].sum(0) + w[r == k].sum(0); out = out + np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)
    return 100 * out / len(c)
for ds, md, pat, nf in (("mmd", "mm", "ft_mmd_unseen_f{}", 7), ("hum", "text", "ft_hum_unseen_f{}", 5)):
    df = load(ds, "q8")[0]; P = np.zeros((len(df), 7), np.float32); y = df.y.values; ev = df.event.values; h = df.hour.values; evs = sorted(set(ev)); I = {e: np.where((ev == e) & (h < 168))[0] for e in evs}
    for f in range(nf): z = np.load(f"../results/{pat.format(f)}.npz"); P[z["idx"]] = z["P"]
    u = P.max(-1) < .7; p = P.argmax(-1)
    for t in TAGS:
        Q = load(ds, t)[3][md]["probs"]; q = Q.argmax(-1); X = np.concatenate([np.log(P + 1e-3), np.log(Q + 1e-2)], 1); F = {}
        for e in evs:
            i = I[e]; j = np.concatenate([I[o][u[I[o]]] for o in evs if o != e]); ui = u[i]; a, b = p[i], q[i]; S, A = fit_rule(p[j], q[j], y[j], ev[j], 1)
            N = np.ones((7, 7, 7)) * .05; np.add.at(N, (p[j], q[j], y[j]), 1)
            R = {"ours": np.where(ui & A[a] & S[a, b], b, a), "never ask": a, "average": np.where(ui, (P[i] + Q[i]).argmax(-1), a), "BKS": np.where(ui, N.argmax(-1)[a, b], a), "stacking": np.where(ui, LogisticRegression(max_iter=300, C=.1).fit(X[j], y[j]).predict(X[i]), a)}
            w = np.concatenate([np.ones((len(i), 1)), rng.multinomial(len(i), np.full(len(i), 1 / len(i)), NB).T], 1)
            for n, r in R.items(): F.setdefault(n, []).append(f1b(y[i], r, w, sorted(set(y[ev == e]))))
        k = rng.integers(0, len(evs), (len(evs), NB))
        for n in list(F)[1:]:
            d = np.array(F["ours"]) - np.array(F[n]); m = d.mean(0); g = np.take_along_axis(d[:, 1:], k, 0).mean(0); q1, q2 = np.percentile(m[1:], [2.5, 97.5]), np.percentile(g, [2.5, 97.5])
            print(f"{ds} {t} ours - {n:10s} {m[0]:+.2f} posts [{q1[0]:.2f}, {q1[1]:.2f}] events too [{q2[0]:.2f}, {q2[1]:.2f}] better in {(d[:,0]>1e-9).sum()}/{len(evs)}", flush=True)
