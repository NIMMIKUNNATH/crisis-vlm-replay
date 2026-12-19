"""Nested RQ5 on CrisisMMD. Everything learned from past events (trust rule, BKS, confusion matrix, stacking, threshold)
uses small-model predictions on those events from models that never saw the test event (ft_mmd_nest_e{e}_o{o}).
Test-event predictions: 3 seeds (ft_mmd_unseen_f, _s1xx_f, _s2xx_f). Threshold: 0.7 fixed, and chosen per test event by
leave-one-past-event-out on the past events only. Bootstrap as rq5_bootstrap.py, seed-averaged differences."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from replay import load
from metrics import mcp_rate
from trust_rule import fit_rule
rng = np.random.default_rng(0); NB = 1000; TAUS = (.5, .6, .7, .8, .9)
def f1b(y, r, w, c):
    out = 0
    for k in c: tp = w[(y == k) & (r == k)].sum(0); d = w[y == k].sum(0) + w[r == k].sum(0); out = out + np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)
    return 100 * out / len(c)
df = load("mmd", "q8")[0]; n = len(df); y = df.y.values; ev = df.event.values; h = df.hour.values; evs = sorted(set(ev)); E = len(evs)
I = {k: np.where((ev == evs[k]) & (h < 168))[0] for k in range(E)}; C = {k: sorted(set(y[ev == evs[k]])) for k in range(E)}
def fill(names):
    P = np.zeros((n, 7), np.float32)
    for f, nm in names: z = np.load(f"../results/{nm}.npz"); P[z["idx"]] = z["P"]
    return P
SEEDS = [fill([(f, f"ft_mmd_unseen_f{f}") for f in range(E)])] + [fill([(f, f"ft_mmd_unseen_s{100*s+f}_f{f}") for f in range(E)]) for s in (1, 2)]
PAST = {e: fill([(o, f"ft_mmd_nest_e{e}_o{o}") for o in range(E) if o != e]) for e in range(E)}
def rule_pred(pp, qq, yy, ee, pt, qt, ut, cost=1):
    s, A = fit_rule(pp, qq, yy, ee, cost); k = ut & A[pt]; return np.where(k & s[pt, qt], qt, pt), k
for t in ("q8", "q3"):
    Q = load("mmd", t)[3]["mm"]["probs"]; q = Q.argmax(-1); res = {}; Fb = {}; taus = []
    for e in range(E):
        Pp = PAST[e]; pp = Pp.argmax(-1); past = [o for o in range(E) if o != e]
        # threshold from past events only: rule learned on 5 past events, scored on the 6th
        sc = []
        for tau in TAUS:
            up = Pp.max(-1) < tau; v = []
            for o in past:
                j = np.concatenate([I[x][up[I[x]]] for x in past if x != o]); i = I[o]
                r, _ = rule_pred(pp[j], q[j], y[j], ev[j], pp[i], q[i], up[i]); v.append(f1b(y[i], r, np.ones((len(i), 1)), C[o])[0])
            sc.append(np.mean(v))
        tb = TAUS[int(np.argmax(sc))]; taus.append(tb)
        i = I[e]; w = np.concatenate([np.ones((len(i), 1)), rng.multinomial(len(i), np.full(len(i), 1 / len(i)), NB).T], 1)
        fe = {}
        for si, P in enumerate(SEEDS):
            p = P.argmax(-1); a, b = p[i], q[i]; S = {}
            for tau, tag in ((.7, ""), (tb, " past-tau")):
                up = Pp.max(-1) < tau; j = np.concatenate([I[o][up[I[o]]] for o in past]); ui = P[i].max(-1) < tau
                S["rule" + tag] = rule_pred(pp[j], q[j], y[j], ev[j], a, b, ui)
                if tag: continue
                S["rule crit x3"] = rule_pred(pp[j], q[j], y[j], ev[j], a, b, ui, 3)
                S["never"] = (a, 0 * ui); S["vlm"] = (b, 0 * ui + 1); S["average"] = (np.where(ui, (P[i] + Q[i]).argmax(-1), a), ui)
                N = np.ones((7, 7, 7)) * .05; np.add.at(N, (pp[j], q[j], y[j]), 1); S["BKS"] = (np.where(ui, N.argmax(-1)[a, b], a), ui)
                K = np.ones((7, 7)); np.add.at(K, (y[j], q[j]), 1); K /= K.sum(1, keepdims=True); S["confusion"] = (np.where(ui, (P[i] * K[:, b].T).argmax(-1), a), ui)
                X = np.concatenate([np.log(Pp + 1e-3), np.log(Q + 1e-2)], 1); Xt = np.concatenate([np.log(P[i] + 1e-3), np.log(Q[i] + 1e-2)], 1)
                S["stacking"] = (np.where(ui, LogisticRegression(max_iter=300, C=.1).fit(X[j], y[j]).predict(Xt), a), ui)
            for nm, (r, k) in S.items():
                res.setdefault(nm, []).append((e, si, f1b(y[i], r, np.ones((len(i), 1)), C[e])[0], mcp_rate(y[i], r, h[i], 168)[0], 100 * k.mean()))
                fe.setdefault(nm, []).append(f1b(y[i], r, w, C[e]))
        for nm, v in fe.items(): Fb.setdefault(nm, []).append(np.mean(v, 0))
    print(f"\n== {t}  past-chosen tau per event: {taus}")
    for nm, v in res.items():
        v = np.array(v); per_seed = [v[v[:, 1] == s][:, 2:].mean(0) for s in range(3)]; m = np.mean(per_seed, 0); sd = np.std([x[0] for x in per_seed])
        print(f"{nm:16s} F168 {m[0]:.1f} (seed sd {sd:.1f}, seeds {' '.join('%.1f' % x[0] for x in per_seed)})  MCP {m[1]:.1f}  sent {m[2]:.1f}")
    k = rng.integers(0, E, (E, NB))
    for ours in ("rule", "rule past-tau"):
        for nm in ("never", "average", "BKS", "confusion", "stacking"):
            d = np.array(Fb[ours]) - np.array(Fb[nm]); m = d.mean(0); g = np.take_along_axis(d[:, 1:], k, 0).mean(0); q1, q2 = np.percentile(m[1:], [2.5, 97.5]), np.percentile(g, [2.5, 97.5])
            print(f"{ours} - {nm:10s} {m[0]:+.2f} posts [{q1[0]:.2f}, {q1[1]:.2f}] events too [{q2[0]:.2f}, {q2[1]:.2f}] better in {(d[:,0]>1e-9).sum()}/{E}", flush=True)
