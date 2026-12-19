"""operating points chosen on source disasters only (CrisisMMD, RQ5, 3 seeds).
For each held-out event e, every (tau, w) of the rule and of cost-weighted stacking is scored on the other six events by
inner leave-one-past-event-out (fit on five, score on the sixth, nested small-model predictions). The recall target is the
critical recall of averaging at tau=0.7 estimated the same way. Among points whose source recall reaches the target we
take (i) the highest source macro-F1 and (ii) the fewest source calls, then report what these settings achieve on e."""
import numpy as np, itertools
from sklearn.linear_model import LogisticRegression
exec(open("rq5_common.py").read().split("# ---- methods")[0])
import trust_rule as A_
A_.CR = tuple(CRIT)
GRID = list(itertools.product((.5, .6, .7, .8, .9), (1, 2, 3, 5)))
def rec(yy, r): t = np.isin(yy, CRIT); return 100 * (t & np.isin(r, CRIT)).sum() / max(1, t.sum())
def apply(m, tau, wc, Ptr, Qtr, ytr, etr, Pte, Qte):
    """fit on uncertain training posts, return (answer, called) on test posts"""
    a = Pte.argmax(-1); ui = Pte.max(-1) < tau
    if m == "average": return np.where(ui, (Pte + Qte).argmax(-1), a), ui
    up = Ptr.max(-1) < tau
    yj = ytr[up]
    if m == "rule":
        S, A = fit_rule(Ptr.argmax(-1)[up], Qtr.argmax(-1)[up], yj, etr[up], wc); k = ui & A[a]; b = Qte.argmax(-1); return np.where(k & S[a, b], b, a), k
    c = np.where(np.isin(yj, CRIT), wc, 1.0); lr = LogisticRegression(max_iter=300, C=.1).fit(L(Ptr[up], Qtr[up]), yj, sample_weight=c)
    return np.where(ui, lr.predict(L(Pte, Qte)), a), ui
for t in ("q8", "q3"):
    Q = load("mmd", t)[3]["mm"]["probs"].astype(np.float32); out = {}
    for e in range(E):
        Pp = PAST[e]; past = [o for o in range(E) if o != e]
        src = {}  # (m, tau, w) -> mean over inner folds of [F, recall, calls]
        for m, tau, wc in [("average", .7, 1)] + [(m, tau, wc) for m in ("rule", "stacking") for tau, wc in GRID]:
            v = []
            for o in past:
                j = np.concatenate([I[x] for x in past if x != o]); i = I[o]
                r, k = apply(m, tau, wc, Pp[j], Q[j], y[j], ev[j], Pp[i], Q[i]); v.append([f1(y[i], r, C[o]), rec(y[i], r), 100 * k.mean()])
            src[(m, tau, wc)] = np.mean(v, 0)
        target = src[("average", .7, 1)][1]; j = np.concatenate([I[o] for o in past]); i = I[e]
        for m in ("rule", "stacking"):
            ok = [k for k in src if k[0] == m and src[k][1] >= target]
            if not ok: ok = [max((k for k in src if k[0] == m), key=lambda k: src[k][1])]
            for crit_name, pick in (("bestF", max(ok, key=lambda k: src[k][0])), ("fewest", min(ok, key=lambda k: src[k][2]))):
                res = []
                for P in SEEDS:
                    r, k = apply(m, pick[1], pick[2], Pp[j], Q[j], y[j], ev[j], P[i], Q[i]); res.append([f1(y[i], r, C[e]), rec(y[i], r), 100 * k.mean()])
                out.setdefault((m, crit_name), []).append((evs[e], pick[1:], target) + tuple(np.mean(res, 0)))
        res = []
        for P in SEEDS:
            r, k = apply("average", .7, 1, None, None, None, None, P[i], Q[i]); res.append([f1(y[i], r, C[e]), rec(y[i], r), 100 * k.mean()])
        out.setdefault(("average", "-"), []).append((evs[e], (.7, 1), target) + tuple(np.mean(res, 0)))
    print(f"\n== {t}")
    avg_rec = {row[0]: row[4] for row in out[("average", "-")]}
    for key, rows in out.items():
        a = np.array([r[3:] for r in rows]); hit = sum(r[4] >= avg_rec[r[0]] - 1e-9 for r in rows)
        print(f"{key[0]:9s} {key[1]:7s} F {a[:,0].mean():.1f}  recall {a[:,1].mean():.1f}  calls {a[:,2].mean():.1f}  events with recall >= averaging: {hit}/7")
        for r in rows: print(f"     {r[0]:22s} tau,w={r[1]}  src target {r[2]:.1f}  test F {r[3]:.1f} rec {r[4]:.1f} calls {r[5]:.1f}")
