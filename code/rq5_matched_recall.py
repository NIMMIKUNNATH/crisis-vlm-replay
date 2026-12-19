"""RQ5 at matched operating points (nested, 3 seeds, CrisisMMD): each method traced over the threshold tau and a weight on
critical classes (rule: cost of critical errors; stacking: class weight of critical classes; averaging: none). For each method
we report the best macro-F1 among operating points that miss at most as many critical posts as averaging at tau=0.7, and the
calls they need. Critical sets: CRIT (1,2,3) and CRIT plus rescue/donation (class 4)."""
import numpy as np, itertools
exec(open("rq5_common.py").read().split("# ---- methods")[0])
CR4 = tuple(CRIT) + (4,)
def rec(yy, r, cs): t = np.isin(yy, cs); return 100 * (t & np.isin(r, cs)).sum() / max(1, t.sum())
def run(t, crit_set):
    Q = load("mmd", t)[3]["mm"]["probs"].astype(np.float32); q = Q.argmax(-1); pts = {}
    for tau, wc in itertools.product((.5, .6, .7, .8, .9), (1, 2, 3, 5)):
        R = {}
        for e in range(E):
            Pp = PAST[e]; pp = Pp.argmax(-1); up = Pp.max(-1) < tau; past = [o for o in range(E) if o != e]; j = np.concatenate([I[o][up[I[o]]] for o in past]); i = I[e]
            yj = y[j]; c = np.where(np.isin(yj, crit_set), wc, 1.0)
            import trust_rule as A_; A_.CR = tuple(crit_set); S, A = fit_rule(pp[j], q[j], yj, ev[j], wc)
            lr = LogisticRegression(max_iter=300, C=.1).fit(L(Pp[j], Q[j]), yj, sample_weight=c)
            for P in SEEDS:
                p = P.argmax(-1); a, b = p[i], q[i]; ui = P[i].max(-1) < tau; k = ui & A[a]
                out = {"rule": (np.where(k & S[a, b], b, a), k), "stacking": (np.where(ui, lr.predict(L(P[i], Q[i])), a), ui)}
                if wc == 1: out["average"] = (np.where(ui, (P[i] + Q[i]).argmax(-1), a), ui)
                for m, (r, kk) in out.items(): R.setdefault(m, []).append([f1(y[i], r, C[e]), rec(y[i], r, crit_set), 100 * kk.mean()])
        for m, v in R.items(): pts[(m, tau, wc)] = np.mean(v, 0)
    return pts
for t in ("q8", "q3"):
    for cname, cs in (("CRIT", tuple(CRIT)), ("CRIT+rescue", CR4)):
        pts = run(t, cs); target = pts[("average", .7, 1)][1]
        print(f"\n== {t} {cname}: averaging at tau 0.7: F {pts[('average',.7,1)][0]:.1f} recall {target:.1f} calls {pts[('average',.7,1)][2]:.1f}")
        for m in ("rule", "stacking", "average"):
            ok = [(v[0], k, v) for k, v in pts.items() if k[0] == m and v[1] >= target - .05]
            allp = [(v[2], k, v) for k, v in pts.items() if k[0] == m]
            if ok:
                f, k, v = max(ok); cheap = min((v2[2], k2, v2) for _, k2, v2 in ok if v2[0] >= pts[('average', .7, 1)][0] - .05) if any(v2[0] >= pts[('average', .7, 1)][0] - .05 for _, k2, v2 in ok) else None
                print(f"  {m:8s} best F at recall>=avg: F {v[0]:.1f} recall {v[1]:.1f} calls {v[2]:.1f} (tau {k[1]}, w {k[2]})" + (f" | fewest calls with F>=avg: {cheap[2][2]:.1f}% (F {cheap[2][0]:.1f}, recall {cheap[2][1]:.1f}, tau {cheap[1][1]}, w {cheap[1][2]})" if cheap else " | none with F>=avg"))
            else: print(f"  {m:8s} no operating point reaches averaging's critical recall")
        np.save(f"../results/rq5_matched_recall_{t}_{cname}.npy", {str(k): v for k, v in pts.items()}, allow_pickle=True)
