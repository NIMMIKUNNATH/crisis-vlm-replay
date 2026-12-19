"""routing policy vs override policy at matched total-call budgets (CrisisMMD, RQ5, 3 seeds, nested).
For a budget b (share of posts sent to the VLM), every setting is chosen on the other disasters so that the share of
their posts sent to the VLM is b; the test event's labels are used only for scoring.
  conf+avg    : call if small-model confidence < tau_b, average the two models
  conf+stack  : same gate, stacking answer
  rule        : class-pair rule (its pre-call gate and its override), tau chosen so that source calls = b
  gate+stack  : the rule's pre-call gate, stacking answer on called posts
  gain+avg    : ridge regression on pre-call features (log probabilities, entropy) predicts the signed gain of averaging
                (+1 corrected, -1 spoiled, 0 otherwise); call the posts with the highest predicted gain"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
exec(open("rq5_common.py").read().split("# ---- methods")[0])
rng = np.random.default_rng(1); BUD = (15, 25, 35); TG = np.round(np.arange(.30, .991, .01), 2)
def rec(yy, r): t = np.isin(yy, CRIT); return 100 * (t & np.isin(r, CRIT)).sum() / max(1, t.sum())
def feats(P): return np.concatenate([np.log(P + 1e-3), -(P * np.log(P + 1e-9)).sum(-1, keepdims=True)], 1)
for t in ("q8", "q3"):
    Q = load("mmd", t)[3]["mm"]["probs"].astype(np.float32); R = {}
    for e in range(E):
        Pp = PAST[e]; past = [o for o in range(E) if o != e]; j = np.concatenate([I[o] for o in past]); i = I[e]
        Ps, Qs, ys = Pp[j], Q[j], y[j]; ps, qs = Ps.argmax(-1), Qs.argmax(-1); ms = Ps.max(-1)
        rules = {tau: fit_rule(ps[ms < tau], qs[ms < tau], ys[ms < tau], ev[j][ms < tau], 1) for tau in TG}
        rcalls = {tau: 100 * ((ms < tau) & rules[tau][1][ps]).mean() for tau in TG}
        avg_s = (Ps + Qs).argmax(-1); g = (avg_s == ys).astype(float) - (ps == ys)
        rg = Ridge(alpha=1.0).fit(feats(Ps), g); gs = rg.predict(feats(Ps))
        for b in BUD:
            tau_c = float(np.quantile(ms, b / 100)); tau_r = min(TG, key=lambda x: abs(rcalls[x] - b)); thr = float(np.quantile(gs, 1 - b / 100))
            S, A = rules[tau_r]
            up_c, up_r = ms < tau_c, ms < tau_r
            lr_c = LogisticRegression(max_iter=300, C=.1).fit(L(Ps[up_c], Qs[up_c]), ys[up_c])
            gate_s = up_r & A[ps]; lr_g = LogisticRegression(max_iter=300, C=.1).fit(L(Ps[gate_s], Qs[gate_s]), ys[gate_s])
            for si, P in enumerate(SEEDS):
                Pt, Qt = P[i], Q[i]; a, bq = Pt.argmax(-1), Qt.argmax(-1); m = Pt.max(-1)
                uc = m < tau_c; ur = (m < tau_r) & A[a]; ug = rg.predict(feats(Pt)) > thr
                out = {"conf+avg": (np.where(uc, (Pt + Qt).argmax(-1), a), uc),
                       "conf+stack": (np.where(uc, lr_c.predict(L(Pt, Qt)), a), uc),
                       "rule": (np.where(ur & S[a, bq], bq, a), ur),
                       "gate+stack": (np.where(ur, lr_g.predict(L(Pt, Qt)), a), ur),
                       "gain+avg": (np.where(ug, (Pt + Qt).argmax(-1), a), ug)}
                for nm, (r, k) in out.items(): R.setdefault((b, nm), np.zeros((E, 3, 3)))[e, si] = [f1(y[i], r, C[e]), rec(y[i], r), 100 * k.mean()]
    print(f"\n== {t}  (F168, critical recall, realised calls; mean of events and seeds; vs conf+avg: event-resampled 95% interval, events better)")
    for b in BUD:
        base = R[(b, "conf+avg")][:, :, 0].mean(1)
        for nm in ("conf+avg", "conf+stack", "rule", "gate+stack", "gain+avg"):
            v = R[(b, nm)]; m = v.mean((0, 1)); d = v[:, :, 0].mean(1) - base
            bs = [d[rng.integers(0, E, E)].mean() for _ in range(2000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  b={b:2d} {nm:10s} F {m[0]:.1f}  rec {m[1]:.1f}  calls {m[2]:.1f}   d {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] better {int((d > 1e-9).sum())}/7")
        d = R[(b, "rule")][:, :, 0].mean(1) - R[(b, "gate+stack")][:, :, 0].mean(1); bs = [d[rng.integers(0, E, E)].mean() for _ in range(2000)]
        print(f"  b={b:2d} rule - gate+stack {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}] better {int((d>1e-9).sum())}/7")
