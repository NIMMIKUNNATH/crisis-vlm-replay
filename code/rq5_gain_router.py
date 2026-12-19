"""Pre-call gain baseline exactly as specified in the paper (CrisisMMD, RQ5, 3 seeds, nested small-model predictions).
Signed gain d = 1[VLM correct] - 1[small model correct] on source posts; ridge (alpha=10) on the small model's class
probabilities, one-hot predicted class, normalised entropy and top-two margin. Threshold: quantile of event-held-out router
predictions on the source events (fit on five, predict the sixth) for the call budget; the router is then refitted on all
source posts and applied unchanged to the new event. Called posts take the VLM class. Compared with confidence routing
(averaging; and VLM class) at the same budget."""
import numpy as np
from sklearn.linear_model import Ridge
exec(open("rq5_common.py").read().split("# ---- methods")[0])
rng = np.random.default_rng(2); BUD = (15, 25, 35)
def rec(yy, r): t = np.isin(yy, CRIT); return 100 * (t & np.isin(r, CRIT)).sum() / max(1, t.sum())
def feats(P):
    s = np.sort(P, -1); ent = -(P * np.log(P + 1e-9)).sum(-1, keepdims=True) / np.log(7)
    return np.concatenate([P, np.eye(7)[P.argmax(-1)], ent, (s[:, -1] - s[:, -2])[:, None]], 1)
for t in ("q8", "q3"):
    Q = load("mmd", t)[3]["mm"]["probs"].astype(np.float32); q = Q.argmax(-1); R = {}
    for e in range(E):
        Pp = PAST[e]; past = [o for o in range(E) if o != e]; i = I[e]
        d = (q == y).astype(float) - (Pp.argmax(-1) == y)
        oof = np.concatenate([Ridge(alpha=10).fit(feats(Pp[np.concatenate([I[x] for x in past if x != o])]), d[np.concatenate([I[x] for x in past if x != o])]).predict(feats(Pp[I[o]])) for o in past])
        j = np.concatenate([I[o] for o in past]); rg = Ridge(alpha=10).fit(feats(Pp[j]), d[j]); ms = Pp[j].max(-1)
        for b in BUD:
            thr = float(np.quantile(oof, 1 - b / 100)); tau = float(np.quantile(ms, b / 100))
            for si, P in enumerate(SEEDS):
                Pt, Qt = P[i], Q[i]; a = Pt.argmax(-1); ug = rg.predict(feats(Pt)) > thr; uc = Pt.max(-1) < tau
                out = {"conf+avg": (np.where(uc, (Pt + Qt).argmax(-1), a), uc), "conf+VLM": (np.where(uc, q[i], a), uc), "gain+VLM": (np.where(ug, q[i], a), ug)}
                for nm, (r, k) in out.items(): R.setdefault((b, nm), np.zeros((E, 3, 3)))[e, si] = [f1(y[i], r, C[e]), rec(y[i], r), 100 * k.mean()]
    small = np.mean([[f1(y[I[e]], P[I[e]].argmax(-1), C[e]) for e in range(E)] for P in SEEDS])
    print(f"\n== {t}  small model alone F {small:.1f}")
    for b in BUD:
        for nm in ("conf+avg", "conf+VLM", "gain+VLM"):
            v = R[(b, nm)]; m = v.mean((0, 1)); line = f"  b={b} {nm:9s} F {m[0]:.1f} rec {m[1]:.1f} calls {m[2]:.1f}"
            for ref in ("conf+VLM", "conf+avg"):
                if ref == nm: continue
                dd = v[:, :, 0].mean(1) - R[(b, ref)][:, :, 0].mean(1); bs = [dd[rng.integers(0, E, E)].mean() for _ in range(2000)]
                line += f" | vs {ref} {dd.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}] {int((dd>1e-9).sum())}/7"
            print(line)
