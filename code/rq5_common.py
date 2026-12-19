"""Candidate improvements of the trust rule, all fitted on past events only (nested small-model predictions, CrisisMMD).
Each method: fit(P, Q, y, ev) on uncertain past posts -> predict(P, Q, ui) returning (answer, called).
Selection: inner leave-one-past-event-out macro-F1 (never the test event). Test: 3 seeds, both VLMs, bootstrap vs stacking."""
import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from replay import load
from metrics import mcp_rate, CRIT
from trust_rule import fit_rule
rng = np.random.default_rng(0); NB = 1000
df = load("mmd", "q8")[0]; n = len(df); y = df.y.values; ev = df.event.values; h = df.hour.values; evs = sorted(set(ev)); E = len(evs)
I = {k: np.where((ev == evs[k]) & (h < 168))[0] for k in range(E)}; C = {k: sorted(set(y[ev == evs[k]])) for k in range(E)}
def f1b(yy, r, w, c):
    out = 0
    for k in c: tp = w[(yy == k) & (r == k)].sum(0); d = w[yy == k].sum(0) + w[r == k].sum(0); out = out + np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)
    return 100 * out / len(c)
def f1(yy, r, c): return f1b(yy, r, np.ones((len(yy), 1)), c)[0]
def fill(names):
    P = np.zeros((n, 7), np.float32)
    for nm in names: z = np.load(f"../results/{nm}.npz"); P[z["idx"]] = z["P"]
    return P
SEEDS = [fill([f"ft_mmd_unseen_f{f}" for f in range(E)])] + [fill([f"ft_mmd_unseen_s{100*s+f}_f{f}" for f in range(E)]) for s in (1, 2)]
PAST = {e: fill([f"ft_mmd_nest_e{e}_o{o}" for o in range(E) if o != e]) for e in range(E)}
L = lambda P, Q: np.concatenate([np.log(P + 1e-3), np.log(Q + 1e-2)], 1)
def onehot(p, q): Z = np.zeros((len(p), 49), np.float32); Z[np.arange(len(p)), 7 * p + q] = 1; return Z

# ---- methods: fit(P,Q,y,ev) -> function(P,Q,ui) -> (answer, called)
def m_rule(P, Q, yy, ee):
    S, A = fit_rule(P.argmax(-1), Q.argmax(-1), yy, ee, 1)
    def f(Pt, Qt, ui): a, b = Pt.argmax(-1), Qt.argmax(-1); k = ui & A[a]; return np.where(k & S[a, b], b, a), k
    return f
def m_stack(P, Q, yy, ee):
    lr = LogisticRegression(max_iter=300, C=.1).fit(L(P, Q), yy)
    def f(Pt, Qt, ui): return np.where(ui, lr.predict(L(Pt, Qt)), Pt.argmax(-1)), ui
    return f
def m_rule_stack(P, Q, yy, ee):  # rule decides whether to call the VLM, stacking gives the answer of called posts
    S, A = fit_rule(P.argmax(-1), Q.argmax(-1), yy, ee, 1); lr = LogisticRegression(max_iter=300, C=.1).fit(L(P, Q), yy)
    def f(Pt, Qt, ui): a = Pt.argmax(-1); k = ui & A[a]; return np.where(k, lr.predict(L(Pt, Qt)), a), k
    return f
def m_pair_stack(P, Q, yy, ee):  # stacking with the class-pair indicator: the rule's pair table inside a calibrated model
    lr = LogisticRegression(max_iter=500, C=.1).fit(np.concatenate([L(P, Q), onehot(P.argmax(-1), Q.argmax(-1))], 1), yy)
    def f(Pt, Qt, ui): return np.where(ui, lr.predict(np.concatenate([L(Pt, Qt), onehot(Pt.argmax(-1), Qt.argmax(-1))], 1)), Pt.argmax(-1)), ui
    return f
def m_defer(P, Q, yy, ee):  # learning to defer: predict which model is right from both confidences and the pair; pick the likelier
    p, q = P.argmax(-1), Q.argmax(-1); X = np.concatenate([L(P, Q), onehot(p, q)], 1); d = p != q
    gate = LogisticRegression(max_iter=500, C=.1).fit(X[d], (q[d] == yy[d]).astype(int) - (p[d] == yy[d]).astype(int) > 0) if d.sum() > 20 else None
    S, A = fit_rule(p, q, yy, ee, 1)
    def f(Pt, Qt, ui):
        a, b = Pt.argmax(-1), Qt.argmax(-1); k = ui & A[a]; w = np.zeros(len(a), bool)
        if gate is not None and (k & (a != b)).any(): m = k & (a != b); w[m] = gate.predict_proba(np.concatenate([L(Pt[m], Qt[m]), onehot(a[m], b[m])], 1))[:, 1] > .5
        return np.where(w, b, a), k
    return f
def m_rule_dro(P, Q, yy, ee):  # worst-case over past events: a pair is accepted only if its gain stays positive when any one past event is left out
    p, q = P.argmax(-1), Q.argmax(-1); S, A = fit_rule(p, q, yy, ee, 1)
    for o in np.unique(ee):
        m = ee != o; So, _ = fit_rule(p[m], q[m], yy[m], ee[m], 1); S = S & So
    c = (q == yy).astype(float) - (p == yy); G = np.zeros((7, 7)); np.add.at(G, (p, q), c); nn = np.bincount(p, minlength=7)
    A = (G * S).sum(1) / np.maximum(nn, 1) > 0
    def f(Pt, Qt, ui): a, b = Pt.argmax(-1), Qt.argmax(-1); k = ui & A[a]; return np.where(k & S[a, b], b, a), k
    return f
def m_rule_conf(P, Q, yy, ee):  # per accepted pair, also a minimum VLM confidence chosen on past events
    p, q = P.argmax(-1), Q.argmax(-1); S, A = fit_rule(p, q, yy, ee, 1); qc = Q.max(-1); g = (q == yy).astype(float) - (p == yy); T = np.zeros((7, 7))
    for a in range(7):
        for b in range(7):
            if not S[a, b]: continue
            m = (p == a) & (q == b); T[a, b] = max(((g[m] * (qc[m] >= t)).sum(), -t) for t in (0, .3, .5, .7, .9))[1] * -1
    def f(Pt, Qt, ui): a, b = Pt.argmax(-1), Qt.argmax(-1); k = ui & A[a]; return np.where(k & S[a, b] & (Qt.max(-1) >= T[a, b]), b, a), k
    return f
METHODS = dict(rule=m_rule, stacking=m_stack, rule_stack=m_rule_stack, pair_stack=m_pair_stack, defer=m_defer, rule_dro=m_rule_dro, rule_conf=m_rule_conf)

for t in sys.argv[1:] or ("q8", "q3"):
    Q = load("mmd", t)[3]["mm"]["probs"].astype(np.float32); inner = {m: [] for m in METHODS}; res = {}; Fb = {}
    for e in range(E):
        Pp = PAST[e]; up = Pp.max(-1) < .7; past = [o for o in range(E) if o != e]
        for o in past:  # inner validation on past events only
            j = np.concatenate([I[x][up[I[x]]] for x in past if x != o]); i = I[o]
            for m, fit in METHODS.items(): r, _ = fit(Pp[j], Q[j], y[j], ev[j])(Pp[i], Q[i], up[i]); inner[m].append(f1(y[i], r, C[o]))
        j = np.concatenate([I[o][up[I[o]]] for o in past]); i = I[e]; fits = {m: fit(Pp[j], Q[j], y[j], ev[j]) for m, fit in METHODS.items()}
        w = np.concatenate([np.ones((len(i), 1)), rng.multinomial(len(i), np.full(len(i), 1 / len(i)), NB).T], 1); fe = {}
        for P in SEEDS:
            ui = P[i].max(-1) < .7
            for m, f in fits.items():
                r, k = f(P[i], Q[i], ui); res.setdefault(m, []).append([f1(y[i], r, C[e]), mcp_rate(y[i], r, h[i], 168)[0], 100 * k.mean()]); fe.setdefault(m, []).append(f1b(y[i], r, w, C[e]))
        for m, v in fe.items(): Fb.setdefault(m, []).append(np.mean(v, 0))
    print(f"\n== {t}")
    for m in METHODS: v = np.mean(res[m], 0); print(f"{m:11s} inner(past) {np.mean(inner[m]):.1f} | test F168 {v[0]:.1f} MCP {v[1]:.1f} sent {v[2]:.1f}")
    k = rng.integers(0, E, (E, NB))
    for m in METHODS:
        if m == "stacking": continue
        d = np.array(Fb[m]) - np.array(Fb["stacking"]); mm = d.mean(0); g = np.take_along_axis(d[:, 1:], k, 0).mean(0)
        print(f"  {m} - stacking {mm[0]:+.2f} posts [{np.percentile(mm[1:],2.5):.2f}, {np.percentile(mm[1:],97.5):.2f}] events [{np.percentile(g,2.5):.2f}, {np.percentile(g,97.5):.2f}] better in {(d[:,0]>1e-9).sum()}/7", flush=True)
