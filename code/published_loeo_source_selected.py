"""Leave-one-event-out on CrisisMMD (agreed labels, five classes) with ALL settings chosen on source events only.
For each held-out event, auxiliary use, training length and learning rate are chosen by weighted F1 on a fifth of the
source events' tweets (three splits); the VLM weight is chosen on the same kind of held-in split, as in published_loeo.py.
No post of the held-out event is used for any choice."""
import json, os
import numpy as np, torch
from published_crisismmd import load, fit, sc, C5, DEV, ROOT
df, T, V, vlm = load()
to = lambda a: torch.as_tensor(np.asarray(a), device=DEV)
y, yv = to(df.label_text.map(C5).values), to(df.label_image.map(C5).values); yn = y.cpu().numpy()
ag, ev, ntw = df.agree.values, df.event_name.values, df.tweet_id.values
ws = np.arange(0, 1.01, 0.05); out = {}
def split(tr, sd):
    rng = np.random.default_rng(sd); tw = np.unique(ntw[tr]); held = np.isin(ntw[tr], rng.choice(tw, len(tw) // 5, replace=False))
    return tr[~held], tr[held]
for e in sorted(set(ev)):
    tr, te, au = np.where((ev != e) & ag)[0], np.where((ev == e) & ag)[0], np.where((ev != e) & ~ag)[0]
    best = None
    for ua in (False, True):
        for steps in (300, 600, 1200):
            for lr in (3e-4, 1e-3):
                s = []
                for sd in (100, 101, 102):
                    a, v = split(tr, sd)
                    s.append(sc(yn[v], fit(T, V, y, y, yv, to(a), to(au) if ua else None, 5, sd, steps, lr, [to(v)])[0].argmax(-1))[2])
                if best is None or np.mean(s) > best[0]: best = (np.mean(s), ua, steps, lr)
    _, ua, steps, lr = best
    print(e, "chosen on source events", best, flush=True)
    S = {k: [] for k in ("student", "student+q8", "student+q3")}
    for sd in range(5):
        a, v = split(tr, sd)
        pv = fit(T, V, y, y, yv, to(a), to(au) if ua else None, 5, sd, steps, lr, [to(v)])[0]
        pe = fit(T, V, y, y, yv, to(tr), to(au) if ua else None, 5, sd, steps, lr, [to(te)])[0]
        S["student"].append(sc(yn[te], pe.argmax(-1)))
        for tag in ("q8", "q3"):
            q = vlm[tag]; w = ws[np.argmax([sc(yn[v], ((1 - x) * pv + x * q[v]).argmax(-1))[2] for x in ws])]
            S["student+" + tag].append(sc(yn[te], ((1 - w) * pe + w * q[te]).argmax(-1)) + [w])
    out[e] = dict(n=len(te), chosen=[bool(ua), steps, lr], **{k: np.mean(np.array(x), 0).tolist() for k, x in S.items()})
    print(e, len(te), {k: np.round(x, 1).tolist() for k, x in out[e].items() if k not in ("n", "chosen")}, flush=True)
m = {k: np.mean([out[e][k][:3] for e in out], 0).tolist() for k in ("student", "student+q8", "student+q3")}
print("MEAN over events (acc, macro-F1, weighted-F1)", {k: np.round(x, 1).tolist() for k, x in m.items()}); out["mean"] = m
json.dump(out, open(os.path.join(ROOT, "results", "official_loeo_src.json"), "w"), indent=1)
