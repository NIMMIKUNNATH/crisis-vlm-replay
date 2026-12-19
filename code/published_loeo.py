"""Leave-one-event-out on CrisisMMD with agreed labels and five classes (the protocol of recent cross-event papers).
Training length and learning rate come from the official dev split of the mixed-event data (results/official_split.json);
the VLM weight is chosen on held-in events only: a fifth of the training events' pairs is kept aside for it."""
import json, os
import numpy as np, torch
from published_crisismmd import load, fit, sc, C5, DEV, ROOT
df, T, V, vlm = load()
to = lambda a: torch.as_tensor(np.asarray(a), device=DEV)
y, yv = to(df.label_text.map(C5).values), to(df.label_image.map(C5).values); yn = y.cpu().numpy()
ua, steps, lr = json.load(open(os.path.join(ROOT, "results", "official_split.json")))["chosen"]
ag, ev = df.agree.values, df.event_name.values; ws = np.arange(0, 1.01, 0.05); out = {}
for e in sorted(set(ev)):
    tr, te, au = np.where((ev != e) & ag)[0], np.where((ev == e) & ag)[0], np.where((ev != e) & ~ag)[0]
    ntw = df.tweet_id.values
    S = {k: [] for k in ("student", "student+q8", "student+q3")}
    for sd in range(5):
        rng = np.random.default_rng(sd); tw = np.unique(ntw[tr]); held = np.isin(ntw[tr], rng.choice(tw, len(tw) // 5, replace=False))
        a, v = tr[~held], tr[held]
        pv = fit(T, V, y, y, yv, to(a), to(au) if ua else None, 5, sd, steps, lr, [to(v)])[0]
        pe = fit(T, V, y, y, yv, to(tr), to(au) if ua else None, 5, sd, steps, lr, [to(te)])[0]
        S["student"].append(sc(yn[te], pe.argmax(-1)))
        for tag in ("q8", "q3"):
            q = vlm[tag]; w = ws[np.argmax([sc(yn[v], ((1 - x) * pv + x * q[v]).argmax(-1))[2] for x in ws])]
            S["student+" + tag].append(sc(yn[te], ((1 - w) * pe + w * q[te]).argmax(-1)) + [w])
    for tag in ("q8", "q3"):
        S[tag + "_only"] = [sc(yn[te], vlm[tag][te].argmax(-1))]
    out[e] = dict(n=len(te), **{k: np.mean(np.array(x), 0).tolist() for k, x in S.items()}, sd=np.std([x for x in S["student"]], 0).tolist())
    print(e, len(te), {k: np.round(x, 1).tolist() for k, x in out[e].items() if k != "n"}, flush=True)
m = {k: np.mean([out[e][k][:3] for e in out], 0).tolist() for k in ("student", "student+q8", "student+q3", "q8_only", "q3_only")}
print("MEAN over events (acc, macro-F1, weighted-F1)", {k: np.round(x, 1).tolist() for k, x in m.items()}); out["mean"] = m
json.dump(out, open(os.path.join(ROOT, "results", "official_loeo.json"), "w"), indent=1)
