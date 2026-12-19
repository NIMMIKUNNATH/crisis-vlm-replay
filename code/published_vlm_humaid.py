"""Second opinion on top of the fine-tuned text model, official HumAID splits, ten classes. The VLM answers in the seven shared
classes; its probability reweights the ten-class output: p * (q[map] + 0.02)^w. w is chosen on dev (weighted F1)."""
import glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); H = os.path.join(R, "data", "humaid"); r = []
for ev in sorted(os.listdir(H)):
    for s in ("train", "dev", "test"):
        f = os.path.join(H, ev, s + ".json")
        if os.path.exists(f): r += [(ev, s, str(o["tweet_id"]), o["class_label"]) for o in json.load(open(f, encoding="utf-8"))]
df = pd.DataFrame(r, columns=["event", "split", "id", "label"]); cl = sorted(df.label.unique()); y = df.label.map({c: i for i, c in enumerate(cl)}).values
post = pd.read_pickle(os.path.join(R, "data", "humaid_posts.pkl")); y7 = dict(zip(post.tweet_id.astype(str), post.y))
m = pd.crosstab(df.label, df.id.map(y7)); mp = m.values.argmax(1); print("10->7 map", dict(zip(m.index, m.columns[mp])), "purity", (m.values.max(1) / m.values.sum(1)).min()); mp = np.array(m.columns[mp]).astype(int)
def sc(a, p): return np.array([100 * accuracy_score(a, p), 100 * f1_score(a, p, average="macro", zero_division=0), 100 * f1_score(a, p, average="weighted", zero_division=0)])
def ev_mean(i, p): e = df.event.values[i]; return np.mean([sc(y[i][e == v], p[e == v]) for v in np.unique(e)], 0)
Q = {}
for t in ("q8", "q3"):
    d = {}
    for l in open(os.path.join(R, "results", f"vlm_hum_text_{t}.jsonl"), encoding="utf-8"):
        o = json.loads(l); d[str(o["tweet_id"])] = o["probs"]
    Q[t] = np.array([d[i] for i in df.id])
out = {}
for f in sorted(glob.glob(os.path.join(R, "results", "ft_hum_s[0-9].npz"))):
    z = np.load(f); D, E = z["dev_ix"], z["test_ix"]; assert list(z["classes"]) == cl
    add = lambda n, p, w=None: out.setdefault(n, []).append(np.r_[sc(y[E], p), ev_mean(E, p)]) or print(os.path.basename(f), n, w, sc(y[E], p).round(2))
    print("dev alone", sc(y[D], z["dev"].argmax(-1)).round(2)); add("alone", z["test"].argmax(-1))
    for t in Q:
        mix = lambda P, i, w, tau: np.where((P.max(-1) < tau)[:, None], P * (Q[t][i][:, mp] + .02) ** w, P).argmax(-1)
        g = [(sc(y[D], mix(z["dev"], D, w, tau))[2], w, tau) for w in np.arange(0, 1.01, .1) for tau in (.7, 1.01)]; b = max(g)
        print("  dev with", t, np.round(b, 2)); add("+" + t, mix(z["test"], E, b[1], b[2]), b[1:])
for k, v in out.items(): print(k, len(v), "acc/macro/weighted | event mean", np.mean(v, 0).round(2), "sd", np.std(v, 0).round(2))
json.dump({k: np.array(v).tolist() for k, v in out.items()}, open(os.path.join(R, "results", "ft_hum_opinion.json"), "w"))
tr = set(df.id[df.split == "train"]); print("test ids in train", sum(i in tr for i in df.id[df.split == "test"]))
