"""Our text student on the official HumAID splits (ten classes; Alam et al. 2021): combined data and per event, weighted F1."""
import json, os
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from replay import ROOT, Student, predict, DEV
from published_crisismmd import sc
H = os.path.join(ROOT, "data", "humaid")
p = pd.read_pickle(os.path.join(ROOT, "data", "humaid_posts.pkl")).reset_index(drop=True)
E = np.load(os.path.join(ROOT, "data", "hum_text_emb.npy")).astype(np.float32)
pos = {(e, t): i for i, (e, t) in enumerate(zip(p.event, p.tweet_id))}
r = []
for ev in sorted(os.listdir(H)):
    for s in ("train", "dev", "test"):
        f = os.path.join(H, ev, s + ".json")
        if os.path.exists(f):
            r += [(ev, s, str(o["tweet_id"]), o["class_label"]) for o in json.load(open(f, encoding="utf-8"))]
df = pd.DataFrame(r, columns=["event", "split", "id", "label"])
cl = sorted(df.label.unique()); print(len(df), df.split.value_counts().to_dict(), cl, flush=True)
T = torch.tensor(E[[pos[k] for k in zip(df.event, df.id)]], device=DEV)
ynp = df.label.map({c: i for i, c in enumerate(cl)}).values; y = torch.tensor(ynp, device=DEV)


def fit(tr, seed, steps, lr, evals, bs=256):
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed)
    m = Student(False, k=len(cl)).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps); m.train()
    for _ in range(steps):
        i = tr[torch.randint(len(tr), (bs,), device=DEV, generator=g)]
        loss = F.cross_entropy(m(T[i])[0], y[i]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    return [predict(m, T, None, e)[0].cpu().numpy().argmax(-1) for e in evals]


def run(mask, name):
    ix = {s: np.where(mask & (df.split == s).values)[0] for s in ("train", "dev", "test")}
    t = {s: torch.as_tensor(v, device=DEV) for s, v in ix.items()}
    grid = [(st, lr) for st in (300, 1000, 3000) for lr in (3e-4, 1e-3)]
    d = [sc(ynp[ix["dev"]], fit(t["train"], 100, st, lr, [t["dev"]])[0])[2] for st, lr in grid]
    st, lr = grid[int(np.argmax(d))]
    s = np.array([sc(ynp[ix["test"]], fit(t["train"], sd, st, lr, [t["test"]])[0]) for sd in range(3)])
    print(f"{name:34s} n={len(ix['test'])} steps {st} lr {lr} acc/macro/weighted {s.mean(0).round(1)} sd {s.std(0).round(1)}", flush=True)
    return dict(n=len(ix["test"]), mean=s.mean(0).tolist(), sd=s.std(0).tolist())


out = {"All": run(np.ones(len(df), bool), "All")}
for ev in sorted(df.event.unique()):
    out[ev] = run((df.event == ev).values, ev)
m = np.mean([v["mean"] for k, v in out.items() if k != "All"], 0); print("mean over events", m.round(1)); out["mean_events"] = m.tolist()
json.dump(out, open(os.path.join(ROOT, "results", "official_hum.json"), "w"), indent=1)
