"""Our model on the official CrisisMMD split (agreed labels, five classes; Ofli et al. 2020) and on unseen disaster types.
All choices (training steps, learning rate, VLM weight) are made on the dev set; the test set is scored once per seed."""
import json, os, sys
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
import replay
from replay import ROOT, Student, predict, DEV

D = os.path.join(ROOT, "data", "crisismmd_splits", "crisismmd_datasplit_all", "task_humanitarian_text_img_%s.tsv")
IMG = os.path.join(ROOT, "data", "crisismmd", "CrisisMMD_v2.0")
C5 = {"not_humanitarian": 0, "infrastructure_and_utility_damage": 1, "vehicle_damage": 1, "affected_individuals": 2,
      "injured_or_dead_people": 2, "missing_or_found_people": 2, "rescue_volunteering_or_donation_effort": 3,
      "other_relevant_information": 4}
C8 = {k: i for i, k in enumerate(C5)}
TYPE = {"california_wildfires": "wildfire", "srilanka_floods": "flood", "mexico_earthquake": "earthquake",
        "iraq_iran_earthquake": "earthquake"}


def load():
    df = pd.concat([pd.read_csv(D % s, sep="\t", dtype=str, quoting=3, keep_default_na=False).assign(split=s)
                    for s in ("train", "dev", "test")], ignore_index=True)
    p = pd.read_pickle(os.path.join(ROOT, "data", "crisismmd_posts.pkl")).reset_index(drop=True)
    T, V = (np.load(os.path.join(ROOT, "data", f"mmd_{m}_emb.npy")).astype(np.float32) for m in ("text", "image"))
    ti = dict(zip(p.tweet_id, range(len(p)))); vi = dict(zip(p.image_id, range(len(p))))
    ex = os.path.join(ROOT, "data", "mmd_extra_image_emb.npz")
    extra = {}
    if os.path.exists(ex):
        z = np.load(ex); extra = dict(zip(z["ids"].tolist(), z["emb"].astype(np.float32)))
    have = df.image_id.isin(vi) | df.image_id.isin(extra)
    df = df[have & df.tweet_id.isin(ti)].reset_index(drop=True)
    t = np.stack([T[ti[i]] for i in df.tweet_id]); v = np.stack([V[vi[i]] if i in vi else extra[i] for i in df.image_id])
    vlm = {}
    for tag in ("q8", "q3"):
        r = {}
        for l in open(os.path.join(ROOT, "results", f"vlm_mmd_mm_{tag}.jsonl"), encoding="utf-8"):
            o = json.loads(l); r[o["tweet_id"]] = o["probs"]
        q = np.array([r[i] for i in df.tweet_id], np.float32)   # our seven classes -> the five official classes
        vlm[tag] = np.stack([q[:, 0], q[:, 1], q[:, 2] + q[:, 3], q[:, 4], q[:, 5] + q[:, 6]], 1)
    df["agree"] = df.label_text == df.label_image
    print("pairs used", df.groupby(["split", "agree"]).size().to_dict(), flush=True)
    return df, torch.tensor(t, device=DEV), torch.tensor(v, device=DEV), vlm


def fit(T, V, y, yt, yv, main, aux, k, seed, steps, lr, evals, bs=128):
    """main: indices with a single agreed label (all heads); aux: further pairs that train only the two single-modality heads."""
    torch.manual_seed(seed); g = torch.Generator(device=DEV).manual_seed(seed)
    m = Student(True, k=k).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    m.train()
    for _ in range(steps):
        i = main[torch.randint(len(main), (bs,), device=DEV, generator=g)]
        lf, lt, lv = m(T[i], V[i])
        loss = F.cross_entropy(lf, y[i]) + 0.3 * (F.cross_entropy(lt, yt[i]) + F.cross_entropy(lv, yv[i]))
        if aux is not None and len(aux):
            j = aux[torch.randint(len(aux), (bs,), device=DEV, generator=g)]
            _, lt, lv = m(T[j], V[j])
            loss = loss + 0.3 * (F.cross_entropy(lt, yt[j]) + F.cross_entropy(lv, yv[j]))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    return [predict(m, T, V, e)[0].cpu().numpy() for e in evals]


def sc(y, p):
    return [100 * accuracy_score(y, p), 100 * f1_score(y, p, average="macro", zero_division=0),
            100 * f1_score(y, p, average="weighted", zero_division=0)]


def main():
    df, T, V, vlm = load()
    out = {}
    to = lambda a: torch.as_tensor(np.asarray(a), device=DEV)
    lab = lambda c, m: to(df[c].map(m).values)
    y, yt, yv = lab("label_text", C5), lab("label_text", C5), lab("label_image", C5)
    ix = {(s, a): np.where((df.split == s) & (df.agree == a))[0] for s in ("train", "dev", "test") for a in (True, False)}
    tr, au, dv, te = to(ix["train", True]), to(ix["train", False]), to(ix["dev", True]), to(ix["test", True])
    ynp = y.cpu().numpy(); yd, ye = ynp[ix["dev", True]], ynp[ix["test", True]]
    best = None
    for aux in (None, au):
        for steps in (300, 600, 1200):
            for lr in (3e-4, 1e-3):
                s = np.mean([sc(yd, fit(T, V, y, yt, yv, tr, aux, 5, sd, steps, lr, [dv])[0].argmax(-1)) for sd in (100, 101, 102)], 0)
                print("dev", "aux" if aux is not None else "agreed", steps, lr, s.round(2), flush=True)
                if best is None or s[2] > best[0]:
                    best = (s[2], aux is not None, steps, lr)
    print("chosen on dev", best, flush=True)
    _, ua, steps, lr = best
    res = {}
    P = [fit(T, V, y, yt, yv, tr, au if ua else None, 5, sd, steps, lr, [dv, te]) for sd in range(10)]
    res["student"] = [sc(ye, pe.argmax(-1)) for _, pe in P]
    for tag in vlm:
        qd, qe = vlm[tag][ix["dev", True]], vlm[tag][ix["test", True]]
        res[f"{tag}_only"] = [sc(ye, qe.argmax(-1))]
        ws = np.arange(0, 1.01, 0.05)
        w = ws[np.argmax([np.mean([sc(yd, ((1 - a) * pd_ + a * qd).argmax(-1))[2] for pd_, _ in P]) for a in ws])]
        res[f"student+{tag} (w={w:.2f})"] = [sc(ye, ((1 - w) * pe + w * qe).argmax(-1)) for _, pe in P]
    for k, v in res.items():
        v = np.array(v); print(f"TEST {k:28s} acc/macroF1/wF1 {v.mean(0).round(2)} sd {v.std(0).round(2)}", flush=True)
        out[k] = dict(mean=v.mean(0).tolist(), sd=v.std(0).tolist())
    out["chosen"] = [bool(ua), steps, lr]
    # unseen disaster type (leave one type out), agreed pairs, eight classes as in the dataset, accuracy
    y8, t8, v8 = lab("label_text", C8), lab("label_text", C8), lab("label_image", C8)
    typ = df.event_name.map(lambda e: TYPE.get(e, "hurricane")).values; ag = df.agree.values
    for ty in ("earthquake", "hurricane", "wildfire", "flood"):
        a, b, x = np.where((typ != ty) & ag)[0], np.where((typ == ty) & ag)[0], np.where((typ != ty) & ~ag)[0]
        s = np.array([sc(y8.cpu().numpy()[b], fit(T, V, y8, t8, v8, to(a), to(x) if ua else None, 8, sd, steps, lr, [to(b)])[0].argmax(-1)) for sd in range(5)])
        print("UNSEEN", ty, len(b), s.mean(0).round(2), "sd", s.std(0).round(2), flush=True)
        out["unseen_" + ty] = dict(n=len(b), mean=s.mean(0).tolist(), sd=s.std(0).tolist())
    json.dump(out, open(os.path.join(ROOT, "results", f"official_split{sys.argv[1] if len(sys.argv) > 1 else ''}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
