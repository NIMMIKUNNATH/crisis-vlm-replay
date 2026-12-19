"""Time-ordered replay of a new disaster with budgeted verification.

Usage: python replay.py <dataset: mmd|hum> <suite> <events|all> <seeds e.g. 0,1,2,3,4>

For every (event, seed) one pickle is written to results/replay/<dataset>/<suite>/
holding, per run, the student probabilities of every replayed post (made before the
post's label or VLM answer was used), the verification mask and bookkeeping.
"""
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 7
HORIZON = 168          # hours replayed after the first post
DEV = os.environ.get("DEV", "cuda" if torch.cuda.is_available() else "cpu")

DEFAULTS = dict(B=5, eps=0.0, alpha=0.5, beta=0.25, tau=0.7, vlm_mode="all",
                steps=30, lr=3e-4, w_ver=4.0, recency=48.0, vlm="main",
                Bfrac=None, self_gamma=0.9, delay=0)


# ----------------------------------------------------------------------------- data
def load(dataset, vlm_tag=os.environ.get("VLM_TAG", "q8")):
    d = os.path.join(ROOT, "data")
    if dataset == "mmd":
        df = pd.read_pickle(os.path.join(d, "crisismmd_posts.pkl"))
        T = np.load(os.path.join(d, "mmd_text_emb.npy")).astype(np.float32)
        V = np.load(os.path.join(d, "mmd_image_emb.npy")).astype(np.float32)
    else:
        df = pd.read_pickle(os.path.join(d, "humaid_posts.pkl"))
        T = np.load(os.path.join(d, "hum_text_emb.npy")).astype(np.float32)
        V = None
        df["y_text"] = df["y"]
        df["y_image"] = df["y"]
    df = df.reset_index(drop=True)
    df["hour"] = 0
    for ev, g in df.groupby("event"):
        df.loc[g.index, "hour"] = ((g["t_ms"] - g["t_ms"].min()) // 3600000).astype(int)
    vlm = {}
    for mode in (("mm", "text") if dataset == "mmd" else ("text",)):
        p = os.path.join(ROOT, "results", f"vlm_{dataset}_{mode}_{vlm_tag}.jsonl")
        if not os.path.exists(p):
            continue
        rec = {}
        with open(p, encoding="utf-8") as f:
            for l in f:
                if l.strip():
                    r = json.loads(l)
                    rec[r["tweet_id"]] = r
        if len(rec) < len(df):  # labelling still in progress
            continue
        lab =np.array([rec[t]["label"] for t in df["tweet_id"]])
        conf = np.array([rec[t]["conf"] for t in df["tweet_id"]], dtype=np.float32)
        probs = np.array([rec[t]["probs"] for t in df["tweet_id"]], dtype=np.float32)
        evid = np.array([rec[t]["evidence"] for t in df["tweet_id"]])
        if dataset == "mmd":
            # CrisisMMD has no caution-and-advice class; such answers count as other relevant information
            probs[:, 6] += probs[:, 5]
            probs[:, 5] = 0
            lab, conf = probs.argmax(-1), probs.max(-1)
        vlm[mode] = dict(label=lab, conf=conf, probs=probs, evidence=evid)
    return df, T, V, vlm


# ---------------------------------------------------------------------------- model
class Student(nn.Module):
    """Frozen SigLIP 2 embeddings -> token projection -> cross-modal attention -> MLP."""

    def __init__(self, mm, d=1152, h=128, m=4, k=K):
        super().__init__()
        self.mm, self.h, self.m = mm, h, m
        self.pt = nn.Linear(d, h * m)
        self.nt = nn.LayerNorm(h)
        self.ht = nn.Linear(h, k)
        if mm:
            self.pv = nn.Linear(d, h * m)
            self.nv = nn.LayerNorm(h)
            self.hv = nn.Linear(h, k)
            self.att_tv = nn.MultiheadAttention(h, 4, batch_first=True, dropout=0.1)
            self.att_vt = nn.MultiheadAttention(h, 4, batch_first=True, dropout=0.1)
            self.n2t = nn.LayerNorm(h)
            self.n2v = nn.LayerNorm(h)
            self.head = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * h, k))
        else:
            self.head = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * h, k))

    def forward(self, t, v=None):
        a = self.nt(self.pt(t).view(-1, self.m, self.h))
        lt = self.ht(a.mean(1))
        if not self.mm:
            return self.head(a.mean(1)), lt, lt
        b = self.nv(self.pv(v).view(-1, self.m, self.h))
        lv = self.hv(b.mean(1))
        a2 = self.n2t(a + self.att_tv(a, b, b, need_weights=False)[0])
        b2 = self.n2v(b + self.att_vt(b, a, a, need_weights=False)[0])
        return self.head(torch.cat([a2.mean(1), b2.mean(1)], -1)), lt, lv


class Concat(nn.Module):
    """Comparator: plain fusion of the same embeddings by concatenation and an MLP (CLIP-concat style)."""

    def __init__(self, mm, d=1152, h=512, k=K):
        super().__init__()
        self.head = nn.Sequential(nn.LayerNorm(d * (1 + mm)), nn.Linear(d * (1 + mm), h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, k))

    def forward(self, t, v=None):
        o = self.head(t if v is None else torch.cat([t, v], -1))
        return o, o, o


def make(arch, mm):
    return (Concat if arch == "concat" else Student)(mm).to(DEV)


def loss_fn(out, y, yt, yv, w, aux):
    lf, lt, lv = out
    l = (F.cross_entropy(lf, y, reduction="none") * w).sum() / w.sum()
    if aux is not None and aux.any():
        l = l + 0.3 * (F.cross_entropy(lt[aux], yt[aux]) + F.cross_entropy(lv[aux], yv[aux]))
    return l


@torch.no_grad()
def predict(model, T, V, idx):
    model.eval()
    out = model(T[idx], V[idx] if V is not None else None)
    return [F.softmax(o, -1) for o in out]


def train_hour_zero(mm, T, V, y, yt, yv, past, seed, steps=600, bs=256, lr=1e-3, arch="student"):
    torch.manual_seed(seed)
    model = make(arch, mm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator(device=DEV).manual_seed(seed)
    ones = torch.ones(bs, device=DEV)
    allaux = torch.ones(bs, dtype=torch.bool, device=DEV)
    model.train()
    for _ in range(steps):
        i = past[torch.randint(len(past), (bs,), device=DEV, generator=g)]
        out = model(T[i], V[i] if V is not None else None)
        loss = loss_fn(out, y[i], yt[i], yv[i], ones, allaux if mm and arch == "student" else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model


# --------------------------------------------------------------------------- replay
def run_replay(cfg, base_state, mm, T, V, y, yt, yv, past, ev_idx, hours, vlm, seed, classes):
    """ev_idx: global indices of the event posts in time order (within the horizon)."""
    c = dict(DEFAULTS)
    c.update(cfg)
    system = c["system"]
    rng = np.random.default_rng(seed * 1000 + 17)
    g = torch.Generator(device=DEV).manual_seed(seed * 1000 + 29)
    arch = c.get("arch", "student")
    model = make(arch, mm)
    model.load_state_dict(base_state)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=1e-2)
    n = len(ev_idx)
    P = np.zeros((n, K), np.float32)
    at = np.zeros(n, np.int8)
    av = np.zeros(n, np.int8)
    verified = np.zeros(n, bool)
    deferred = np.zeros(n, bool)
    vlm_called = np.zeros(n, bool)
    # in-event training pool
    pool_i, pool_y, pool_w, pool_h = [], [], [], []
    ver_emb = []
    use_vlm = system in ("vlm_random", "vlm_uncert", "full", "cache_distil")
    y_np = y.cpu().numpy()
    feat = torch.cat([T, V], -1) if (mm and V is not None) else T
    past_feat = None
    if system == "full":
        sub = past[torch.randperm(len(past), device=DEV, generator=g)[:8000]]
        past_feat = F.normalize(feat[sub], dim=-1)
    half = 64
    credit = 0.0
    pending = []  # verified labels that arrive only after c["delay"] hours
    for h in np.unique(hours):
        loc = np.where(hours == h)[0]
        gi = ev_idx[loc]
        gi_t = torch.as_tensor(gi, device=DEV)
        pf, pt_, pv_ = predict(model, T, V, gi_t)
        P[loc] = pf.cpu().numpy()
        at[loc] = pt_.argmax(-1).cpu().numpy()
        av[loc] = pv_.argmax(-1).cpu().numpy()
        if system == "past_only":
            continue
        conf = pf.max(-1).values.cpu().numpy()
        disagree = (at[loc] != av[loc]) if mm else np.zeros(len(loc), bool)
        # ---- routing (online): which posts are sent to the VLM on arrival
        if system in ("full", "cache_distil"):
            deferred[loc] = conf < c["tau"]
        # ---- VLM labelling at the end of the hour
        if use_vlm:
            called = np.ones(len(loc), bool) if c["vlm_mode"] == "all" else deferred[loc].copy()
            vlm_called[loc] = called
        # ---- verification
        if c["Bfrac"] is None:
            B = min(c["B"], len(loc))
        else:  # budget as a share of the arriving posts, with carry-over of the fractional part
            credit += c["Bfrac"] * len(loc)
            B = min(int(credit), len(loc))
            credit -= B
        if B > 0:
            if system in ("human_only", "vlm_random", "self_random", "fixmatch", "cache_distil"):
                pick = rng.choice(len(loc), B, replace=False)
            else:
                ent = (-(pf * torch.log(pf.clamp_min(1e-9))).sum(-1) / math.log(len(classes))).cpu().numpy()
                if system in ("vlm_uncert", "human_uncert"):
                    pick = np.argsort(-ent)[:B]
                else:
                    ev = vlm["evidence"][gi]
                    if mm:
                        k = (np.isin(ev, ["TEXT", "IMAGE"]) & disagree).astype(np.float32)
                        k = np.where(vlm_called[loc], k, disagree.astype(np.float32) * 0.5)
                        a_, b_ = c["alpha"], c["beta"]
                    else:
                        k = np.zeros(len(loc), np.float32)
                        a_ = c["alpha"] / (1 - c["beta"]) if c["beta"] < 1 else 0.0
                        b_ = 0.0
                    f = F.normalize(feat[gi_t], dim=-1)
                    ref = past_feat if not ver_emb else torch.cat([past_feat, torch.stack(ver_emb)])
                    nov = (1 - (f @ ref.T).max(-1).values).clamp(0, 1)
                    pick = []
                    ent_t = torch.as_tensor(ent, device=DEV)
                    k_t = torch.as_tensor(k, device=DEV)
                    taken = torch.zeros(len(loc), dtype=torch.bool, device=DEV)
                    for _ in range(B):
                        s = a_ * ent_t + b_ * k_t + (1 - a_ - b_) * nov
                        s[taken] = -1
                        j = int(s.argmax())
                        pick.append(j)
                        taken[j] = True
                        nov = torch.minimum(nov, (1 - f @ f[j]).clamp(0, 1))
                    pick = np.array(pick)
            verified[loc[pick]] = True
            for j in pick:
                lab = int(y_np[gi[j]])
                if c["eps"] > 0 and rng.random() < c["eps"]:
                    lab = int(rng.choice([q for q in classes if q != lab]))
                if c["delay"] > 0:
                    pending.append((h + c["delay"], int(gi[j]), lab))
                else:
                    pool_i.append(int(gi[j])); pool_y.append(lab); pool_w.append(c["w_ver"]); pool_h.append(h)
                if system == "full":
                    ver_emb.append(F.normalize(feat[int(gi[j])], dim=-1))
        else:
            pick = np.array([], int)
        # ---- pseudo-labels from confident VLM answers
        if use_vlm:
            ok = vlm_called[loc] & (vlm["conf"][gi] >= c["gamma"])
            ok[pick] = False
            for j in np.where(ok)[0]:
                pool_i.append(int(gi[j])); pool_y.append(int(vlm["label"][gi[j]])); pool_w.append(1.0); pool_h.append(h)
        # ---- self-training baseline: the student's own confident predictions as pseudo-labels
        if system == "self_random":
            ok = conf >= c["self_gamma"]
            ok[pick] = False
            own = pf.argmax(-1).cpu().numpy()
            for j in np.where(ok)[0]:
                pool_i.append(int(gi[j])); pool_y.append(int(own[j])); pool_w.append(1.0); pool_h.append(h)
        # ---- delayed verified labels whose answers have arrived
        if pending:
            for (rh, gj, lab) in [p for p in pending if p[0] <= h]:
                pool_i.append(gj); pool_y.append(lab); pool_w.append(c["w_ver"]); pool_h.append(h)
            pending = [p for p in pending if p[0] > h]
        # ---- hourly student update
        if not pool_i:
            continue
        pi = torch.as_tensor(pool_i, device=DEV)
        py = torch.as_tensor(pool_y, device=DEV)
        pw = torch.as_tensor(pool_w, device=DEV, dtype=torch.float32)
        ph = torch.as_tensor(pool_h, device=DEV, dtype=torch.float32)
        samp = pw * torch.exp(-(h - ph) / c["recency"])
        model.train()
        seen = torch.as_tensor(ev_idx[hours <= h], device=DEV)
        for _ in range(c["steps"]):
            ip = past[torch.randint(len(past), (half,), device=DEV, generator=g)]
            je = torch.multinomial(samp, half, replacement=True, generator=g)
            ii = torch.cat([ip, pi[je]])
            yy = torch.cat([y[ip], py[je]])
            ww = torch.cat([torch.ones(half, device=DEV), torch.ones(half, device=DEV)])
            aux = torch.cat([torch.ones(half, dtype=torch.bool, device=DEV),
                             torch.zeros(half, dtype=torch.bool, device=DEV)])
            out = model(T[ii], V[ii] if V is not None else None)
            loss = loss_fn(out, yy, yt[ii], yv[ii], ww, aux if mm and arch == "student" else None)
            if system == "fixmatch":  # consistency between a clean view and a strongly perturbed view of unlabelled event posts
                u = seen[torch.randint(len(seen), (4 * half,), device=DEV, generator=g)]
                model.eval()
                with torch.no_grad():
                    q = F.softmax(model(T[u], V[u] if V is not None else None)[0], -1)
                model.train()
                cf, hard = q.max(-1)
                noisy = lambda x: F.normalize(F.dropout(x, 0.3), dim=-1) * x.norm(dim=-1, keepdim=True)
                o = model(noisy(T[u]), noisy(V[u]) if V is not None else None)[0]
                loss = loss + (F.cross_entropy(o, hard, reduction="none") * (cf >= 0.95)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return dict(P=P.astype(np.float16), at=at, av=av, verified=verified, deferred=deferred,
                vlm_called=vlm_called, cfg=c)


def reference(mm, T, V, y, yt, yv, past, ev_idx, base_state, seed, folds=5):
    """Cross-validated in-event reference: past data plus four fifths of the event labels."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ev_idx))
    P = np.zeros((len(ev_idx), K), np.float32)
    g = torch.Generator(device=DEV).manual_seed(seed)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        tr_t = torch.as_tensor(ev_idx[tr], device=DEV)
        model = Student(mm).to(DEV)
        model.load_state_dict(base_state)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        model.train()
        for _ in range(400):
            ip = past[torch.randint(len(past), (64,), device=DEV, generator=g)]
            ie = tr_t[torch.randint(len(tr_t), (64,), device=DEV, generator=g)]
            ii = torch.cat([ip, ie])
            out = model(T[ii], V[ii] if V is not None else None)
            loss = loss_fn(out, y[ii], yt[ii], yv[ii], torch.ones(128, device=DEV),
                           torch.ones(128, dtype=torch.bool, device=DEV) if mm else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        P[te] = predict(model, T, V, torch.as_tensor(ev_idx[te], device=DEV))[0].cpu().numpy()
    return P.astype(np.float16)


def pick_gamma(vlm, y_np, past_np, target=0.8):
    """Smallest VLM-confidence threshold whose pseudo-labels reach the target accuracy on past events."""
    conf, ok = vlm["conf"][past_np], (vlm["label"][past_np] == y_np[past_np])
    for gmm in np.arange(0.5, 0.995, 0.01):
        m = conf >= gmm
        if m.sum() >= 50 and ok[m].mean() >= target:
            return float(gmm)
    return float(np.quantile(conf, 0.9))


# --------------------------------------------------------------------------- suites
def suite_runs(suite, dataset):
    mods = ["mm", "text"] if dataset == "mmd" else ["text"]
    runs = []
    if suite == "main":
        for m in mods:
            for s in ("past_only", "human_only", "vlm_random", "vlm_uncert", "full"):
                runs.append(dict(system=s, mod=m))
    elif suite == "novlm":
        for m in mods:
            for s in ("past_only", "human_only"):
                runs.append(dict(system=s, mod=m))
    elif suite == "budget":
        for m in mods[:1]:
            for B in (0, 2, 10, 20):
                for s in ("human_only", "vlm_random", "vlm_uncert", "full"):
                    if B == 0 and s in ("vlm_uncert", "full", "human_only"):
                        continue
                    runs.append(dict(system=s, mod=m, B=B))
    elif suite == "noise":
        for m in mods[:1]:
            for eps in (0.1, 0.2):
                for s in ("human_only", "vlm_random", "full"):
                    runs.append(dict(system=s, mod=m, eps=eps))
    elif suite == "cost":
        for m in mods[:1]:
            for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
                runs.append(dict(system="full", mod=m, tau=tau, vlm_mode="deferred"))
    elif suite == "ablate":
        for m in mods[:1]:
            for a, b in ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.34, 0.33)):
                runs.append(dict(system="full", mod=m, alpha=a, beta=b))
    elif suite == "share":
        for m in mods[:1]:
            for fr in (0.01, 0.02, 0.05, 0.1, 0.2):
                for s in ("human_only", "vlm_random", "full"):
                    runs.append(dict(system=s, mod=m, Bfrac=fr))
    elif suite == "base":
        for m in mods[:1]:
            for s in ("human_uncert", "self_random"):
                runs.append(dict(system=s, mod=m))
    elif suite == "comp":  # published method families under identical features, posts and budget
        m = mods[0]
        runs = [dict(system="cache_distil", mod=m, vlm_mode="deferred")]
        if os.environ.get("VLM_TAG", "q8") == "q8":
            runs += [dict(system="fixmatch", mod=m), dict(system="past_only", mod=m, arch="concat"), dict(system="human_only", mod=m, arch="concat")]
    elif suite == "delay":  # verified labels arrive d hours after the end of the hour
        for d in (6, 24):
            for s in ("human_only", "vlm_random", "full"):
                runs.append(dict(system=s, mod=mods[0], delay=d))
    elif suite == "vlm2":
        for s in ("vlm_random", "full"):
            runs.append(dict(system=s, mod="mm", vlm="alt"))
    return runs


def run_name(r):
    parts = [r["system"], r["mod"]]
    for k in ("B", "Bfrac", "eps", "tau", "vlm_mode", "alpha", "beta", "vlm", "arch", "delay"):
        if k in r:
            parts.append(f"{k}={r[k]}")
    return "|".join(parts)


def main():
    dataset, suite, evs, seeds = sys.argv[1:5]
    seeds = [int(s) for s in seeds.split(",")]
    alt_tag = os.environ.get("ALT_VLM", "")
    df, T_np, V_np, vlm_main = load(dataset)
    vlm_alt = load(dataset, alt_tag)[3] if suite == "vlm2" else None
    events = sorted(df["event"].unique()) if evs == "all" else evs.split(",")
    T = torch.as_tensor(T_np, device=DEV)
    V = torch.as_tensor(V_np, device=DEV) if V_np is not None else None
    y = torch.as_tensor(df["y"].values, device=DEV)
    yt = torch.as_tensor(df["y_text"].values, device=DEV)
    yv = torch.as_tensor(df["y_image"].values, device=DEV)
    y_np = df["y"].values
    classes = sorted(np.unique(y_np).tolist())
    outdir = os.path.join(ROOT, "results", os.environ.get("OUT", "replay"), dataset, suite)
    os.makedirs(outdir, exist_ok=True)
    runs = suite_runs(suite, dataset)
    for ev in events:
        m_ev = (df["event"] == ev).values
        past_np = np.where(~m_ev)[0]
        past = torch.as_tensor(past_np, device=DEV)
        ev_idx = np.where(m_ev & (df["hour"].values < HORIZON))[0]
        ev_idx = ev_idx[np.argsort(df["t_ms"].values[ev_idx], kind="stable")]
        hours = df["hour"].values[ev_idx]
        for seed in seeds:
            path = os.path.join(outdir, f"{ev}_s{seed}.pkl")
            if os.path.exists(path):
                continue
            t0 = time.time()
            res = dict(event=ev, seed=seed, idx=ev_idx, hours=hours, y=y_np[ev_idx], runs={}, ref={}, gamma={})
            base = {}
            for mod in sorted({r["mod"] for r in runs}):
                mm = mod == "mm"
                model = train_hour_zero(mm, T, V if mm else None, y, yt, yv, past, seed)
                base[mod] = {k: v.clone() for k, v in model.state_dict().items()}
                if any(r.get("arch") == "concat" for r in runs):
                    base[mod, "concat"] = {k: v.clone() for k, v in train_hour_zero(mm, T, V if mm else None, y, yt, yv, past, seed, arch="concat").state_dict().items()}
                if suite in ("main", "novlm"):
                    res["ref"][mod] = reference(mm, T, V if mm else None, y, yt, yv, past, ev_idx, base[mod], seed)
            for r in runs:
                mm = r["mod"] == "mm"
                vl = (vlm_alt if r.get("vlm") == "alt" else vlm_main).get(r["mod"])
                cfg = dict(r)
                if vl is not None and r["system"] in ("vlm_random", "vlm_uncert", "full"):
                    cfg["gamma"] = pick_gamma(vl, y_np, past_np)
                    res["gamma"][run_name(r)] = cfg["gamma"]
                if r["system"] == "cache_distil":
                    cfg["gamma"] = 0.0  # every answer paid for is also a training label
                res["runs"][run_name(r)] = run_replay(cfg, base[(r["mod"], "concat") if r.get("arch") == "concat" else r["mod"]], mm, T, V if mm else None, y, yt, yv,
                                                      past, ev_idx, hours, vl, seed, classes)
            with open(path, "wb") as f:
                pickle.dump(res, f)
            print(f"{dataset} {suite} {ev} seed {seed}: {len(runs)} runs, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
