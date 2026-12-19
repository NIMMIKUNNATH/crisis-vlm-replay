"""Official CrisisMMD split, five classes: fine-tuned RoBERTa-large text model combined with our student and the VLM.
Epoch and the two mixing weights are chosen on dev (weighted F1); test is scored once. Usage: published_finetune_crisismmd.py <n seeds>"""
import html, json, os, re, sys
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from published_crisismmd import load, fit, sc, C5, DEV, ROOT
df, T, V, vlm = load(); to = lambda a: torch.as_tensor(np.asarray(a), device=DEV)
tx = [c for c in ("tweet_text", "text") if c in df.columns][0]
clean = lambda t: re.sub(r"\s+", " ", re.sub(r"@\w+", "@user", re.sub(r"https?://\S+", "", html.unescape(t)))).strip() or "."
M = os.path.join(ROOT, "models", "roberta-large"); tok = AutoTokenizer.from_pretrained(M); ids = tok([clean(t) for t in df[tx]], truncation=True, max_length=128)["input_ids"]
y, yv = df.label_text.map(C5).values, df.label_image.map(C5).values
ix = {s: np.where((df.split == s) & df.agree)[0] for s in ("train", "dev", "test")}; au = np.where((df.split == "train") & ~df.agree)[0]
ua, steps, lr = json.load(open(os.path.join(ROOT, "results", "official_split.json")))["chosen"]; EP, BS = 6, 16
def batch(b):
    n = max(len(ids[i]) for i in b); x = torch.full((len(b), n), tok.pad_token_id)
    for k, i in enumerate(b): x[k, :len(ids[i])] = torch.tensor(ids[i])
    return dict(input_ids=x.cuda(), attention_mask=(x != tok.pad_token_id).long().cuda())
def text_model(sd):
    torch.manual_seed(sd); np.random.seed(sd); m = AutoModelForSequenceClassification.from_pretrained(M, num_labels=5).cuda(); ps = list(m.parameters())
    opt = torch.optim.AdamW([dict(params=[p for p in ps if p.ndim > 1], weight_decay=.01), dict(params=[p for p in ps if p.ndim <= 1], weight_decay=0.)], lr=1e-5)
    N = EP * (len(ix["train"]) // BS); sch = get_linear_schedule_with_warmup(opt, N // 10, N); best = None
    def prob(i):
        m.eval(); o = []
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for k in range(0, len(i), 128): o.append(F.softmax(m(**batch(i[k:k + 128])).logits.float(), -1).cpu().numpy())
        return np.concatenate(o)
    for ep in range(EP):
        m.train(); pm = np.random.permutation(ix["train"])
        for k in range(0, len(pm) - BS + 1, BS):
            b = pm[k:k + BS]
            with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(m(**batch(b)).logits.float(), torch.as_tensor(y[b]).long().cuda(), label_smoothing=.05)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.); opt.step(); sch.step()
        pd_ = prob(ix["dev"]); s = sc(y[ix["dev"]], pd_.argmax(-1)); print("seed", sd, "epoch", ep + 1, "text dev", np.round(s, 2), flush=True)
        if best is None or s[2] > best[0]: best = (s[2], pd_, prob(ix["test"]))
    del m; torch.cuda.empty_cache(); return best[1:]
yd, ye = y[ix["dev"]], y[ix["test"]]; res, PD, PE = {}, [], []; W = np.arange(0, 1.01, .1)
for sd in range(int(sys.argv[1])):
    td, te = text_model(sd); sdv, ste = fit(T, V, to(y), to(y), to(yv), to(ix["train"]), to(au) if ua else None, 5, sd, steps, lr, [to(ix["dev"]), to(ix["test"])])
    PD.append((td, sdv)); PE.append((te, ste)); np.savez(os.path.join(ROOT, "results", f"ft_mmd_s{sd}.npz"), td=td, te=te, sd=sdv, se=ste)
def mix(p, q, a, b): return (1 - b) * ((1 - a) * p[1] + a * p[0]) + b * q
def report(n, ps): res[n] = [sc(ye, p.argmax(-1)) for p in ps]; print("TEST", n, np.mean(res[n], 0).round(2), "sd", np.std(res[n], 0).round(2), flush=True)
report("text only", [p[0] for p in PE]); report("student", [p[1] for p in PE])
for tag in ("none", "q8", "q3"):
    qd, qe = (np.zeros((len(yd), 5)), np.zeros((len(ye), 5))) if tag == "none" else (vlm[tag][ix["dev"]], vlm[tag][ix["test"]])
    g = max((np.mean([sc(yd, mix(p, qd, a, b).argmax(-1))[2] for p in PD]), a, b) for a in W for b in (W if tag != "none" else [0.]))
    print("dev choice", tag, np.round(g, 2)); report("student+text" + ("" if tag == "none" else "+" + tag), [mix(p, qe, g[1], g[2]) for p in PE])
    report("all seeds combined " + tag, [np.mean([mix(p, qe, g[1], g[2]) for p in PE], 0)])
json.dump(res, open(os.path.join(ROOT, "results", "ft_mmd.json"), "w"))
