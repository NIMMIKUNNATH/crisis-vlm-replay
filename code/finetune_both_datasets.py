"""Small model trained on ALL past disasters of both datasets (CrisisMMD + HumAID), scored on one unseen CrisisMMD event.
The same disaster is removed from HumAID too, as are posts with the same id or text as a test post; caution-and-advice is mapped to other relevant
(CrisisMMD has no such class). Settings as finetune_crisismmd.py. Usage: finetune_both_datasets.py <fold 0-6>"""
import os, re, html, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from replay import load, ROOT
fold = int(sys.argv[1]); BS, EP, LR = 32, 3, 1e-5; torch.manual_seed(fold); np.random.seed(fold)
A, B = load("mmd")[0], load("hum")[0]; import pandas as pd
TWIN = dict(hurricane_harvey="hurricane_harvey_2017", hurricane_irma="hurricane_irma_2017", hurricane_maria="hurricane_maria_2017", mexico_earthquake="puebla_mexico_earthquake_2017", srilanka_floods="srilanka_floods_2017")
B = B.copy(); B["y"] = B.y.replace(5, 6); A["src"], B["src"] = 0, 1; nA = len(A); df = pd.concat([A, B], ignore_index=True); tc = [c for c in ("text", "tweet_text") if c in df.columns][0]
clean = lambda t: re.sub(r"\s+", " ", re.sub(r"@\w+", "@user", re.sub(r"https?://\S+", "", html.unescape(str(t))))).strip() or "."
evs = sorted(A.event.unique()); assert set(TWIN) <= set(evs) and set(TWIN.values()) <= set(B.event); te = np.where((df.src == 0) & (df.event == evs[fold]))[0]; y = df.y.values
tx = np.array([clean(t).lower() for t in df[tc]]); bad = (df.event.isin([evs[fold], TWIN.get(evs[fold], "-")]) | df.tweet_id.astype(str).isin(set(df.tweet_id.astype(str).values[te])) | np.isin(tx, list(set(tx[te]) - {"."}))).values
tr = np.where(~bad)[0]; print(evs[fold], "test", len(te), "train CrisisMMD", (tr < nA).sum(), "HumAID", (tr >= nA).sum(), flush=True)
M = os.path.join(ROOT, "models", "roberta-large"); tok = AutoTokenizer.from_pretrained(M); ids = tok([clean(t) for t in df[tc]], truncation=True, max_length=128)["input_ids"]
net = AutoModelForSequenceClassification.from_pretrained(M, num_labels=7).cuda()
def batch(b):
    n = max(len(ids[i]) for i in b); x = torch.full((len(b), n), tok.pad_token_id)
    for k, i in enumerate(b): x[k, :len(ids[i])] = torch.tensor(ids[i])
    return dict(input_ids=x.cuda(), attention_mask=(x != tok.pad_token_id).long().cuda())
net.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))  # same gradients, less memory
ps = list(net.parameters()); opt = torch.optim.AdamW([dict(params=[p for p in ps if p.ndim > 1], weight_decay=.01), dict(params=[p for p in ps if p.ndim <= 1], weight_decay=0.)], lr=LR)
N = EP * (len(tr) // BS); sch = get_linear_schedule_with_warmup(opt, N // 10, N); t0 = time.time(); st = 0; net.train()
for _ in range(EP):
    pm = np.random.permutation(tr)
    for k in range(0, len(pm) - BS + 1, BS):
        b = pm[k:k + BS]
        with torch.autocast("cuda", torch.bfloat16): loss = F.cross_entropy(net(**batch(b)).logits.float(), torch.as_tensor(y[b]).long().cuda(), label_smoothing=.05)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.); opt.step(); sch.step(); st += 1
        if st % 200 == 0: print(f"step {st}/{N} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
net.eval(); o = te[np.argsort([len(ids[i]) for i in te])]; P = []
with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
    for k in range(0, len(o), 256): P.append(F.softmax(net(**batch(o[k:k + 256])).logits.float(), -1).cpu().numpy())
np.savez(os.path.join(ROOT, "results", f"ft_both_unseen_f{fold}.npz"), idx=o, P=np.concatenate(P)); print("saved", len(o), "posts", evs[fold])
