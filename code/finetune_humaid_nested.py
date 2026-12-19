"""HumAID version (five folds of events, evs[f::5]) of finetune_crisismmd_nested.py, itself a variant of finetune_crisismmd.py for the nested rule and extra seeds. Same model and settings (RoBERTa-large, 3 epochs,
lr 1e-5, batch 32, max length 128, label smoothing 0.05).
Usage: finetune_humaid_nested.py <test fold 0-4> <held fold 0-4 or -1> <seed>
  held = -1 : train on all events but the test event, score the test event (extra seed of ft_mmd_unseen).
  held >= 0 : train on all events but the test AND the held event, score the held event. These are the past-event
              predictions the trust rule for the test event is learned from, made without ever seeing the test event."""
import os, re, html, sys, time
import numpy as np, torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from replay import load, ROOT
fold, held, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); BS, EP, LR = 32, 3, 1e-5
torch.manual_seed(seed); np.random.seed(seed)
out = os.path.join(ROOT, "results", f"ft_hum_nest_e{fold}_o{held}.npz" if held >= 0 else f"ft_hum_unseen_s{seed}_f{fold}.npz")
if os.path.exists(out): print("exists", out); sys.exit()
df = load("hum")[0]; tc = [c for c in ("text", "tweet_text") if c in df.columns][0]
clean = lambda t: re.sub(r"\s+", " ", re.sub(r"@\w+", "@user", re.sub(r"https?://\S+", "", html.unescape(str(t))))).strip() or "."
evs = sorted(df.event.unique()); out_ev = evs[fold::5] + (evs[held::5] if held >= 0 else [])
te = np.where(df.event.isin(evs[held::5] if held >= 0 else evs[fold::5]))[0]; tr = np.where(~df.event.isin(out_ev))[0]; y = df.y.values
print("score fold", held if held >= 0 else fold, "excluded", out_ev, "train", len(tr), flush=True)
M = os.path.join(ROOT, "models", "roberta-large"); tok = AutoTokenizer.from_pretrained(M); ids = tok([clean(t) for t in df[tc]], truncation=True, max_length=128)["input_ids"]
net = AutoModelForSequenceClassification.from_pretrained(M, num_labels=7).cuda()
def batch(b):
    n = max(len(ids[i]) for i in b); x = torch.full((len(b), n), tok.pad_token_id)
    for k, i in enumerate(b): x[k, :len(ids[i])] = torch.tensor(ids[i])
    return dict(input_ids=x.cuda(), attention_mask=(x != tok.pad_token_id).long().cuda())
net.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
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
np.savez(out, idx=o, P=np.concatenate(P)); print("saved", len(o), "posts", out, f"{time.time()-t0:.0f}s")
