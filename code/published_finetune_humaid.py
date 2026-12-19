"""Fine-tune RoBERTa-large on the official HumAID training split (ten classes, all events) and combine it with the VLM.
Epoch and VLM weight are chosen on the dev split; test is scored with the chosen epoch. Usage: published_finetune_humaid.py <seed>"""
import html, json, os, re, sys, time
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, M = os.path.join(ROOT, "data", "humaid"), os.path.join(ROOT, "models", os.environ.get("MODEL", "roberta-large"))
seed = int(sys.argv[1]); EPOCHS, BS, LR = int(os.environ.get("EPOCHS", 4)), 32, 1e-5
limit = int(os.environ.get("LIMIT", 0))
torch.manual_seed(seed); np.random.seed(seed); torch.backends.cuda.matmul.allow_tf32 = True


def clean(t):
    t = re.sub(r"https?://\S+", "", html.unescape(t)); t = re.sub(r"@\w+", "@user", t)
    return re.sub(r"\s+", " ", t).strip() or "."


r = []
for ev in sorted(os.listdir(H)):
    for s in ("train", "dev", "test"):
        f = os.path.join(H, ev, s + ".json")
        if os.path.exists(f):
            r += [(ev, s, str(o["tweet_id"]), clean(o["tweet_text"]), o["class_label"]) for o in json.load(open(f, encoding="utf-8"))]
df = pd.DataFrame(r, columns=["event", "split", "id", "text", "label"])
cl = sorted(df.label.unique()); y = df.label.map({c: i for i, c in enumerate(cl)}).values
ix = {s: np.where(df.split == s)[0] for s in ("train", "dev", "test")}
if limit:
    ix = {s: v[:limit] for s, v in ix.items()}
tok = AutoTokenizer.from_pretrained(M); ids = tok(df.text.tolist(), truncation=True, max_length=128)["input_ids"]
model = AutoModelForSequenceClassification.from_pretrained(M, num_labels=len(cl)).cuda()


def batch(b):
    n = max(len(ids[i]) for i in b); x = torch.full((len(b), n), tok.pad_token_id)
    for k, i in enumerate(b):
        x[k, :len(ids[i])] = torch.tensor(ids[i])
    return dict(input_ids=x.cuda(), attention_mask=(x != tok.pad_token_id).long().cuda())


def prob(idx):
    model.eval(); o = np.argsort([len(ids[i]) for i in idx]); P = np.zeros((len(idx), len(cl)), np.float32)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for k in range(0, len(o), 256):
            P[o[k:k + 256]] = F.softmax(model(**batch(idx[o[k:k + 256]])).logits.float(), -1).cpu().numpy()
    return P


def sc(a, p):
    return [100 * accuracy_score(a, p), 100 * f1_score(a, p, average="macro", zero_division=0), 100 * f1_score(a, p, average="weighted", zero_division=0)]


dec = [p for n, p in model.named_parameters() if p.ndim > 1]; nod = [p for n, p in model.named_parameters() if p.ndim <= 1]
opt = torch.optim.AdamW([dict(params=dec, weight_decay=0.01), dict(params=nod, weight_decay=0.0)], lr=LR)
steps = EPOCHS * (len(ix["train"]) // BS); sch = get_linear_schedule_with_warmup(opt, steps // 10, steps)
best, t0, st = None, time.time(), 0
for ep in range(EPOCHS):
    model.train(); pm = np.random.permutation(ix["train"])
    for k in range(0, len(pm) - BS + 1, BS):
        b = pm[k:k + BS]
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(model(**batch(b)).logits.float(), torch.as_tensor(y[b]).cuda(), label_smoothing=0.05)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); st += 1
        if st % 200 == 0:
            print(f"step {st}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    pd_ = prob(ix["dev"]); s = sc(y[ix["dev"]], pd_.argmax(-1)); print("epoch", ep + 1, "dev", np.round(s, 2), flush=True)
    if best is None or s[2] > best[0]:
        best = (s[2], ep + 1, pd_, prob(ix["test"]))
_, ep, pd_, pe = best
tag = ("_" + os.environ["MODEL"] if "MODEL" in os.environ else "") + ("_smoke" if limit else "")
np.savez(os.path.join(ROOT, "results", f"ft_hum_s{seed}{tag}.npz"), dev=pd_, test=pe, dev_ix=ix["dev"], test_ix=ix["test"], classes=np.array(cl).astype("U"))
print("TEST epoch", ep, "acc/macro/weighted", np.round(sc(y[ix["test"]], pe.argmax(-1)), 2))
e = df.event.values[ix["test"]]
pe_ev = [sc(y[ix["test"]][e == v], pe.argmax(-1)[e == v]) for v in sorted(set(e))]
print("TEST mean over events", np.round(np.mean(pe_ev, 0), 2))
