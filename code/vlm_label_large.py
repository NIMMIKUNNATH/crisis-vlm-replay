"""Zero-shot labelling with a GGUF vision-language model through a local llama-server (same prompt, prefix and class digits as vlm_label.py).
Class probabilities = renormalised probabilities of the digits 0-6 as first answer token. Resumable.
Usage: vlm_label_large.py <mmd|hum> <mm|text> <tag> <port> [dev]   (served by Ollama; the tag is the Ollama model name)   (dev = only CrisisMMD posts of the official dev split, for model choice)"""
import base64, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from vlm_label import PROMPT, PREFIX, ROOT, clean, load_image
ds, mode, tag, port = sys.argv[1:5]; dev = len(sys.argv) > 5; U = f"http://127.0.0.1:{port}"
df = pd.read_pickle(os.path.join(ROOT, "data", "crisismmd_posts.pkl" if ds == "mmd" else "humaid_posts.pkl"))
if dev:
    d = pd.read_csv(os.path.join(ROOT, "data", "crisismmd_splits", "crisismmd_datasplit_all", "task_humanitarian_text_img_dev.tsv"), sep="\t", dtype=str, quoting=3); df = df[df.tweet_id.isin(set(d.tweet_id))]
out = os.path.join(ROOT, "results", f"vlm_{ds}_{mode}_{tag}{'_dev' if dev else ''}.jsonl"); done = set()
if os.path.exists(out): done = {json.loads(l)["tweet_id"] for l in open(out, encoding="utf-8") if l.strip()}
rows = df[~df.tweet_id.isin(done)].to_dict("records"); print(len(done), "done", len(rows), "to do", flush=True)


def ask(r):
    c = []
    if mode == "mm":
        b = io.BytesIO(); load_image(r["image_file"]).save(b, "PNG"); c.append(dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(b.getvalue()).decode())))
    c.append(dict(type="text", text=PROMPT.format(TEXT=clean(r["text"]), IMG="<attached>" if mode == "mm" else "(none)")))
    body = dict(model=tag, reasoning_effort="none", messages=[dict(role="user", content=c), dict(role="assistant", content=PREFIX)], max_tokens=1, temperature=0, logprobs=True, top_logprobs=20)
    for k in range(4):
        try:
            j = requests.post(U + "/v1/chat/completions", json=body, timeout=300).json(); top = j["choices"][0]["logprobs"]["content"][0]["top_logprobs"]; break
        except Exception as e:
            if k == 3: raise
            time.sleep(3)
    p = np.zeros(7)
    for t in top:
        s = t["token"].strip()
        if s in set("0123456"): p[int(s)] += np.exp(t["logprob"])
    m = p.sum(); p = p / m if m > 0 else np.full(7, 1 / 7)
    return dict(tweet_id=r["tweet_id"], label=int(p.argmax()), conf=float(p.max()), probs=[round(float(x), 5) for x in p], evidence="NA", digit_mass=round(float(m), 4))


t0 = time.time(); n = 0
with ThreadPoolExecutor(int(os.environ.get("PAR", 4))) as ex, open(out, "a", encoding="utf-8") as f:
    for o in ex.map(ask, rows):
        f.write(json.dumps(o) + "\n"); n += 1
        if n % 100 == 0: f.flush(); print(f"{n}/{len(rows)} {n/(time.time()-t0):.2f} posts/s digit mass {o['digit_mass']}", flush=True)
print("finished", n, round(time.time() - t0), "s")
