"""Zero-shot labelling of crisis posts with a vision-language model.

Usage: python vlm_label.py <dataset: mmd|hum> <mode: mm|text> <model_id> <tag> [limit]

The assistant turn is prefixed with '{"label": ' so that the first generated token is
the class digit; its probability over the seven digits is the confidence. The model
then continues with the evidence field. Output is appended to a JSONL file and the
run can be resumed.
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = re.compile(r"https?://\S+")

PROMPT = """You are classifying social media posts shared during a natural disaster for humanitarian response.

Post text: {TEXT}
Post image: {IMG}

Classes:
0 not_humanitarian: not related to the disaster, or no useful information for humanitarian response
1 infrastructure_damage: damage to buildings, roads, bridges, power lines, utilities or vehicles
2 affected_injured_dead: people affected, displaced, evacuated, injured or dead
3 missing_found: people missing or found
4 rescue_donation: rescue, volunteering, donation or relief efforts, or requests for urgent help
5 caution_advice: warnings, cautions or advice
6 other_relevant: other information relevant to the disaster, including sympathy and support

Return only JSON:
{{"label": <int>, "evidence": "<TEXT|IMAGE|BOTH|NEITHER>"}}
"evidence" states which part of the post supports the label."""
PREFIX = '{"label": '


def clean(t):
    return re.sub(r"\s+", " ", URL.sub("", t)).strip() or "(no text)"


def load_image(f, max_side=int(os.environ.get("MAXSIDE", "448"))):
    try:
        im = Image.open(f).convert("RGB")
    except Exception:
        im = Image.new("RGB", (336, 336), (127, 127, 127))
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.BICUBIC)
    if min(im.size) < 56:
        im = im.resize((max(56, im.size[0]), max(56, im.size[1])))
    return im


@torch.no_grad()
def main():
    dataset, mode, model_id, tag = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    bs = int(os.environ.get("BS", "16" if mode == "mm" else "64"))
    df = pd.read_pickle(os.path.join(ROOT, "data", "crisismmd_posts.pkl" if dataset == "mmd" else "humaid_posts.pkl"))
    out_path = os.path.join(ROOT, "results", f"vlm_{dataset}_{mode}_{tag}.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(l)["tweet_id"] for l in f if l.strip()}
    todo = df[~df["tweet_id"].isin(done)]
    if limit:
        todo = todo.sample(n=min(limit, len(todo)), random_state=0)
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if len(todo) == 0:
        return

    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
    digit_ids = []
    for d in "0123456":
        ids = tok.encode(d, add_special_tokens=False)
        assert len(ids) == 1, (d, ids)
        digit_ids.append(ids[0])
    digit_ids = torch.tensor(digit_ids, device="cuda")

    t0 = time.time()
    n_done = 0
    fout = open(out_path, "a", encoding="utf-8")
    if mode == "text":  # similar lengths per batch -> less padding
        todo = todo.iloc[todo["text"].str.len().argsort(kind="stable").values]
    rows = todo.to_dict("records")
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        texts, images = [], []
        for r in batch:
            content = []
            if mode == "mm":
                images.append(load_image(r["image_file"]))
                content.append({"type": "image"})
            content.append({"type": "text", "text": PROMPT.format(
                TEXT=clean(r["text"]), IMG="<attached>" if mode == "mm" else "(none)")})
            msgs = [{"role": "user", "content": content}]
            texts.append(proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + PREFIX)
        kw = dict(text=texts, padding=True, return_tensors="pt")
        if mode == "mm":
            kw["images"] = images
        inp = proc(**kw).to("cuda")
        gen = model.generate(**inp, max_new_tokens=12, do_sample=False,
                             output_scores=True, return_dict_in_generate=True)
        first = gen.scores[0].float()[:, digit_ids]
        probs = torch.softmax(first, dim=-1).cpu().numpy()
        seqs = gen.sequences[:, inp["input_ids"].shape[1]:]
        outs = tok.batch_decode(seqs, skip_special_tokens=True)
        for r, p, o in zip(batch, probs, outs):
            m = re.search(r"(TEXT|IMAGE|BOTH|NEITHER)", o.upper())
            fout.write(json.dumps({"tweet_id": r["tweet_id"], "label": int(p.argmax()),
                                   "conf": float(p.max()), "probs": [round(float(x), 5) for x in p],
                                   "evidence": m.group(1) if m else "NA", "raw": o}) + "\n")
        fout.flush()
        del gen, inp, first, seqs
        torch.cuda.empty_cache()
        n_done += len(batch)
        if (i // bs) % 20 == 0:
            el = time.time() - t0
            print(f"{n_done}/{len(rows)} {el:.0f}s {n_done/el:.2f} posts/s  ex: {outs[0]!r}", flush=True)
    el = time.time() - t0
    with open(out_path.replace(".jsonl", "_timing.json"), "a") as f:
        f.write(json.dumps({"n": n_done, "seconds": el, "bs": bs, "model": model_id}) + "\n")
    print("done", n_done, el)


if __name__ == "__main__":
    main()
