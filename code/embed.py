"""Pre-compute frozen SigLIP 2 So400m text and image embeddings."""
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "siglip2")  # google/siglip2-so400m-patch14-384
URL = re.compile(r"https?://\S+")


def clean(t):
    t = URL.sub("", t)
    return re.sub(r"\s+", " ", t).strip() or "."


@torch.no_grad()
def main():
    dev = "cuda"
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev).eval()
    proc = AutoProcessor.from_pretrained(MODEL)

    def text_emb(texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = [clean(t).lower() for t in texts[i:i + bs]]
            inp = proc(text=b, padding="max_length", max_length=64, truncation=True,
                       return_tensors="pt").to(dev)
            e = model.get_text_features(**inp)
            e = getattr(e, "pooler_output", e)
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
            if i % (bs * 40) == 0:
                print("text", i, len(texts), flush=True)
        return np.concatenate(out)

    def img_emb(files, bs=16):
        out = []
        for i in range(0, len(files), bs):
            ims = []
            for f in files[i:i + bs]:
                try:
                    ims.append(Image.open(f).convert("RGB"))
                except Exception as ex:  # unreadable file -> grey image
                    print("bad image", f, ex, flush=True)
                    ims.append(Image.new("RGB", (384, 384), (127, 127, 127)))
            inp = proc(images=ims, return_tensors="pt").to(dev)
            e = model.get_image_features(pixel_values=inp["pixel_values"].half())
            e = getattr(e, "pooler_output", e)
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
            if i % (bs * 20) == 0:
                print("image", i, len(files), flush=True)
        return np.concatenate(out)

    mmd = pd.read_pickle(os.path.join(ROOT, "data", "crisismmd_posts.pkl"))
    hum = pd.read_pickle(os.path.join(ROOT, "data", "humaid_posts.pkl"))
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "mmd"):
        np.save(os.path.join(ROOT, "data", "mmd_text_emb.npy"), text_emb(mmd["text"].tolist()))
        np.save(os.path.join(ROOT, "data", "mmd_image_emb.npy"), img_emb(mmd["image_file"].tolist()))
    if which in ("all", "hum"):
        np.save(os.path.join(ROOT, "data", "hum_text_emb.npy"), text_emb(hum["text"].tolist()))
    print("done")


if __name__ == "__main__":
    main()
