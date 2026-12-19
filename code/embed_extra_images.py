"""SigLIP 2 embeddings of the CrisisMMD images that are not the first image of a tweet (needed for the official split)."""
import os
import numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoModel, AutoProcessor
from published_crisismmd import D, IMG, ROOT
M = os.path.join(ROOT, "models", "siglip2"); dev = os.environ.get("DEV", "cuda")
df = pd.concat([pd.read_csv(D % s, sep="\t", dtype=str, quoting=3, keep_default_na=False) for s in ("train", "dev", "test")])
known = set(pd.read_pickle(os.path.join(ROOT, "data", "crisismmd_posts.pkl")).image_id)
df = df[~df.image_id.isin(known)].drop_duplicates("image_id"); print(len(df), "images", flush=True)
model = AutoModel.from_pretrained(M, torch_dtype=torch.float16).to(dev).eval(); proc = AutoProcessor.from_pretrained(M); out = []
with torch.no_grad():
    for i in range(0, len(df), 16):
        ims = [Image.open(os.path.join(IMG, f)).convert("RGB") for f in df.image.iloc[i:i + 16]]
        e = model.get_image_features(pixel_values=proc(images=ims, return_tensors="pt").to(dev)["pixel_values"].half())
        e = getattr(e, "pooler_output", e)
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy().astype(np.float16))
np.savez(os.path.join(ROOT, "data", "mmd_extra_image_emb.npz"), ids=df.image_id.values.astype("U"), emb=np.concatenate(out)); print("done")
