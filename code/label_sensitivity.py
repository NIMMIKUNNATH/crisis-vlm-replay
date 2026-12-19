"""Sensitivity of the conclusions to the post-level label of CrisisMMD (models unchanged, trained with the fused label):
the same predictions are scored against (a) the fused label, (b) ties broken towards the image, (c) image label when both
modalities are humanitarian but differ, (d) the text label, (e) the image label, (f) a candidate set (a prediction is correct
if it matches either modality's label), and separately on posts whose two labels agree / disagree. Also counts confidence
ties and 'don't know or can't judge' labels."""
import os, numpy as np, pandas as pd
from metrics import load_suite, mf1
import prepare_data as PD
exec(open("rq5_common.py").read().split("# ---- methods")[0])
exec("def _m():\n" + "\n".join("    " + l for l in open("rq5_common.py").read().split("# ---- methods: fit(P,Q,y,ev) -> function(P,Q,ui) -> (answer, called)")[1].split("METHODS = dict")[0].splitlines()) + "\n    return m_rule, m_stack")
m_rule, m_stack = _m()
# raw confidences and don't-know labels, aligned to the post table by tweet id
raw = []
for e in PD.MMD_TYPE:
    d = pd.read_csv(os.path.join(PD.MMD, "annotations", f"{e}_final_data.tsv"), sep="\t", dtype={"tweet_id": str, "image_id": str}, quoting=3, encoding="utf-8", keep_default_na=False)
    raw.append(d)
raw = pd.concat(raw); raw["img_idx"] = raw.image_id.str.split("_").str[1].astype(int); raw = raw.sort_values(["tweet_id", "img_idx"]).drop_duplicates("tweet_id").set_index("tweet_id")
r = raw.loc[df.tweet_id.astype(str)]
tc = pd.to_numeric(r.text_human_conf, errors="coerce").fillna(pd.to_numeric(r.text_info_conf, errors="coerce")).fillna(0).values
ic = pd.to_numeric(r.image_human_conf, errors="coerce").fillna(pd.to_numeric(r.image_info_conf, errors="coerce")).fillna(0).values
yt, yi = df.y_text.values, df.y_image.values; both = (yt != yi) & (yt > 0) & (yi > 0)
print("posts", len(df), "agree", (yt == yi).sum(), "one humanitarian", ((yt == 0) ^ (yi == 0)).sum(), "both humanitarian, differ", both.sum(), "of which confidence ties", (both & (tc == ic)).sum())
print("don't know / can't judge: text", (r.text_human == "dont_know_or_cant_judge").sum(), "image", (r.image_human == "dont_know_or_cant_judge").sum())
TG = {"fused": y, "ties to image": np.where(both & (tc == ic), yi, y), "image when both differ": np.where(both, yi, y), "text label": yt, "image label": yi}
def score(target_name, yy, p, sub):
    if target_name == "candidate set": t = np.where((p == yt[sub]) | (p == yi[sub]), p, y[sub]); return t
    return yy
# ---- replay predictions (ten seeds)
rows = []
from replay import load as rload
_, _, _, vl = rload("mmd"); VLab, VPr = vl["mm"]["label"], vl["mm"]["probs"]
for (e, seed), rr in load_suite("mmd", "main").items():
    idx = rr["idx"]; full = rr["runs"]["full|mm"]; P = full["P"].astype(np.float32); d = P.max(-1) < .7
    S = {"Past-only": rr["runs"]["past_only|mm"]["P"].astype(np.float32).argmax(-1), "VLM-only": VLab[idx], "Human-only": rr["runs"]["human_only|mm"]["P"].astype(np.float32).argmax(-1),
         "Full": P.argmax(-1), "Full + routing": np.where(d, (.5 * P + .5 * VPr[idx]).argmax(-1), P.argmax(-1)), "Reference": rr["ref"]["mm"].astype(np.float32).argmax(-1)}
    for nm, p in S.items():
        for tn in list(TG) + ["candidate set"]:
            t = score(tn, TG.get(tn), p, idx) if tn == "candidate set" else TG[tn][idx]; cl = sorted(set(TG["fused"][df.event.values == e]) | set(t))
            rows.append(dict(part="replay", sys=nm, target=tn, event=e, seed=seed, F=mf1(t, p, cl)))
        ag = yt[idx] == yi[idx]; cl = sorted(set(y[df.event.values == e]))
        rows.append(dict(part="replay", sys=nm, target="agreeing posts", event=e, seed=seed, F=mf1(y[idx][ag], p[ag], cl)))
        rows.append(dict(part="replay", sys=nm, target="disagreeing posts", event=e, seed=seed, F=mf1(y[idx][~ag], p[~ag], cl)))
# ---- RQ5 predictions (nested, 3 seeds, Qwen3-VL)
Q = load("mmd", "q3")[3]["mm"]["probs"].astype(np.float32)
for e in range(E):
    Pp = PAST[e]; up = Pp.max(-1) < .7; j = np.concatenate([I[o][up[I[o]]] for o in range(E) if o != e]); i = I[e]
    fr, fs = m_rule(Pp[j], Q[j], y[j], ev[j]), m_stack(Pp[j], Q[j], y[j], ev[j])
    for si, P in enumerate(SEEDS):
        ui = P[i].max(-1) < .7; a = P[i].argmax(-1)
        S = {"Small model": a, "Average": np.where(ui, (P[i] + Q[i]).argmax(-1), a), "Stacking": fs(P[i], Q[i], ui)[0], "Trust rule": fr(P[i], Q[i], ui)[0]}
        for nm, p in S.items():
            for tn in list(TG) + ["candidate set"]:
                t = score(tn, None, p, i) if tn == "candidate set" else TG[tn][i]; cl = sorted(set(TG["fused"][ev == evs[e]]) | set(t))
                rows.append(dict(part="rq5", sys=nm, target=tn, event=evs[e], seed=si, F=mf1(t, p, cl)))
            ag = yt[i] == yi[i]; cl = C[e]
            rows.append(dict(part="rq5", sys=nm, target="agreeing posts", event=evs[e], seed=si, F=mf1(y[i][ag], p[ag], cl)))
            rows.append(dict(part="rq5", sys=nm, target="disagreeing posts", event=evs[e], seed=si, F=mf1(y[i][~ag], p[~ag], cl)))
R = pd.DataFrame(rows); R.to_csv("../results/label_sens.csv", index=False)
pd.set_option("display.width", 250)
for part in ("replay", "rq5"):
    g = R[R.part == part].groupby(["target", "sys", "event"]).F.mean().groupby(["target", "sys"]).mean().unstack().round(1); print("\n", part); print(g)
print("posts in first week agreeing:", int((yt == yi)[df.hour.values < 168].sum()), "disagreeing:", int((yt != yi)[df.hour.values < 168].sum()))
