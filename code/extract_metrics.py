"""Turn replay pickles into one long table of metrics: results/metrics_<dataset>.csv"""
import os
import sys

import numpy as np
import pandas as pd

from metrics import ROOT, load_suite, mcp_rate, mf1, pooled, ttu
from replay import load

SFX = os.environ.get("SFX", "")
HS = (6, 12, 24, 48, 168)
BINS = ((0, 6), (6, 24), (24, 72), (72, 168))
TAUS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)


def metrics(y, pred, hours, classes, ref_pred):
    d = {f"F{H}": pooled(y, pred, hours, H, classes) for H in HS}
    for lo, hi in BINS:
        d[f"Fbin{lo}_{hi}"] = pooled(y, pred, hours, hi, classes, lo)
        d[f"nbin{lo}_{hi}"] = int(((hours >= lo) & (hours < hi)).sum())
    d["acc168"] = 100 * float((y == pred).mean())
    for H in (24, 168):
        d[f"mcp_share{H}"], d[f"mcp_per_h{H}"] = mcp_rate(y, pred, hours, H)
    if ref_pred is not None:
        for rho in (0.8, 0.9, 0.95, 1.0):
            d[f"TTU{rho}"] = ttu(y, pred, ref_pred, hours, classes, rho)
    return d


def main(dataset):
    df, _, _, vlm = load(dataset)
    alt = None
    rows, curves = [], []
    for suite in ("main", "budget", "noise", "cost", "ablate", "vlm2", "share", "base"):
        res = load_suite(dataset, suite)
        if not res:
            continue
        if suite == "main":
            refs = {k: {m: P.astype(np.float32).argmax(-1) for m, P in r["ref"].items()} for k, r in res.items()}
        for (ev, seed), r in res.items():
            y, hours, idx = r["y"], r["hours"], r["idx"]
            classes = sorted(np.unique(df["y"].values[df["event"].values == ev]).tolist())
            base = dict(dataset=dataset, suite=suite, event=ev, etype=df["etype"].values[idx[0]], seed=seed, n=len(y))
            ref = refs.get((ev, seed), {})

            def add(name, mod, pred, extra=None, curve=False):
                d = dict(base, run=name, mod=mod, **metrics(y, pred, hours, classes, ref.get(mod)))
                d.update(extra or {})
                rows.append(d)
                if curve:
                    for H in list(range(1, 25)) + list(range(26, 49, 2)) + list(range(54, 169, 6)):
                        curves.append(dict(dataset=dataset, event=ev, seed=seed, run=name, mod=mod, H=H,
                                           F=pooled(y, pred, hours, H, classes), n=int((hours < H).sum())))

            if suite == "main":
                for mod, rp in ref.items():
                    add("reference", mod, rp, curve=True)
                    if mod in vlm:
                        add("vlm_only", mod, vlm[mod]["label"][idx], dict(vlm_share=100.0), curve=True)
            for name, run in r["runs"].items():
                parts = name.split("|")
                sysname, mod = parts[0], parts[1]
                cfg = run["cfg"]
                P = run["P"].astype(np.float32)
                pred = P.argmax(-1)
                extra = dict(B=cfg["B"], Bfrac=cfg.get("Bfrac"), eps=cfg["eps"], tau=cfg["tau"], vlm_mode=cfg["vlm_mode"], alpha=cfg["alpha"],
                             beta=cfg["beta"], n_verified=int(run["verified"].sum()),
                             vlm_share=100 * float(run["vlm_called"].mean()), variant="|".join(parts[2:]))
                add(sysname, mod, pred, extra, curve=(suite == "main"))
                if sysname == "full" and mod in vlm and cfg.get("vlm", "main") == "main":
                    vl, vp = vlm[mod]["label"][idx], vlm[mod]["probs"][idx]
                    conf = P.max(-1)
                    taus = TAUS if suite == "main" else (cfg["tau"],)
                    for tau in taus:
                        d = conf < tau
                        e2 = dict(extra, tau=tau, defer_share=100 * float(d.mean()))
                        add("full_route_replace", mod, np.where(d, vl, pred), e2,
                            curve=(suite == "main" and tau == cfg["tau"]))
                        ens = (0.5 * P + 0.5 * vp).argmax(-1)
                        add("full_route_ensemble", mod, np.where(d, ens, pred), e2,
                            curve=(suite == "main" and tau == cfg["tau"]))
    out = pd.DataFrame(rows)
    out.to_csv(f"{ROOT}/results/metrics_{dataset}{SFX}.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{ROOT}/results/curves_{dataset}{SFX}.csv", index=False)
    print(dataset, len(out), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
