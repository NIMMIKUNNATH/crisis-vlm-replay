"""Paired bootstrap for differences in first-week macro-F1 and missed critical posts.

Posts are resampled within each event (the same resample for all systems and seeds); a second
interval also resamples the events. Usage: python bootstrap.py <mmd|hum> [n_boot]
Environment: OUT (replay folder), VLM_TAG, SFX (suffix of the output file).
"""
import json
import os
import sys

import numpy as np

from metrics import CRIT, ROOT, load_suite
from replay import load

K = 7
TAU = 0.7
PAIRS = [("human_only", "past_only"), ("full", "human_only"), ("vlm_random", "human_only"),
         ("vlm_uncert", "vlm_random"), ("full", "vlm_random"), ("route_replace", "human_only"),
         ("route_ensemble", "human_only"), ("route_ensemble", "vlm_only"), ("vlm_only", "human_only"),
         ("vlm_only", "past_only"), ("route_ensemble", "past_only"), ("reference", "route_ensemble")]


def f1(y, p, classes):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K).astype(np.float64)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1)
    f = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return 100 * f[classes].mean()


def mcp(y, p):
    m = np.isin(y, CRIT)
    return 100 * (m & ~np.isin(p, CRIT)).sum() / max(1, m.sum())


def main(dataset, nb):
    df, _, _, vlm = load(dataset)
    mod = "mm" if dataset == "mmd" else "text"
    res = load_suite(dataset, "main")
    events = sorted({e for e, _ in res})
    preds, ys, cls = {}, {}, {}
    for ev in events:
        seeds = sorted(s for e, s in res if e == ev)
        r0 = res[(ev, seeds[0])]
        idx, ys[ev] = r0["idx"], r0["y"].astype(np.int64)
        cls[ev] = sorted(np.unique(df["y"].values[df["event"].values == ev]).tolist())
        d = {}
        for s in seeds:
            r = res[(ev, s)]
            for sysname in ("past_only", "human_only", "vlm_random", "vlm_uncert", "full"):
                d.setdefault(sysname, []).append(r["runs"][f"{sysname}|{mod}"]["P"].astype(np.float32).argmax(-1))
            d.setdefault("reference", []).append(r["ref"][mod].astype(np.float32).argmax(-1))
            if mod in vlm:
                P = r["runs"][f"full|{mod}"]["P"].astype(np.float32)
                pred, defer = P.argmax(-1), P.max(-1) < TAU
                vl, vp = vlm[mod]["label"][idx], vlm[mod]["probs"][idx]
                d.setdefault("route_replace", []).append(np.where(defer, vl, pred))
                d.setdefault("route_ensemble", []).append(np.where(defer, (0.5 * P + 0.5 * vp).argmax(-1), pred))
        if mod in vlm:
            d["vlm_only"] = [vlm[mod]["label"][idx]]
        preds[ev] = {k: np.stack(v).astype(np.int64) for k, v in d.items()}
    systems = sorted(preds[events[0]])
    rng = np.random.default_rng(0)

    def stat(ev, sel, fn):
        y = ys[ev][sel]
        return {s: np.mean([fn(y, p[sel]) for p in preds[ev][s]]) for s in systems}

    out = {"n_events": len(events), "n_seeds": int(max(len(v["full"]) for v in preds.values())), "n_boot": nb}
    for metric, fn_of in (("F168", lambda ev: (lambda y, p: f1(y, p, cls[ev]))), ("MCP", lambda ev: mcp)):
        point = {ev: stat(ev, np.arange(len(ys[ev])), fn_of(ev)) for ev in events}
        boots = {ev: [] for ev in events}
        for ev in events:
            n = len(ys[ev])
            for _ in range(nb):
                boots[ev].append(stat(ev, rng.integers(0, n, n), fn_of(ev)))
        ev_draws = rng.integers(0, len(events), (nb, len(events)))
        for a, b in PAIRS:
            if a not in systems or b not in systems:
                continue
            diff = np.array([point[ev][a] - point[ev][b] for ev in events])
            bd = np.array([[boots[ev][i][a] - boots[ev][i][b] for i in range(nb)] for ev in events])  # events x nb
            post = bd.mean(0)
            two = np.array([bd[ev_draws[i], i].mean() for i in range(nb)])
            out[f"{metric}|{a}|{b}"] = dict(
                diff=float(diff.mean()), wins=int((diff > 0).sum()),
                ci_post=[float(np.percentile(post, 2.5)), float(np.percentile(post, 97.5))],
                ci_two=[float(np.percentile(two, 2.5)), float(np.percentile(two, 97.5))])
        out[f"{metric}|mean"] = {s: float(np.mean([point[ev][s] for ev in events])) for s in systems}
    path = os.path.join(ROOT, "results", f"boot_{dataset}{os.environ.get('SFX', '')}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        if "|" in k and "mean" not in k:
            print(f"{k:42s} {v['diff']:+.2f} wins {v['wins']}/{len(events)}  post [{v['ci_post'][0]:+.2f}, {v['ci_post'][1]:+.2f}]"
                  f"  two-level [{v['ci_two'][0]:+.2f}, {v['ci_two'][1]:+.2f}]")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
