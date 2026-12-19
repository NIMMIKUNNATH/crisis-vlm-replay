"""Tables (LaTeX + text summary) and figures from results/metrics_*.csv and curves_*.csv."""
import json
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "grid.color": "#e7e7e7",
                     "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.6,
                     "lines.markersize": 4.5})

NAMES = {"past_only": "Past-only", "vlm_only": "VLM-only", "human_only": "Human-only",
         "vlm_random": "VLM + random verification", "vlm_uncert": "VLM + uncertainty verification",
         "full": "Full framework (student)", "full_route_replace": "Full framework + routing (VLM answer)",
         "full_route_ensemble": "Full framework + routing (ensemble)", "reference": "In-event reference"}
ORDER = ["past_only", "vlm_only", "human_only", "vlm_random", "vlm_uncert", "full",
         "full_route_replace", "full_route_ensemble"]
STYLE = {"past_only": ("#257de0", "o", "-"), "vlm_only": ("#f47230", "s", "-"), "human_only": ("#00b894", "^", "-"),
         "vlm_random": ("#f2a600", "D", "-"), "vlm_uncert": ("#ee7fac", "v", "-"), "full": ("#008a17", "P", "-"),
         "full_route_replace": ("#6a4ce2", "X", "--"), "full_route_ensemble": ("#6a4ce2", "X", "-"),
         "reference": ("#666666", None, ":")}
S = {}  # numbers quoted in the text


def ev_mean(d, col):
    """Mean over seeds within event -> Series indexed by event."""
    return d.groupby("event")[col].mean()


def fmt(x, nd=1):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def pval(a, b):
    a, b = a.align(b, join="inner")
    if len(a) < 5 or np.allclose(a.values, b.values):
        return np.nan
    return float(wilcoxon(a.values, b.values).pvalue)


def default_rows(m, tau=0.7):
    d = m[(m.suite == "main")]
    keep = ~d.run.isin(["full_route_replace", "full_route_ensemble"]) | np.isclose(d.tau, tau)
    return d[keep]


def main_table(m, dataset, mods):
    d = default_rows(m)
    lines, summ = [], {}
    for run in ORDER + ["reference"]:
        cells = []
        for mod in mods:
            x = d[(d.run == run) & (d["mod"] == mod)]
            if x.empty:
                cells += ["--"] * 4
                continue
            f6, f24, f168 = (ev_mean(x, c) for c in ("F6", "F24", "F168"))
            t = x.groupby("event")["TTU0.95"].median() if "TTU0.95" in x and x["TTU0.95"].notna().any() else None
            reached = "--" if t is None else f"{int(np.isfinite(t).sum())}/{len(t)}"
            cells += [fmt(f6.mean()), fmt(f24.mean()), fmt(f168.mean()), reached]
            summ[f"{run}|{mod}"] = dict(F6=f6.mean(), F24=f24.mean(), F168=f168.mean(),
                                        F168_sd=f168.std(), ttu95_reached=reached,
                                        ttu95_median=None if t is None else float(np.median(np.where(np.isfinite(t), t, 999))))
        lines.append(f"{NAMES[run]} & " + " & ".join(cells) + r" \\")
        if run in ("full_route_ensemble",):
            lines.append(r"\midrule")
    S[f"main_{dataset}"] = summ
    # significance: full (student) and routed-ensemble against each baseline, per modality
    sig = {}
    for mod in mods:
        for a in ("full", "full_route_ensemble", "human_only"):
            for b in ("past_only", "vlm_only", "human_only", "vlm_random", "vlm_uncert", "full"):
                if a == b:
                    continue
                for col in ("F24", "F168"):
                    xa = ev_mean(d[(d.run == a) & (d["mod"] == mod)], col)
                    xb = ev_mean(d[(d.run == b) & (d["mod"] == mod)], col)
                    if len(xa) and len(xb):
                        sig[f"{a} vs {b}|{mod}|{col}"] = dict(diff=float((xa - xb).mean()), p=pval(xa, xb),
                                                              wins=int((xa > xb).sum()), n=int(len(xa)))
    S[f"sig_{dataset}"] = sig
    with open(os.path.join(ROOT, "paper", f"table_main_{dataset}.tex"), "w") as f:
        f.write("\n".join(lines))
    return lines


def per_event_table(m, dataset, mod):
    d = default_rows(m)
    d = d[d["mod"] == mod]
    runs = ["past_only", "vlm_only", "human_only", "vlm_random", "vlm_uncert", "full", "full_route_ensemble", "reference"]
    piv = d[d.run.isin(runs)].groupby(["event", "run"])["F168"].mean().unstack()[runs]
    piv24 = d[d.run.isin(runs)].groupby(["event", "run"])["F24"].mean().unstack()[runs]
    n = d.groupby("event")["n"].first()
    lines = []
    for ev in piv.index:
        lines.append(ev.replace("_", " ") + f" & {int(n[ev])} & " + " & ".join(
            f"{fmt(piv24.loc[ev, r])}/{fmt(piv.loc[ev, r])}" for r in runs) + r" \\")
    with open(os.path.join(ROOT, "paper", f"table_events_{dataset}_{mod}.tex"), "w") as f:
        f.write("\n".join(lines))
    S[f"events_{dataset}_{mod}"] = {ev: {r: [float(piv24.loc[ev, r]), float(piv.loc[ev, r])] for r in runs} for ev in piv.index}
    # by disaster type
    et = d[d.run.isin(runs)].groupby(["etype", "event", "run"])["F168"].mean().groupby(["etype", "run"]).mean().unstack()
    S[f"etype_{dataset}_{mod}"] = {k: {r: float(v) for r, v in row.items()} for k, row in et.iterrows()}


def fig_curves(panels, fname):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 2.9), squeeze=False)
    for ax, (title, c, mod) in zip(axes[0], panels):
        c = c[c["mod"] == mod]
        for run in ["past_only", "vlm_only", "human_only", "vlm_random", "vlm_uncert", "full", "full_route_ensemble", "reference"]:
            x = c[c.run == run]
            if x.empty:
                continue
            g = x.groupby(["H", "event"])["F"].mean().groupby("H").mean()
            col, mk, ls = STYLE[run]
            ax.plot(g.index, g.values, color=col, ls=ls, marker=mk, markevery=[5, 11, 23, 35, len(g) - 1] if mk else None,
                    label=NAMES[run], lw=1.2 if run == "reference" else 1.6)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 6, 12, 24, 48, 168])
        ax.set_xticklabels(["1", "3", "6", "12", "24", "48", "168"])
        ax.set_xlim(2, 168)
        ax.set_xlabel("Hours since first post, $H$")
        ax.set_ylabel("Macro-F1 over first $H$ hours (%)")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.grid(axis="y")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight"); fig.savefig(os.path.join(OUT, fname.replace(".pdf", ".png")), dpi=170, bbox_inches="tight")
    plt.close(fig)


def fig_budget(m, fname, mod, title):
    runs = ["human_only", "vlm_random", "vlm_uncert", "full"]
    d = m[(m["mod"] == mod) & m.run.isin(runs + ["past_only"]) & m.suite.isin(["main", "budget"]) & (m.eps.fillna(0) == 0)]
    seeds = sorted(m[m.suite == "budget"].seed.unique())
    d = d[d.seed.isin(seeds)]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), sharey=False)
    tab = {}
    for ax, col, lab in zip(axes, ("F24", "F168"), ("first 24 hours", "first 168 hours")):
        for run in runs:
            x = d[d.run == run].copy()
            g = x.groupby(["B", "event"])[col].mean().groupby("B").mean()
            if run == "human_only":  # B = 0 is the past-only model
                g.loc[0] = d[d.run == "past_only"].groupby("event")[col].mean().mean()
                g = g.sort_index()
            c_, mk, ls = STYLE[run]
            ax.plot(range(len(g)), g.values, color=c_, marker=mk, ls=ls, label=NAMES[run].replace(" (student)", ""))
            tab.setdefault(col, {})[run] = {int(k): float(v) for k, v in g.items()}
            ax.set_xticks(range(len(g)))
            ax.set_xticklabels([str(int(b)) for b in g.index])
        ax.set_xlabel("Verified posts per hour, $B$")
        ax.set_ylabel(f"Macro-F1, {lab} (%)")
        ax.grid(axis="y")
    axes[0].set_title(title, fontsize=8.5, loc="left")
    axes[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight"); fig.savefig(os.path.join(OUT, fname.replace(".pdf", ".png")), dpi=170, bbox_inches="tight")
    plt.close(fig)
    S[f"budget_{fname}"] = tab
    nv = d.groupby(["run", "B"])["n_verified"].mean()
    S[f"nverified_{fname}"] = {f"{r}|{int(b)}": float(v) for (r, b), v in nv.items()}


def fig_modality(m, fname):
    d = default_rows(m)
    bins = [("0_6", "0–6 h"), ("6_24", "6–24 h"), ("24_72", "24–72 h"), ("72_168", "72–168 h")]
    runs = ["past_only", "human_only", "full"]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    w = 0.26
    tab = {}
    for i, run in enumerate(runs):
        means, ses = [], []
        for b, _ in bins:
            a = ev_mean(d[(d.run == run) & (d["mod"] == "mm")], f"Fbin{b}")
            t = ev_mean(d[(d.run == run) & (d["mod"] == "text")], f"Fbin{b}")
            g = (a - t).dropna()
            means.append(g.mean())
            ses.append(g.std() / np.sqrt(len(g)))
            tab[f"{run}|{b}"] = dict(gap=float(g.mean()), se=float(ses[-1]), pos=int((g > 0).sum()), n=int(len(g)), p=pval(a, t))
        ax.bar(np.arange(len(bins)) + (i - 1) * w, means, w * 0.92, yerr=ses, color=STYLE[run][0],
               error_kw=dict(lw=0.8, ecolor="#666666", capsize=2), label=NAMES[run].replace(" (student)", ""))
    ax.axhline(0, color="#c2c2c2", lw=0.8)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([b[1] for b in bins])
    ax.set_xlabel("Time since first post")
    ax.set_ylabel("Macro-F1 gain of text+image\nover text only (points)")
    ax.legend(fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.45, 1.0), columnspacing=1.0, handlelength=1.2)
    ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight"); fig.savefig(os.path.join(OUT, fname.replace(".pdf", ".png")), dpi=170, bbox_inches="tight")
    plt.close(fig)
    S["modality_gap"] = tab


def fig_cost(m, fname):
    d = m[(m.suite == "main") & (m["mod"] == "mm")]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))
    tab = {}
    for run, ls, lab in (("full_route_replace", "--", "Deferred posts take the VLM answer"),
                         ("full_route_ensemble", "-", "Deferred posts take the student–VLM ensemble")):
        x = d[d.run == run]
        g = x.groupby(["tau", "event"])[["defer_share", "F168", "F24", "mcp_share168"]].mean().groupby("tau").mean()
        axes[0].plot(g.defer_share, g.F168, color="#6a4ce2", ls=ls, marker="X", label=lab)
        axes[1].plot(g.defer_share, g.mcp_share168, color="#6a4ce2", ls=ls, marker="X", label=lab)
        tab[run] = {str(t): dict(defer=float(r.defer_share), F168=float(r.F168), F24=float(r.F24), mcp=float(r.mcp_share168)) for t, r in g.iterrows()}
    for run in ("past_only", "vlm_only", "full"):
        x = d[d.run == run]
        share = {"past_only": 0, "full": 0, "vlm_only": 100}[run]
        axes[0].scatter([share], [ev_mean(x, "F168").mean()], color=STYLE[run][0], marker=STYLE[run][1], s=28, zorder=3,
                        label=NAMES[run])
        axes[1].scatter([share], [ev_mean(x, "mcp_share168").mean()], color=STYLE[run][0], marker=STYLE[run][1], s=28, zorder=3)
        tab[run] = dict(F168=float(ev_mean(x, "F168").mean()), mcp=float(ev_mean(x, "mcp_share168").mean()),
                        mcp24=float(ev_mean(x, "mcp_share24").mean()), mcp_per_h24=float(ev_mean(x, "mcp_per_h24").mean()))
    c = m[(m.suite == "cost") & (m["mod"] == "mm") & (m.run == "full_route_ensemble")]
    if len(c):
        g = c.groupby(["tau", "event"])[["defer_share", "F168", "mcp_share168"]].mean().groupby("tau").mean()
        axes[0].plot(g.defer_share, g.F168, color="#191919", ls=":", marker="o", ms=3.5,
                     label="Ensemble, VLM called on deferred posts only")
        axes[1].plot(g.defer_share, g.mcp_share168, color="#191919", ls=":", marker="o", ms=3.5)
        tab["deferred_only"] = {str(t): dict(defer=float(r.defer_share), F168=float(r.F168), mcp=float(r.mcp_share168)) for t, r in g.iterrows()}
    for ax, yl in zip(axes, ("Macro-F1, first 168 hours (%)", "Critical posts missed (%)")):
        ax.set_xlabel("Posts sent to the VLM on arrival (%)")
        ax.set_ylabel(yl)
        ax.grid(axis="y")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(OUT, fname), bbox_inches="tight"); fig.savefig(os.path.join(OUT, fname.replace(".pdf", ".png")), dpi=170, bbox_inches="tight")
    plt.close(fig)
    S["cost"] = tab


def noise_table(m, dataset, mod):
    d = m[m.suite.isin(["main", "noise"]) & (m["mod"] == mod) & m.run.isin(["human_only", "vlm_random", "full"])]
    seeds = sorted(m[m.suite == "noise"].seed.unique())
    d = d[d.seed.isin(seeds)]
    g = d.groupby(["run", "eps", "event"])[["F24", "F168"]].mean().groupby(["run", "eps"]).mean()
    S[f"noise_{dataset}"] = {f"{r}|{e}": dict(F24=float(v.F24), F168=float(v.F168)) for (r, e), v in g.iterrows()}


def ablate_table(m):
    d = m[(m.suite == "ablate") & (m.run == "full")]
    if d.empty:
        return
    g = d.groupby(["alpha", "beta", "event"])[["F24", "F168"]].mean().groupby(["alpha", "beta"]).mean()
    S["ablate"] = {f"a={a},b={b}": dict(F24=float(v.F24), F168=float(v.F168)) for (a, b), v in g.iterrows()}


def main():
    mm = pd.read_csv(os.path.join(ROOT, "results", "metrics_mmd.csv"))
    cm = pd.read_csv(os.path.join(ROOT, "results", "curves_mmd.csv"))
    main_table(mm, "mmd", ["text", "mm"])
    per_event_table(mm, "mmd", "mm")
    panels = [("(a) CrisisMMD, text+image", cm, "mm")]
    hp = os.path.join(ROOT, "results", "metrics_hum.csv")
    if os.path.exists(hp):
        hm = pd.read_csv(hp)
        ch = pd.read_csv(os.path.join(ROOT, "results", "curves_hum.csv"))
        main_table(hm, "hum", ["text"])
        per_event_table(hm, "hum", "text")
        panels.append(("(b) HumAID, text only", ch, "text"))
        if (hm.suite == "budget").any():
            fig_budget(hm, "Fig3b.pdf", "text", "HumAID, text only")
        if (hm.suite == "noise").any():
            noise_table(hm, "hum", "text")
    fig_curves(panels, "Fig2.pdf")
    if (mm.suite == "budget").any():
        fig_budget(mm, "Fig3.pdf", "mm", "CrisisMMD, text+image")
    fig_modality(mm, "Fig4.pdf")
    fig_cost(mm, "Fig5.pdf")
    if (mm.suite == "noise").any():
        noise_table(mm, "mmd", "mm")
    ablate_table(mm)
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else o)
    print("ok")


if __name__ == "__main__":
    main()
