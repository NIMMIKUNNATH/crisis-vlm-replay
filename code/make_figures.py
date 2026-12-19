"""Write the result figures as pgfplots code (paper/fig_*.tex) from the metrics tables."""
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "paper")
S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
HSEL = [2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 30, 36, 48, 60, 72, 96, 120, 144, 168]
ST = {  # colour, mark, extra
    "past_only": ("cA", "*", ""), "vlm_only": ("cB", "square*", ""), "human_only": ("cC", "triangle*", ""),
    "vlm_random": ("cD", "diamond*", ""), "vlm_uncert": ("cE", "pentagon*", ""), "full": ("cF", "x", ""),
    "full_route_ensemble": ("cG", "otimes*", ""), "reference": ("cK", "none", "densely dotted"),
}
LAB = {"past_only": "Past-only", "vlm_only": "VLM-only", "human_only": "Human-only", "vlm_random": "VLM + random",
       "vlm_uncert": "VLM + uncertainty", "full": "Full (student)", "full_route_ensemble": "Full + routing",
       "reference": "Reference"}


def coords(xs, ys):
    return " ".join(f"({x},{y:.1f})" for x, y in zip(xs, ys) if np.isfinite(y))


def curves_panel(c, mod, title, legend):
    c = c[(c["mod"] == mod) & c.H.isin(HSEL)]
    out = [rf"\nextgroupplot[title={{{title}}}, xmode=log, log basis x=2, xmin=2, xmax=168, xtick={{3,6,12,24,48,168}}, "
           rf"xticklabels={{3,6,12,24,48,168}}, xlabel={{Hours since first post, $H$}}, ylabel={{$F_{{\le H}}$ (\%)}}"
           + (", legend to name=legcurves, legend columns=4" if legend else "") + "]"]
    for run, (col, mk, extra) in ST.items():
        x = c[c.run == run]
        if x.empty:
            continue
        g = x.groupby(["H", "event"])["F"].mean().groupby("H").mean()
        opt = f"{col}, mark={mk}, mark size=1.3pt, mark repeat=3" + (", " + extra if extra else "")
        out.append(rf"\addplot[{opt}] coordinates {{{coords(g.index, g.values)}}};")
        if legend:
            out.append(rf"\addlegendentry{{{LAB[run]}}}")
    return "\n".join(out)


def fig_curves():
    cm = pd.read_csv(os.path.join(ROOT, "results", "curves_mmd.csv"))
    body = [curves_panel(cm, "mm", "(a) CrisisMMD, text + image", True)]
    hp = os.path.join(ROOT, "results", "curves_hum.csv")
    n = 1
    if os.path.exists(hp):
        body.append(curves_panel(pd.read_csv(hp), "text", "(b) HumAID, text only", False))
        n = 2
    return (rf"\begin{{tikzpicture}}\begin{{groupplot}}[group style={{group size={n} by 1, horizontal sep=1.6cm}}, resplot, width=0.47\textwidth, height=5.2cm]"
            + "\n" + "\n".join(body) + "\n" + r"\end{groupplot}\end{tikzpicture}\\[2pt]\pgfplotslegendfromname{legcurves}")


def fig_budget(key, title_suffix=""):
    tab = S[key]
    out = [r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, resplot, width=0.47\textwidth, height=5cm, "
           r"symbolic x coords={0,2,5,10,20}, xtick=data, xlabel={Verified posts per hour, $B$}]"]
    for i, (col, yl) in enumerate((("F24", r"$F_{\le 24}$ (\%)"), ("F168", r"$F_{\le 168}$ (\%)"))):
        out.append(rf"\nextgroupplot[ylabel={{{yl}}}" + (", legend to name=legbudget, legend columns=4" if i == 0 else "") + "]")
        for run in ("human_only", "vlm_random", "vlm_uncert", "full"):
            d = tab[col][run]
            ks = sorted(d, key=lambda k: int(k))
            c, mk, _ = ST[run]
            out.append(rf"\addplot[{c}, mark={mk}, mark size=1.5pt] coordinates {{" + " ".join(f"({k},{d[k]:.1f})" for k in ks) + "};")
            if i == 0:
                out.append(rf"\addlegendentry{{{LAB[run]}}}")
    out.append(r"\end{groupplot}\end{tikzpicture}\\[2pt]\pgfplotslegendfromname{legbudget}")
    return "\n".join(out)


def fig_modality():
    tab = S["modality_gap"]
    bins = ["0_6", "6_24", "24_72", "72_168"]
    out = [r"\begin{tikzpicture}\begin{axis}[resplot, width=0.6\textwidth, height=5cm, ybar, bar width=7pt, "
           r"symbolic x coords={0--6 h,6--24 h,24--72 h,72--168 h}, xtick=data, enlarge x limits=0.18, "
           r"xlabel={Time since first post}, ylabel={Gain of text + image (points)}, "
           r"legend style={at={(0.5,1.04)}, anchor=south, legend columns=3}, extra y ticks={0}, extra y tick style={grid=major, grid style={black!40}}]"]
    names = ["0--6 h", "6--24 h", "24--72 h", "72--168 h"]
    for run in ("past_only", "human_only", "full"):
        c = ST[run][0]
        pts = " ".join(f"({n},{tab[f'{run}|{b}']['gap']:.1f}) +- (0,{tab[f'{run}|{b}']['se']:.1f})" for n, b in zip(names, bins))
        out.append(rf"\addplot[fill={c}, draw={c}, error bars/.cd, y dir=both, y explicit, error bar style={{black!60}}] coordinates {{{pts}}};")
        out.append(rf"\addlegendentry{{{LAB[run].replace(' (student)', '')}}}")
    out.append(r"\end{axis}\end{tikzpicture}")
    return "\n".join(out)


def fig_cost():
    tab = S["cost"]
    out = [r"\begin{tikzpicture}\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, resplot, width=0.47\textwidth, height=5cm, "
           r"xlabel={Posts sent to the VLM on arrival (\%)}, xmin=-4, xmax=104]"]
    for i, (key, yl) in enumerate((("F168", r"$F_{\le 168}$ (\%)"), ("mcp", r"Critical posts missed (\%)"))):
        out.append(rf"\nextgroupplot[ylabel={{{yl}}}" + (", legend to name=legcost, legend columns=3" if i == 0 else "") + "]")
        for run, extra, lab in (("full_route_replace", "dashed", "Deferred: VLM answer"), ("full_route_ensemble", "", "Deferred: ensemble")):
            d = sorted(tab[run].values(), key=lambda r: r["defer"])
            out.append(rf"\addplot[cG, mark=otimes*, mark size=1.3pt{', ' + extra if extra else ''}] coordinates {{" + " ".join(f"({r['defer']:.1f},{r[key]:.1f})" for r in d) + "};")
            if i == 0:
                out.append(rf"\addlegendentry{{{lab}}}")
        if "deferred_only" in tab:
            d = sorted(tab["deferred_only"].values(), key=lambda r: r["defer"])
            out.append(r"\addplot[black, densely dotted, mark=o, mark size=1.3pt] coordinates {" + " ".join(f"({r['defer']:.1f},{r[key]:.1f})" for r in d) + "};")
            if i == 0:
                out.append(r"\addlegendentry{Ensemble, VLM on deferred posts only}")
        for run, x in (("past_only", 0), ("full", 0), ("vlm_only", 100)):
            c, mk, _ = ST[run]
            out.append(rf"\addplot[only marks, {c}, mark={mk}, mark size=2.2pt] coordinates {{({x},{tab[run][key]:.1f})}};")
            if i == 0:
                out.append(rf"\addlegendentry{{{LAB[run]}}}")
    out.append(r"\end{groupplot}\end{tikzpicture}\\[2pt]\pgfplotslegendfromname{legcost}")
    return "\n".join(out)


if __name__ == "__main__":
    figs = {"fig_curves": fig_curves(), "fig_modality": fig_modality(), "fig_cost": fig_cost()}
    if "budget_Fig3.pdf" in S:
        figs["fig_budget"] = fig_budget("budget_Fig3.pdf")
    if "budget_Fig3b.pdf" in S:
        figs["fig_budget_hum"] = fig_budget("budget_Fig3b.pdf")
    for k, v in figs.items():
        open(os.path.join(P, k + ".tex"), "w").write(v + "\n")
        print(k, len(v))
