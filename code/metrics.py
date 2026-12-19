"""Shared metric helpers for the replay analysis."""
import glob
import warnings
warnings.filterwarnings("ignore")
import os
import pickle

import numpy as np
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRIT = (1, 2, 3)  # infrastructure damage; affected, injured or dead; missing or found


def mf1(y, p, classes):
    if len(y) == 0:
        return np.nan
    return 100 * f1_score(y, p, labels=classes, average="macro", zero_division=0)


def load_suite(dataset, suite):
    out = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "results", os.environ.get("OUT", "replay"), dataset, suite, "*.pkl"))):
        with open(p, "rb") as f:
            r = pickle.load(f)
        out[(r["event"], r["seed"])] = r
    return out


def student_pred(run):
    return run["P"].astype(np.float32).argmax(-1)


def routed_pred(run, vlm_label, idx, tau=None):
    """Student prediction, replaced by the VLM label for posts deferred on arrival."""
    P = run["P"].astype(np.float32)
    pred = P.argmax(-1)
    d = run["deferred"] if tau is None else (P.max(-1) < tau)
    pred = np.where(d, vlm_label[idx], pred)
    return pred, d


def pooled(y, pred, hours, H, classes, lo=0):
    m = (hours < H) & (hours >= lo)
    return mf1(y[m], pred[m], classes)


def ttu(y, pred, ref_pred, hours, classes, rho, hmax=72, min_posts=50):
    """First hour h such that macro-F1 on all posts arriving from hour h onwards reaches
    rho times the reference macro-F1 on the same posts; np.inf if never within hmax."""
    for h in range(0, hmax + 1):
        m = hours >= h
        if m.sum() < min_posts:
            break
        if mf1(y[m], pred[m], classes) >= rho * mf1(y[m], ref_pred[m], classes):
            return h
    return np.inf


def mcp_rate(y, pred, hours, H):
    """Missed critical posts: share of critical posts assigned a non-critical class, and count per hour."""
    m = (hours < H) & np.isin(y, CRIT)
    miss = m & ~np.isin(pred, CRIT)
    return (100 * miss.sum() / max(1, m.sum()), miss.sum() / H)
