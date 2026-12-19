"""The frozen trust rule of rq5_combinations.py as a module."""
import numpy as np
from metrics import CRIT
CR, N0 = tuple(CRIT), 20
def fit_rule(p, q, y, ev, cost, cons=2 / 3):
    G = np.zeros((7, 7)); n = np.zeros((7, 7)); pos = np.zeros((7, 7)); tot = np.zeros((7, 7)); c = np.where(np.isin(y, CR), cost, 1.0); g = c * ((q == y).astype(float) - (p == y))
    np.add.at(G, (p, q), g); np.add.at(n, (p, q), 1)
    for e in np.unique(ev):
        m = ev == e; Ge = np.zeros((7, 7)); ne = np.zeros((7, 7)); np.add.at(Ge, (p[m], q[m]), g[m]); np.add.at(ne, (p[m], q[m]), 1); pos += Ge > 0; tot += (Ge != 0)
    S = (G / (n + N0) > 0) & (pos >= cons * np.maximum(tot, 1)) & (tot > 0); np.fill_diagonal(S, False)
    return S, (G * S).sum(1) / np.maximum(n.sum(1), 1) > 0
