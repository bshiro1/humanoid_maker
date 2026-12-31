"""Lets a sewn garment fall on the body: a coarse pass that finds the big folds, a finer one for the small ones, then a light smoothing."""
from __future__ import annotations

import time

import numpy as np

from hm import geom

from . import cloth
from .garment import Garment

# (seconds, damping, wind, how far the arms are lifted at the end of the step (radians), slip: share of the friction that is there)
COARSE = [(.50, 2.5, .15, 0.0, .3), (.55, 5, .08, 0.0, .7), (.45, 12, 0, 0.0, 1)]
FINE = [(.10, 4, .2, 0.0, 1), (.20, 12, 0, 0.0, 1)]


def fall(G: Garment, shoes=False, seed=1, coarse=None, fine=None, levels=1, log=print, before=None, mu_cloth=.3, under=None, relax=1000):
    """Moves G.X. levels: how many times the grid is halved for the finer passes. before(G, sim, level) may change a simulation before it starts."""
    for lv in range(levels + 1):
        if lv:
            G.refine()
        t = time.time()
        sp = G.springs(seed)
        sim = cloth.Sim(sp, G.X, G.who, shoes, seed, under=under)
        if before:
            before(G, sim, lv)
        v = 0
        mu = sp.mu.copy()
        if relax:
            sim.relax(relax if lv == 0 else relax // 4)
        for sec, damp, wind, phi, slip in ((COARSE if coarse is None else coarse) if lv == 0 else (fine or FINE)):
            sp.mu[:] = mu * slip
            v = sim.run(sec, damp=damp, wind=wind, phi=phi, mu_cloth=mu_cloth * slip)
        G.X = sim.X.copy()
        r = sim.report()
        if log:
            log(f"  pass {lv}: {r['points']} points, {time.time() - t:.0f} s, speed {v * 1000:.0f} mm/s, stretch {r['stretch']}, skin {r['skin_mm']} mm, contacts {r['contacts']}")
        if not r["finite"]:
            raise FloatingPointError("the cloth exploded: use a smaller step (strain) or softer cloth")
    return G


def presettle(G: Garment, steps=700, under=None, shoes=False):
    """Let the panels that exist so far find their size on the body, before a collar, hood or lapel is built on them."""
    G.ready()
    sim = cloth.Sim(G.springs(1), G.X, G.who, shoes, 1, under=under)
    sim.relax(steps)
    G.X = sim.X.copy()
    G.X0 = None
    return G


def taubin(X, F, rounds=3, lam=.5, mu=-.53, fixed=None):
    """Takes solver noise away without shrinking the folds. Open edges are smoothed along themselves."""
    from hm.outfit.fit import smoother

    n = len(X)
    A = smoother(n, F)
    e = geom.boundary_edges(F)
    if len(e):  # border points only listen to border points
        import scipy.sparse as sp

        i = np.unique(e)
        B = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        B = sp.diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), 1)) @ B
        m = np.zeros(n)
        m[i] = 1
        A = sp.diags(1 - m) @ A + sp.diags(m) @ B
    X = np.array(X, float)
    for _ in range(rounds):
        for k in (lam, mu):
            d = k * (A @ X - X)
            if fixed is not None:
                d[fixed] = 0
            X += d
    return X


def finer(G: Garment, how, seconds=.05, log=print):
    """One more halving of the grid for wrinkles that only the normal map shows. G stays as it is. Returns points, faces and table places."""
    import copy

    t = time.time()
    H = copy.copy(G)
    H.panels = {k: copy.copy(p) for k, p in G.panels.items()}
    for p in H.panels.values():
        p.meta = {}
    H.refine()
    sp = H.springs(how.get("seed", 1))
    sim = cloth.Sim(sp, H.X, H.who, how.get("shoes", False), how.get("seed", 1), under=how.get("under"))
    v = sim.run(seconds, damp=6, wind=.2)
    v = sim.run(seconds * .6, damp=25)
    F, Q, UF, tag = H.faces()
    X = taubin(sim.X, F, 2)
    if not np.isfinite(X).all():
        return None
    span, k = {}, 0
    for n, p in H.panels.items():
        span[n] = (k, k + p.ids.size)
        k += p.ids.size
    if log:
        log(f"  small wrinkles: {len(X)} points, {time.time() - t:.0f} s")
    return dict(X=X.astype(np.float32), F=F.astype(np.int32), Q=Q.astype(np.float32), uvF=UF.astype(np.int32), span=span)
