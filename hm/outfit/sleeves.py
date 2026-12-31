"""Wide sleeves hang down, however an arm is held.

Clothes are made on somebody who holds the arms out to the sides. Turned by the bones alone, the long corner of a trumpet sleeve and the bag of a kimono sleeve stand off like
wings as soon as the arms hang. `hang` lets them fall from the lower side of the arm: Scene.posed does it for the pose of every picture. Files for games get the shape that hangs
right on somebody who stands or walks (`rest`), because there only the bones move it.

A sleeve is taken as a sheet below the arm. Every point has a place along the arm, a depth below it and a distance in front of or behind the sheet; only the sheet is moved, so the
two layers of a sleeve cannot fall to different sides and crumple.
"""
from __future__ import annotations

import numpy as np

from .. import geom

WIDE = {"gown_medieval", "boubou", "gown_judge", "hanfu", "robe_wizard", "abaya", "robe_hooded", "yukata", "kaftan", "haori", "kimono"}
AWAY = .28  # share of its length by which a sleeve hangs away from the arm; without any, a sheet along a hanging arm would have no width left
DOWN = np.array([0.0, -1.0, 0.0])
ROOM = np.array([[.105, .080], [.080, .062], [.062, .062]])  # up to this distance from the bones a sleeve stays where the arm takes it: upper arm, forearm, hand


def _arms(names):
    """[(deform bones of an arm, its joints from shoulder to hand)] for both sides"""
    out = []
    for s in ("left_", "right_"):
        k = [i for i, n in enumerate(names) if n.startswith(s) and n[len(s):].startswith(("arm", "elbow", "hand"))]
        out.append((k, [names.index(s + n) for n in ("arm", "elbow", "hand")]))
    return out


def _off(v, ax):
    """The part of v that is square to the directions ax."""
    v = np.broadcast_to(v, ax.shape)
    return v - ax * (v * ax).sum(1, keepdims=True)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _fall(V0, W, J, names, V, D):
    """V0: points at rest, J: joints at rest, V: the same points moved by the bones D -> where they are when the sleeves hang"""
    V = np.array(V, np.float64)
    W = W.tocsc()
    b = D[names.index("hips")]
    hips, back = b[:3] @ np.r_[J[names.index("hips")], 1], -b[:3, 2]
    for bones, at in _arms(names):
        share = np.asarray(W[:, bones].sum(1)).ravel()
        i = np.nonzero(share > .5)[0]
        if len(i) < 8:
            continue
        q, Q = np.array([J[k] for k in at]), np.array([D[k][:3] @ np.r_[J[k], 1] for k in at])
        q, Q = (np.vstack([p, p[2] + .10 * geom.normalize(p[2:] - p[1:2])]) for p in (q, Q))  # shoulder, elbow, wrist, fingers
        x, X = geom.normalize(np.diff(q, axis=0)), geom.normalize(np.diff(Q, axis=0))
        low = geom.normalize(_off(DOWN, x))  # the side of the arm the sleeve hangs from ...
        turned = np.array([D[k][:3, :3] @ d for k, d in zip((at[0], at[1], at[1]), low)])  # ... and where the arm has taken it
        out = geom.normalize(((Q[2] - hips) * [1, 0, 1])[None])[0]
        u = geom.normalize(_off(turned, X) + 1.3 * _off(DOWN, X) + .15 * _off(out, X) + .9 * _off(back, X))
        P, best, c, C, g, wide = V0[i].astype(np.float64), np.full(len(i), np.inf), np.zeros((len(i), 3)), np.zeros((len(i), 3)), np.zeros(len(i)), np.zeros(len(i))
        for n in range(3):
            d = q[n + 1] - q[n]
            t = np.clip((P - q[n]) @ d / (d @ d), 0, 1)
            r = np.linalg.norm(P - q[n] - t[:, None] * d, axis=1)
            k = r < best - 1e-9
            best[k], g[k], wide[k] = r[k], n + t[k], (ROOM[n, 0] + t * (ROOM[n, 1] - ROOM[n, 0]))[k]
            c[k], C[k] = (q[n] + t[:, None] * d)[k], (Q[n] + t[:, None] * (Q[n + 1] - Q[n]))[k]
        between = lambda v: np.stack([np.interp(g, [.5, 1.5, 2.5], v[:, a]) for a in range(3)], 1)  # no jump at elbow and wrist
        x, X = geom.normalize(between(x)), geom.normalize(between(X))
        low, u = geom.normalize(_off(between(low), x)), geom.normalize(_off(between(u), X))
        d = P - c
        deep, front, along = (d * low).sum(1), (d * np.cross(x, low)).sum(1), (d * x).sum(1)
        to = C + X * along[:, None] + np.cross(X, u) * front[:, None] + u * np.minimum(deep, wide)[:, None] + geom.normalize(DOWN + AWAY * u) * np.maximum(deep - wide, 0)[:, None]
        m = _smooth((best - wide) / .07) * _smooth((share[i] - .5) / .3) * _smooth(g / .4)
        V[i] += m[:, None] * (to - V[i])
    return V


def hang(m, V, D, sk):
    """V: points of the mesh `m` in the pose with the bone matrices D."""
    return _fall(np.asarray(m.V), m.W, np.asarray(sk.rest)[:, :3, 3], list(sk.names), V, np.asarray(D, np.float64))


def rest(ch, sc):
    """Give the wide sleeves of a scene for a file the shape at rest that hangs right when the arms hang."""
    from . import fit

    for m in sc.meshes:
        if not m.meta.pop("wide_sleeves", False):
            continue
        up, back = np.eye(4), np.eye(4)
        up[1, 3], back[1, 3] = sc.meta.get("lift", 0.0), -sc.meta.get("lift", 0.0)
        M = up @ fit.standing(ch)[0] @ back
        V0 = np.array(m.V, np.float64)
        P, A = fit._turned(V0, m.W, M)
        Q = _fall(V0, m.W, np.asarray(sc.skeleton.rest)[:, :3, 3], list(sc.skeleton.names), P, M)
        k = np.abs(Q - P).max(1) > 1e-5
        V0[k] += np.linalg.solve(A[k], (Q - P)[k][..., None])[..., 0]
        m.V = V0.astype(np.float32)
