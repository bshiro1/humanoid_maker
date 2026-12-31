"""Takes the faces of a rigid thing on the head away that lie inside the head, and lays what crosses the skin on it: outfit_inside.py helmet_skull [--check]
--colours: coarse faces that wear the colour of another part (the light lining on the outside of black shoes) get the picture of what the finest level shows there.
--lining: at the coarse levels, faces of the inner side that come out through the outer side of a helmet are taken away (dark patches on it).
An imported skull had its inner walls and its teeth in the middle of the face of who wears it: nobody sees them, but they cost points and stood out of the mouth when it opened."""
import functools
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from outfit_things import BODY, solid  # noqa: E402

from hm import geom  # noqa: E402
from hm.outfit import library  # noqa: E402


def clear(id, check=False, deep=.003, over=.0015):
    it, S = library.item(id), solid("head")
    m, V = dict(it.mesh), it.V.astype(np.float64)
    lo, hi = np.array([-.126, 1.424, -.126]), np.array([.126, 1.766, .206])
    d = np.where(((V > lo) & (V < hi)).all(1), S.val(np.clip(V, lo, hi)), 1.0)
    share = lambda F: float((d[np.unique(F)] < -.004).mean())
    print(id, "inside the head:", f"{share(it.F):.1%}", "deepest", round(float(d.min()) * 1000, 1), "mm")
    for t in ("", "2", "3", "4"):
        if "F" + t in m:
            F = geom.as_quads(m["F" + t])
            k = ~(d[F] < -deep).all(1)
            print("  level", t or 1, len(F), "faces,", int((~k).sum()), "taken away")
            m["F" + t], m["uvF" + t], m["region" + t] = m["F" + t][k], m["uvF" + t][k], m["region" + t][k]
    used = np.unique(np.concatenate([geom.as_quads(m["F" + t]).ravel() for t in ("", "2", "3", "4") if "F" + t in m]))
    q = used[d[used] < over]
    W = V.copy()
    for _ in range(40):  # small steps along the shortest way out
        n = S.normal(W[q])
        W[q] += n * np.clip(over - S.val(W[q]), 0, .004)[:, None]
    print("  moved", len(q), "points, at most", round(float(np.linalg.norm(W - V, axis=1).max()) * 1000, 1), "mm")
    m["V"] = W.astype(m["V"].dtype)
    if not check:
        f = library.ITEMS / id / "mesh.npz"
        q = f.with_name("mesh.tmp.npz")
        np.savez_compressed(q, **m)
        os.replace(q, f)


@functools.cache
def BARE():
    F = next(getattr(BODY, k) for k in ("F", "faces", "quads", "f") if hasattr(BODY, k))
    return geom.Surface(np.asarray(next(getattr(BODY, k) for k in ("V", "verts", "vertices", "v") if hasattr(BODY, k)), np.float64), geom.as_quads(np.asarray(F)))


def neat(F, U):
    """Triangles written the way geom wants them: the third corner twice, in the picture too."""
    F, U = F.copy(), U.copy()
    for a, b in ((0, 1), (1, 2), (3, 0), (2, 3)):
        k = np.nonzero((F[:, a] == F[:, b]) & ~geom.is_tri(F) if (a, b) != (2, 3) else geom.is_tri(F))[0]
        o = [(b + i) % 4 for i in (1, 2, 3)]  # the three different corners, the doubled one last
        F[k], U[k] = F[k][:, o + [o[2]]], U[k][:, o + [o[2]]]
    return F, U


def turn(m, t, V, seen, t1, s1, d1):
    """What is left: places where a coarse level kept only the inner side. These faces are turned round and get the picture of the outer side that lies there at the finest level."""
    F, F1, u1 = geom.as_quads(m["F" + t]), geom.as_quads(m["F"]), geom.as_quads(m["uvF"])
    f, s, d = seen(F)
    ok = (f >= 0) & (t1 >= 0) & (np.abs(d - d1) < .02)
    back, front = np.bincount(f[ok & (s1 > .1) & (s < -.05)], minlength=len(F)), np.bincount(f[ok & (s1 > .1) & (s > .05)], minlength=len(F))
    G = np.nonzero(back > 1.5 * front)[0]  # the odd ray comes in through a hole on the other side
    reg, seen_ = m["region" + t], ok & (s1 > .1) & (s > .05)  # and faces of the outer side that carry the picture of the lining: brown patches at the top of black boots
    other = np.bincount(f[seen_ & (m["region"][np.maximum(t1, 0)] != reg[np.maximum(f, 0)])], minlength=len(F)) > .7 * np.maximum(front, 1)
    wrong = other & (front > 0) & (back <= 1.5 * front)
    G = np.concatenate([G, np.nonzero(wrong)[0]])
    if not len(G):
        return False
    outer = np.unique(t1[ok & (s1 > .1)])
    S = geom.Surface(V, F1[outer])
    j = S.face_of_tri
    U = np.where((np.arange(len(j)) < len(outer))[:, None], u1[outer][j][:, [0, 1, 2]], u1[outer][j][:, [0, 2, 3]])
    uv, uvF, reg, F, new, done = np.asarray(m["uv"]), geom.as_quads(m["uvF" + t]).copy(), m["region" + t].copy(), F.copy(), [], 0
    n = len(uv)
    for g in G:
        X = V[F[g]]
        mid = X.mean(0)
        tri, bary, dist, _ = S.closest(.75 * X + .25 * mid)  # a little inside, so that a seam at the edge does not tear the face
        tm, bm, dm, _ = S.closest(mid[None])
        if dm[0] > .012:
            continue
        w, wm = (uv[U[tri]] * bary[..., None]).sum(1), (uv[U[tm]] * bm[..., None]).sum(1)[0]
        size, near = np.linalg.norm(X - mid, axis=1).max(), np.linalg.norm(w - wm, axis=1)
        a = V[S.T[tm[0]]]
        k = np.linalg.norm(uv[U[tm[0]]] - uv[U[tm[0]]].mean(0), axis=1).max() / max(np.linalg.norm(a - a.mean(0), axis=1).max(), 1e-9)  # uv for a metre here
        w = np.where((near > 2.2 * k * size)[:, None], wm, wm + (w - wm) / .75)
        q = len(new)
        new.extend(w)
        way = 1 if wrong[g] else -1
        F[g], uvF[g], reg[g], done = F[g][::way], np.arange(n + q, n + q + 4)[::way], m["region"][outer[S.face_of_tri[tm[0]]]], done + 1
    F, uvF = neat(F, uvF)
    if done:
        m["uv"] = np.concatenate([uv, np.array(new)]).astype(uv.dtype)
        m["F" + t], m["uvF" + t], m["region" + t] = F.astype(np.int32), uvF.astype(np.int32), reg
    return done > 0


def lining(id, check=False, n=24000, rounds=6):
    """Looks at the helmet from all sides. Where the finest level shows its outer side and a coarse one its lining, that face of the lining goes."""
    it = library.item(id)
    m, V, c = dict(it.mesh), it.V.astype(np.float64), np.array([0, 1.665, .025])
    k = np.arange(n) + .5  # directions spread evenly over the upper part of a ball
    y, a = 1 - 1.25 * k / n, k * 2.399963
    D = np.stack([np.sqrt(1 - y * y) * np.cos(a), y, np.sqrt(1 - y * y) * np.sin(a)], 1)
    O = c + .6 * D
    if it.slot != "head":  # any other thing: from three centimetres in front of its own finest surface, where nothing stands between
        F = geom.as_quads(m["F"])
        S = geom.Surface(V, F)
        w = V[S.T]
        N = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
        A = np.linalg.norm(N, axis=1)
        g = np.random.default_rng(1)
        q, b = g.choice(len(A), n, p=A / A.sum()), g.dirichlet((1, 1, 1), n)
        D = N[q] / np.maximum(A[q], 1e-12)[:, None]
        P = (w[q] * b[..., None]).sum(1)
        far = S.raycast(P + 1e-4 * D, D)[0]
        free = ~(np.isfinite(far) & (far > 0) & (far < 1.2))  # the inner side looks at its own other side
        near = BARE().raycast(P, D)[0]  # and not from between it and the skin
        free &= ~(np.isfinite(near) & (near > 0) & (near < .07))
        D, O = D[free], (P + .03 * D)[free]

    def seen(F):
        S = geom.Surface(V, F)
        h = S.raycast(O, -D)
        tri, dist = h[:2] if np.issubdtype(np.asarray(h[0]).dtype, np.integer) else h[1::-1]
        w = V[S.T[np.maximum(tri, 0)]]
        N = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
        s = np.einsum("nd,nd->n", N, D) / np.maximum(np.linalg.norm(N, axis=1), 1e-12)
        return np.where(tri < 0, -1, S.face_of_tri[np.maximum(tri, 0)]), np.where(tri < 0, 0, s), dist

    t1, s1, d1 = seen(geom.as_quads(m["F"]))
    said, changed = [], False
    for t in ("2", "3", "4"):
        if "F" + t not in m:
            continue
        first, stay = None, np.zeros(len(m["F" + t]), bool)
        if "--fine" in sys.argv and t == "2":
            continue
        for r in range(rounds):
            F = geom.as_quads(m["F" + t])
            f, s, d = seen(F)
            lost = float(((t1 >= 0) & ((f < 0) | (d - d1 > .02))).sum() / max((t1 >= 0).sum(), 1))
            bad = (f >= 0) & (t1 >= 0) & (s1 > .1) & (s < -.05) & (np.abs(d - d1) < .02)
            first = float(bad.sum() / max((t1 >= 0).sum(), 1)) if first is None else first
            if check or not (bad & ~stay[f]).any():
                break
            k = np.ones(len(F), bool)
            k[f[bad]] = False
            k |= stay
            f2, s2, d2 = seen(F[k])  # what is seen there without them: only where the outer side lies right behind does the lining go
            good = np.bincount(f[bad], (f2[bad] >= 0) & (s2[bad] > .05) & (np.abs(d2[bad] - d1[bad]) < .02), len(F)) >= .6 * np.maximum(np.bincount(f[bad], minlength=len(F)), 1)
            stay |= ~k & ~good
            k |= stay
            if k.all():
                break
            m["F" + t], m["uvF" + t], m["region" + t], stay, changed = m["F" + t][k], m["uvF" + t][k], m["region" + t][k], stay[k], True
        if not check and "--turn" in sys.argv:
            changed |= turn(m, t, V, seen, t1, s1, d1)
        said.append((t, round(first * 100, 2), round(lost * 100, 2)))
    print(id, "lining seen at", ", ".join(f"level {t}: {a} %" for t, a, _ in said if a > 0) or "no level", "| nothing there:", " ".join(f"{b}" for *_, b in said), flush=True)
    if changed and not check:
        f = library.ITEMS / id / "mesh.npz"
        q = f.with_name("mesh.tmp.npz")
        np.savez_compressed(q, **m)
        os.replace(q, f)


def colours(id, check=False, n=100):
    """A coarse face can sit at the wrong place of the picture: light lining on the outside of black shoes. Looks at the thing from nine sides, compares the dye under every ray
    with the one the finest level shows there, and gives a face that is mostly wrong the picture of the face seen there. Not for printed cloth: there a face covers many colours."""
    it, p = library.item(id), library.ITEMS / id / "mask.png"
    if not p.exists():
        return print(id, "has no dyes")
    M, m, V = np.asarray(Image.open(p).convert("RGB")), dict(it.mesh), it.V.astype(np.float64)
    P, O, D = V[np.unique(m["F"])], [], []
    for Q in (P[P[:, 0] > 0], P[P[:, 0] < 0]) if it.slot in ("shoes", "gloves", "earrings") else (P,):  # each of a pair by itself: its brother stands in the way
        for w in np.array([(-1, -.25, -1), (1, -.25, -1), (1, -.25, 1), (-1, -.25, 1), (0, -.1, -1), (0, -.1, 1), (0, -1, -.15), (-1, .35, -.2), (1, .35, .2)]):
            if not len(Q):  # an earring for one ear
                continue
            w = w / np.linalg.norm(w)
            r = np.cross(w, (0, 1, 0))
            r /= np.linalg.norm(r)
            u, c = np.cross(r, w), (Q.max(0) + Q.min(0)) / 2
            a, b = (Q - c) @ r, (Q - c) @ u
            x, y = np.meshgrid(np.linspace(a.min(), a.max(), n + 2)[1:-1], np.linspace(b.min(), b.max(), n + 2)[1:-1])
            O.append((c + x[..., None] * r + y[..., None] * u - w * (np.abs((Q - c) @ w).max() + .01)).reshape(-1, 3))
            D.append(np.broadcast_to(w, (n * n, 3)))
    O, D = np.concatenate(O), np.concatenate(D)

    def under(q):
        c = M[np.clip(((1 - q[:, 1] % 1) * M.shape[0]).astype(int), 0, M.shape[0] - 1), np.clip((q[:, 0] % 1 * M.shape[1]).astype(int), 0, M.shape[1] - 1)]
        return np.where(c.max(1) > 128, c.argmax(1), 3)

    def cast(F):
        S = geom.Surface(V, F)
        h = S.raycast(O, D)
        tri, dist = h[:2] if np.issubdtype(np.asarray(h[0]).dtype, np.integer) else h[1::-1]
        k = np.maximum(tri, 0)
        A, dist = V[S.T[k]], np.where(tri >= 0, dist, 9.)
        e, f, d = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0], O + D * dist[:, None] - A[:, 0]
        N = np.cross(e, f)
        L = (N * N).sum(1) + 1e-20
        g = S.face_of_tri[k]
        return tri >= 0, dist, g, (np.cross(d, f) * N).sum(1) / L, (np.cross(e, d) * N).sum(1) / L, (S.T[k] == F[g][:, [0, 1, 2]]).all(1)

    def dye(h, uv, U):
        w = uv[np.where(h[5][:, None], U[h[2]][:, [0, 1, 2]], U[h[2]][:, [0, 2, 3]])]
        return under(w[:, 0] + h[3][:, None] * (w[:, 1] - w[:, 0]) + h[4][:, None] * (w[:, 2] - w[:, 0]))

    F1, U1, uv, said, changed = geom.as_quads(m["F"]), geom.as_quads(m["uvF"]), np.asarray(m["uv"]), [], False
    h1, X1 = cast(F1), V[F1].mean(1)
    d1 = dye(h1, uv, U1)
    for t in ("3", "4"):
        if "F" + t not in m:
            continue
        F, U, R, new = geom.as_quads(m["F" + t]), geom.as_quads(m["uvF" + t]).copy(), m["region" + t].copy(), []
        h = cast(F)
        ok, f, d = h1[0] & h[0] & (np.abs(h1[1] - h[1]) < .02), h[2], dye(h, uv, U)
        wrong = 100 * (ok & (d != d1)).sum() / max(ok.sum(), 1)
        rays, same = np.bincount(f[ok], minlength=len(F)), np.bincount(f[ok & (d == d1)], minlength=len(F))
        kinds = np.stack([np.bincount(f[ok & (d1 == k)], minlength=len(F)) for k in range(4)], 1)
        best, tri, mid = kinds.argmax(1), geom.is_tri(F), V[F].mean(1)
        for g in np.nonzero((rays >= 3) & (same < .35 * rays) & (kinds.max(1) > .65 * rays))[0]:
            c = np.unique(h1[2][ok & (f == g) & (d1 == best[g])])
            for j in c[np.argsort(np.linalg.norm(X1[c] - mid[g], axis=1))][:6]:
                w = uv[U1[j]]
                if (under(np.concatenate([w, w.mean(0)[None], (w + w.mean(0)) / 2])) == best[g]).all():  # not a face at the border of two colours
                    k = len(uv) + len(new)
                    new.extend(w)
                    U[g], R[g] = ([k, k + 1, k + 2, k + 2] if tri[g] else [k, k + 1, k + 2, k + 3]), m["region"][j]
                    break
        if new:
            uv, changed = np.concatenate([uv, np.array(new)]).astype(uv.dtype), True
            m["uv"], m["uvF" + t], m["region" + t] = uv, U.astype(np.int32), R
        said.append(f"level {t}: {wrong:.1f} -> {100 * (ok & (dye(h, uv, U) != d1)).sum() / max(ok.sum(), 1):.1f} % in {len(new) // 4} faces")
    print(id, "wrong colour at", ", ".join(said), flush=True)
    if changed and not check:
        f = library.ITEMS / id / "mesh.npz"
        q = f.with_name("mesh.tmp.npz")
        np.savez_compressed(q, **m)
        os.replace(q, f)


if __name__ == "__main__":
    for i in [a for a in sys.argv[1:] if not a.startswith("--")]:
        (colours if "--colours" in sys.argv else lining if "--lining" in sys.argv else clear)(i, "--check" in sys.argv)
