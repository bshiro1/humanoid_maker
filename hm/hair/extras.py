"""Things around the hair: elastics and beads, hats that press on it, joints for hair that swings."""
from __future__ import annotations

import numpy as np

from .. import geom, model
from ..scene import Material, Mesh
from . import build as BL
from . import options as O
from . import space as S

nrm = S.nrm


# ---------------------------------------------------------------- bands and beads
def torus(at, axis, R, r, n, m, stretch=1.0):
    x = nrm(np.cross(axis, [.13, .9, .31]))
    y = np.cross(axis, x)
    a, b = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(m) * 2 * np.pi / m, indexing="ij")
    rad = R + r * np.cos(b)
    V = at + (rad * np.cos(a))[..., None] * x + (rad * np.sin(a))[..., None] * y + (r * stretch * np.sin(b))[..., None] * axis
    i = np.arange(n)[:, None] * m + np.arange(m)[None]
    k = lambda di, dj: np.roll(np.roll(i, -di, 0), -dj, 1).ravel()
    return V.reshape(-1, 3), np.stack([k(0, 0), k(1, 0), k(1, 1), k(0, 1)], 1)


def add_ties(ch, scene, H, tier):
    ties = [t for t in H.meta.get("ties", []) if t.get("r", 0) > 0]
    look = ch["hair.tie"]
    if not ties or look == "none":
        return
    n, m = {1: (28, 12), 2: (14, 7), 3: (9, 5), 4: (6, 4)}[tier]
    V, F, off = [], [], 0
    for t in ties[: {1: 400, 2: 60, 3: 24, 4: 8}[tier]]:
        r = float(t["r"])
        kind = t.get("kind", "tie")
        if kind == "bead":
            v, f = torus(t["at"], nrm(t["axis"]), r * .95, r * .55, max(n // 2, 6), max(m // 2, 4), 1.5)
        else:
            big = {"scrunchie": .95, "cuff": .34}.get(look, .30) if kind == "tie" else .22
            v, f = torus(t["at"], nrm(t["axis"]), r * (1.0 + big * .6), max(r * big, .0009), n, m, 3.0 if look == "cuff" else 1.25)
            if look == "scrunchie" and kind == "tie":  # gathered cloth
                g = v - t["at"]
                v = t["at"] + g * (1 + .16 * S.vnoise(g * 1000, 5.0, 3))[:, None]
        V.append(v)
        F.append(f + off)
        off += len(v)
    V, F = np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32)
    col = tuple(O._lin(ch["hair.tie_color"]))
    metal = look == "cuff"
    scene.add_material(Material("hair_tie", "metal" if metal else "cloth" if look == "scrunchie" else "plastic", col, roughness=.25 if metal else .75 if look != "elastic" else .5, metallic=1.0 if metal else 0.0))
    scene.add_mesh(Mesh("hair_ties", "accessory", V, F, np.zeros((len(V), 2), np.float32) + .5, F.copy(), "hair_tie", weights_at(ch, V), {}, meta={"two_sided": False}))


def weights_at(ch, V, long=True):
    """Head bone; below the jaw over to the neck and the upper back."""
    import scipy.sparse as sp

    b = model.base()
    ids = [b.deform_names.index(n) for n in ("head", "neck", "spine_3")]
    hy = BL.body(ch).h(np.asarray(V, np.float64))[:, 1]
    a = S.sstep(3.5, -7, hy) * long
    c = S.sstep(-5, -14, hy)
    w = np.stack([1 - a, a * (1 - c), a * c], 1).astype(np.float32)
    M = sp.csr_matrix((w.ravel(), np.tile(np.array(ids, np.int32), len(w)), np.arange(0, w.size + 1, 3, dtype=np.int32)), shape=(len(w), len(b.deform_names)))
    M.eliminate_zeros()
    return M


# ---------------------------------------------------------------- hats
def under_hat(ch, scene, H):
    """Press the hair into a hat (mode tuck, or inside: a closed helmet that keeps all of it). What comes out below the hat stays as it was."""
    hw = scene.meta.get("headwear") or {}
    if not hw or H is None:
        return H
    if hw.get("mode") == "hide":
        return None
    if hw.get("mode") == "on":
        return laid_on(ch, scene, H)
    room = hat_room(ch, scene)
    if room is None:
        return H
    c, na, el, on = room[:4]
    P2 = pressed(room, H.P)
    import dataclasses

    seg0, seg1 = np.linalg.norm(np.diff(H.P, axis=1), axis=2).sum(1), np.linalg.norm(np.diff(P2, axis=1), axis=2).sum(1)
    ok = seg1 < seg0 * 1.8 + .01  # hair that would have to jump over the brim stays inside
    H = dataclasses.replace(H, P=P2.astype(np.float32), meta=dict(H.meta))
    H.meta["ties"] = [t for t in H.meta.get("ties", []) if not _covered(t["at"], c, na, el, on)]
    return H if ok.all() else pick(H, ok)


def laid_on(ch, scene, H):
    """A flower or a bow (mode "on") lies on the hair, however thick it is: H.meta["seat"] says how it has to move (matrix, point of its foot, where that goes), see seat(). The hair below it is laid flat.
    A bow (item with "tie") goes to the ribbon of a ponytail when there is one."""
    import dataclasses

    hw = scene.meta["headwear"]
    m = next((q for q in scene.meshes if q.name == hw.get("mesh")), None)
    if m is None or H is None or not len(H.P):
        return H
    V, c = np.asarray(m.V, np.float64), BL.body(ch).back(S.CENTRE[None])[0]
    u = nrm(V.mean(0) - c)
    t = (V - c) @ u
    foot, wide = float(np.quantile(t, .01)), float(np.quantile(np.linalg.norm(V - c - t[:, None] * u, axis=1), .85))
    H = dataclasses.replace(H, meta=dict(H.meta))
    ties = [q for q in H.meta.get("ties", []) if q.get("kind") == "tie" and q.get("r", 0) > 0]
    if hw.get("tie") and ties:
        q = max(ties, key=lambda q: q["at"][1])
        up, ax = np.array([0, 1.0, 0]), nrm(np.asarray(q["axis"], float))
        over = up - ax * (up @ ax)
        over = nrm(over) if np.linalg.norm(over) > .25 else nrm(np.asarray(q["at"], float) - c)
        n = nrm(over * .55 + ax * .9)

        def frame(z):
            x = nrm(np.cross(up, z) if abs(z @ up) < .95 else np.array([1.0, 0, 0]))
            return np.stack([x, np.cross(z, x), z], 1)

        H.meta["seat"] = frame(n) @ frame(u).T, c + u * foot, np.asarray(q["at"], float) + over * float(q["r"]) * 1.05 + ax * .004
        return H
    X = H.P.reshape(-1, 3).astype(np.float64) - c
    h = X @ u
    off = np.linalg.norm(X - h[:, None] * u, axis=1)
    near = (off < .7 * wide) & (h > .4 * foot)
    if near.sum() < 20:
        return H
    out = max(float(np.quantile(h[near], .85)) - .003 - foot, 0.0)
    w = S.sstep(1.4 * wide, .8 * wide, off) * (h > 0)
    P = X - u * (np.maximum(h - foot - out, 0) * w)[:, None] + c
    H.meta["seat"] = np.eye(3), np.zeros(3), u * out
    return dataclasses.replace(H, P=P.reshape(H.P.shape).astype(np.float32))


def seat(scene, H):
    """Moves a flower or a bow onto the hair it is worn in (once)."""
    hw = scene.meta.get("headwear") or {}
    m = next((q for q in scene.meshes if q.name == hw.get("mesh")), None)
    if m is None or H is None or hw.get("mode") != "on" or "seat" not in H.meta or m.meta.get("seated"):
        return
    M, a, b = H.meta["seat"]
    m.V = ((np.asarray(m.V, np.float64) - a) @ np.asarray(M).T + b).astype(np.float32)
    m.meta["seated"] = True


def hat_room(ch, scene):
    """How far hair may stand off the scalp in every direction seen from the middle of the head: (middle, directions around, heights, where the hat is, table (around, heights, 2: skull, room)). None without a hat that presses hair."""
    hw = scene.meta.get("headwear") or {}
    m = next((q for q in scene.meshes if q.name == hw.get("mesh")), None)
    if m is None or hw.get("mode") in ("hide", "on"):
        return None
    F = BL.body(ch)
    c = F.back(S.CENTRE[None])[0]
    na, ne = 96, 60
    az, el = (np.arange(na) + .5) / na * 2 * np.pi - np.pi, np.radians(np.linspace(-60, 90, ne))
    A, E_ = np.meshgrid(az, el, indexing="ij")
    D = np.stack([np.sin(A) * np.cos(E_), np.sin(E_), np.cos(A) * np.cos(E_)], -1).reshape(-1, 3)
    surf = geom.Surface(m.V, m.F)
    hat = surf.raycast(np.tile(c, (len(D), 1)), D)[0].reshape(na, ne)
    skull = F.surf.raycast(c + D * .4, -D)[0].reshape(na, ne)
    skull = .4 - np.where(skull < .4, skull, .3)
    on = (hat < .40) & (hat > skull - .004)
    if on.mean() < .03:
        return None
    room = np.where(on, np.maximum(hat - skull - .0022, .0008), .5)
    # where the hat touches the head the hair is flat, from there it widens slowly: also under a brim, or it would come out through the seam of crown and brim
    from scipy.ndimage import distance_transform_edt

    tight = on & (room < .030)
    tight = tight if tight.any() else on
    pad = np.concatenate([tight[-24:], tight, tight[:24]])
    d, i = distance_transform_edt(~pad, return_indices=True)
    d, i = d[24:-24], i[:, 24:-24]
    rm = np.concatenate([room[-24:], room, room[:24]])[i[0], i[1]]
    lim = rm + .0012 * d ** 1.7
    room = np.where(on, np.minimum(room, lim), lim)
    k = np.arange(ne)
    top = np.where(tight.any(1), (tight * k).max(1), ne)[:, None]  # above the band nobody sees it: there it lies flat, or it would come through the folds of a tall soft crown
    room = np.where(on & (k > top), np.minimum(room, .004), room)
    y = m.V[:, 1]
    return c, na, el, on, np.stack([skull, room], -1), float(y.min() + .25 * np.ptp(y)) if hw.get("mode") == "inside" else None


def pressed(hat, X):
    """Points (..., 3) of hair moved in under the hat, hat: from hat_room."""
    c, na, el, on, table, low = hat
    ne, skull, room = len(el), table[..., 0], table[..., 1]
    P = np.asarray(X).reshape(-1, 3).astype(np.float64)
    q = P - c
    r = np.linalg.norm(q, axis=1)
    u = q / r[:, None]
    fa, fe = (np.arctan2(u[:, 0], u[:, 2]) + np.pi) / (2 * np.pi) * na - .5, (np.arcsin(np.clip(u[:, 1], -1, 1)) - el[0]) / (el[-1] - el[0]) * (ne - 1)
    ia, ie = np.floor(fa).astype(int), np.clip(np.floor(fe).astype(int), 0, ne - 2)
    wa, we = fa - ia, np.clip(fe - ie, 0, 1)
    look = lambda T: (T[ia % na, ie] * (1 - wa) + T[(ia + 1) % na, ie] * wa) * (1 - we) + (T[ia % na, ie + 1] * (1 - wa) + T[(ia + 1) % na, ie + 1] * wa) * we
    sk, rm = look(skull), look(room)
    rise = np.maximum(r - sk, 0)
    lim = np.where(fe > -.5, rm, .5)
    new = np.where(rise > lim * .6, lim * (1 - .4 * np.exp(-(rise - lim * .6) / np.maximum(lim * .4, 1e-5))), rise)
    P = np.where((rise > 0)[:, None], c + u * (sk + new)[:, None], P)
    if low is not None:  # a closed helmet: long hair lies around the neck inside its ring instead of coming out through it
        k = P[:, 1] < low
        o = P[k][:, [0, 2]] - c[[0, 2]]
        P[k] = np.insert(c[[0, 2]] + o * np.minimum(.085 / np.maximum(np.linalg.norm(o, axis=1), 1e-6), 1)[:, None], 1, low, axis=1)
    return P.reshape(np.shape(X))


def closed(scene):
    """The hat lets no eye through: not a veil, not a glass dome."""
    hw = scene.meta.get("headwear") or {}
    m = next((q for q in scene.meshes if q.name == hw.get("mesh")), None)
    if m is None or hw.get("mode") != "tuck":
        return False
    return all(q.kind != "glass" and q.alpha > .99 and "alpha" not in q.maps for q in (scene.materials[x] for x in m.materials if x in scene.materials))


def hidden(hat, V, F):
    """Faces that lie wholly under the hat, a finger or more away from its edge: nobody sees them, and on the lower tiers their flat triangles would come through the cloth."""
    from scipy.ndimage import binary_erosion

    c, na, el, on = hat[:4]
    pad = np.concatenate([on[-8:], on, on[:8]])
    pad = np.concatenate([pad, np.ones((len(pad), 4), bool) & pad[:, -1:]], 1)  # the pole of the grid is no edge
    deep = binary_erosion(pad, iterations=4)[8:-8, :len(el)]
    q = np.asarray(V, np.float64) - c
    r = np.linalg.norm(q, axis=1)
    u = q / np.maximum(r, 1e-9)[:, None]
    i = np.floor((np.arctan2(u[:, 0], u[:, 2]) + np.pi) / (2 * np.pi) * na).astype(int) % na
    j = np.clip(np.round((np.arcsin(np.clip(u[:, 1], -1, 1)) - el[0]) / (el[-1] - el[0]) * (len(el) - 1)).astype(int), 0, len(el) - 1)
    return (deep[i, j] & (r < .32))[F].all(1)


def _covered(p, c, na, el, on):
    q = np.asarray(p) - c
    u = q / np.linalg.norm(q)
    i, j = int((np.arctan2(u[0], u[2]) + np.pi) / (2 * np.pi) * na) % na, int(np.clip((np.arcsin(np.clip(u[1], -1, 1)) - el[0]) / (el[-1] - el[0]) * (len(el) - 1), 0, len(el) - 1))
    return bool(on[i, j])


def pick(H, ok):
    """Some of the strands."""
    import dataclasses

    meta = dict(H.meta, edge=H.meta["edge"][ok])
    for k in ("tube", "tied"):
        if meta.get(k) is not None:
            meta[k] = np.asarray(meta[k])[ok]
    return dataclasses.replace(H, **{f: getattr(H, f)[ok] for f in ("P", "R", "L", "unit", "lock", "kind", "side", "order")}, meta=meta)


# ---------------------------------------------------------------- joints
def chains(ch, H, most=8):
    """Joint positions down the hair for spring bones: tails and braids first, otherwise thick strands of long loose hair."""
    out = [np.asarray(c, float) for c in H.meta.get("chains", []) if len(c) > 2]
    if out:
        return [_even(c) for c in out[:16]]
    F = BL.body(ch)
    tip = F.h(H.P[:, -1])
    ok = (H.L > .20) & (tip[:, 1] < 1.0) & (H.kind == 0)
    if ok.sum() < 300:
        return []
    P = H.P[ok]
    i = np.nonzero(F.h(P.reshape(-1, 3))[:, 1].reshape(P.shape[:2]) < 6.5, )
    a = np.arctan2(tip[ok, 0], tip[ok, 2] - 2.0)
    q = np.quantile(a, np.linspace(0, 1, most + 1))
    for j in range(most):
        m = (a >= q[j]) & (a <= q[j + 1])
        if m.sum() < 40:
            continue
        C = P[m].mean(0)
        low = F.h(C)[:, 1] < 7.0
        if low.sum() > 3:
            out.append(_even(C[low]))
    return out


def _even(C, step=.055):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    n = int(np.clip(round(s[-1] / step), 2, 8)) + 1
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, C[:, k]) for k in range(3)], 1).astype(np.float32)
