"""Finds and repairs triangles of the light versions (tiers 2 to 4) that run across the seams of their picture: python tools/outfit_seams.py [ids|slot:head ...] [--check] [--tiers 34]

An imported mesh often has a picture cut into many small pieces. When its triangles are made fewer, some reach from one piece into another and show whatever lies between them: bright
triangles on a dark helmet, a strip of lining on a skirt. Every triangle is compared with the full mesh in the same place (colour, mask); where it is wrong it gets the piece of the full
mesh under its middle, carried on straight, or just that one spot if that fits better. Without ids: everything.
Before that `across` puts every triangle whose corners lie on different pieces on one piece of the picture: also for garments without a colour picture, whose baked shade is black between
the pieces (the black triangle beside the neckline of tunic_sash)."""
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom  # noqa: E402
from hm.outfit import fit, library  # noqa: E402

B = np.array([(1 / 3, 1 / 3, 1 / 3), (.7, .15, .15), (.15, .7, .15), (.15, .15, .7), (.45, .45, .1), (.45, .1, .45), (.1, .45, .45)])
WRONG = 26  # mean difference of 255 from which a triangle counts as wrong


def pictures(it):
    """Colour and mask as one small picture (h, w, channels), or None."""
    out = []
    for n in ("color", "mask", "alpha"):
        a = it.picture(n)
        if a is None:
            continue
        a = a[..., None] if a.ndim == 2 else a[..., :3]
        k = max(1, a.shape[0] // 512)
        a = a[: a.shape[0] // k * k, : a.shape[1] // k * k].astype(np.float32)
        a = a.reshape(a.shape[0] // k, k, a.shape[1] // k, k, -1).mean((1, 3))
        out.append((a, 1.0 if n == "color" else 2.0))
    return out


def look(pics, uv):
    out = []
    for a, w in pics:
        h, wd = a.shape[:2]
        x = np.clip((uv[..., 0] % 1.0) * wd, 0, wd - 1).astype(int)
        y = np.clip((1 - uv[..., 1] % 1.0) * h, 0, h - 1).astype(int)  # the last row of the picture is v = 0
        out.append(a[y, x] * w)
    return np.concatenate(out, -1)


def tris(F, U):
    """Quads and triangles (last id repeated) as triangles, with the face each comes from."""
    q = F[:, 3] != F[:, 2]
    i = np.arange(len(F))
    return np.concatenate([F[:, :3], F[q][:, [0, 2, 3]]]), np.concatenate([U[:, :3], U[q][:, [0, 2, 3]]]), np.concatenate([i, i[q]])


def across(it, tier):
    """Triangles whose corners lie far apart in the picture (on two pieces of it, or on both sides of a seam) get all three corners on the side that their middle belongs to: a corner takes
    the point of the full mesh that is close to it and close to where the picture would go on straight. Returns (how many, share of the surface, F, uvF, region, new uv points) or None."""
    from scipy.spatial import cKDTree

    if f"F{tier}" not in it.mesh:
        return None
    F, U, r = it._lod(tier)
    V, uv = it.V.astype(np.float64), it.uv.astype(np.float64)
    T1, U1, _ = tris(it.F, it.uvF)
    T, UT, at = tris(F, U)
    long = lambda P, Q: np.linalg.norm(P[Q] - P[np.roll(Q, -1, 1)], axis=2).max(1)
    e1, u1 = long(V, T1), long(uv, U1)
    k = e1 > 1e-4
    if not k.any():
        return None
    s = np.median(u1[k] / e1[k])  # picture per metre
    if np.mean(u1[k] > 3 * s * e1[k] + .02 * s) > .02:  # the full mesh has it too: a small thing whose picture is stretched
        return None
    size = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    bad = np.nonzero((long(uv, UT) > 2.6 * s * long(V, T) + .012 * s) & (size > 1e-7))[0]
    if not len(bad):
        return None
    X = V[T[bad]]
    m = geom.Surface(V, T1).closest(X.mean(1))[0]
    P, Q = V[T1[m]], uv[U1[m]]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    g = np.linalg.inv(np.stack([np.stack([(e1 * e1).sum(1), (e1 * e2).sum(1)], 1), np.stack([(e1 * e2).sum(1), (e2 * e2).sum(1)], 1)], 1) + np.eye(2) * 1e-14)
    d = X - P[:, :1]
    c = np.clip(np.einsum("nij,nkj->nki", g, np.stack([np.einsum("nkd,nd->nk", d, e1), np.einsum("nkd,nd->nk", d, e2)], 2)), -400, 400)
    on = Q[:, None, 0] + c[..., :1] * (Q[:, 1] - Q[:, 0])[:, None] + c[..., 1:] * (Q[:, 2] - Q[:, 0])[:, None]
    reach = 1.5 * s * long(V, T[bad])[:, None, None]
    mid = Q.mean(1)[:, None]
    on = mid + np.clip(on - mid, -reach, reach)
    n = len(uv)
    pair = np.unique(T1.ravel().astype(np.int64) * n + U1.ravel())
    pv, pu = pair // n, pair % n
    j = pu[cKDTree(np.c_[V[pv], uv[pu] / s]).query(np.c_[X.reshape(-1, 3), on.reshape(-1, 2) / s])[1]].reshape(-1, 3)
    q = uv[j]
    better = long(uv, j) < .6 * long(uv, UT[bad])
    bad, j, q = bad[better], j[better], q[better]
    if not len(bad):
        return None
    flat = np.abs((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])) < 1e-9
    add = q[flat] + np.array([(0, 0), (2e-4, 0), (0, 2e-4)])  # all three on the edge of the piece: one little spot of it
    UT = UT.copy()
    UT[bad] = j
    UT[bad[flat]] = n + np.arange(3 * len(add)).reshape(-1, 3)
    f = np.zeros(len(F), bool)
    f[at[bad]] = True
    k = f[at]
    tail = lambda x: np.concatenate([x, x[:, 2:3]], 1)
    return len(bad), float(size[bad].sum() / size.sum()), np.concatenate([F[~f], tail(T[k])]), np.concatenate([U[~f], tail(UT[k])]), np.concatenate([r[~f], r[at[k]]]), add.reshape(-1, 2)


def put(it, tier, F, U, r, add):
    """Write one tier; returns the item as it is now."""
    m = dict(it.mesh)
    m |= {f"F{tier}": F.astype(np.int32), f"uvF{tier}": U.astype(np.int32), f"region{tier}": r.astype(np.uint8), "uv": np.concatenate([m["uv"], add.astype(m["uv"].dtype)])}
    f = it.folder / "mesh.npz"
    if os.environ.get("KEEP"):  # a folder for what was there before
        np.savez_compressed(pathlib.Path(os.environ["KEEP"]) / f"{it.id}_{tier}.npz", F=it.mesh[f"F{tier}"], uvF=it.mesh[f"uvF{tier}"], region=it.mesh[f"region{tier}"], n_uv=len(it.uv))
    q = f.with_name("mesh.tmp.npz")
    np.savez_compressed(q, **m)
    os.replace(q, f)
    return library.Item(json.loads((it.folder / "item.json").read_text(encoding="utf8")), it.folder)


def repair(it, tier, check=False):
    F, U, r = it.lod(tier)
    if f"F{tier}" not in it.mesh:
        return 0, 0, None
    pics = pictures(it)
    if not pics:
        return 0, 0, None
    V, uv = it.V.astype(np.float64), it.uv.astype(np.float64)
    T1, U1, _ = tris(it.F, it.uvF)
    a, b = uv[U1[:, 1]] - uv[U1[:, 0]], uv[U1[:, 2]] - uv[U1[:, 0]]
    if np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2 < .06:  # pieces of a few pixels: nothing to compare here, see tools/outfit_flat.py
        return 0, 0, None
    S = geom.Surface(V, T1)
    T, UT, at = tris(F, U)
    P = np.einsum("sk,nkd->nsd", B, V[T])
    t, b, _, _ = S.closest(P.reshape(-1, 3))
    true = look(pics, np.einsum("nk,nkd->nd", np.asarray(b), uv[U1[t]])).reshape(len(T), len(B), -1)
    err = lambda q: np.abs(look(pics, q) - true).mean((1, 2))
    now = np.einsum("sk,nkd->nsd", B, uv[UT])
    e0 = err(now)
    size = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    # the piece of the full mesh under the middle, carried on straight
    m = t.reshape(len(T), len(B))[:, 0]
    X, Q = V[T1[m]], uv[U1[m]]
    e1, e2 = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]
    g = np.linalg.inv(np.stack([np.stack([(e1 * e1).sum(1), (e1 * e2).sum(1)], 1), np.stack([(e1 * e2).sum(1), (e2 * e2).sum(1)], 1)], 1) + np.eye(2) * 1e-14)
    d = V[T] - X[:, :1]
    c = np.einsum("nij,nkj->nki", g, np.stack([np.einsum("nkd,nd->nk", d, e1), np.einsum("nkd,nd->nk", d, e2)], 2))
    on = np.clip(Q[:, None, 0] + c[..., :1] * (Q[:, 1] - Q[:, 0])[:, None] + c[..., 1:] * (Q[:, 2] - Q[:, 0])[:, None], .001, .999)
    mid = np.einsum("nk,nkd->nd", np.asarray(b).reshape(len(T), len(B), 3)[:, 0], Q)
    spot = np.repeat(mid[:, None], 3, 1) + np.array([(0, 0), (2e-4, 0), (0, 2e-4)])
    ea, eb = err(np.einsum("sk,nkd->nsd", B, on)), err(np.einsum("sk,nkd->nsd", B, spot))
    new, e = np.where((ea <= eb)[:, None, None], on, spot), np.minimum(ea, eb)
    bad = (e0 > WRONG) & (e < .6 * e0)
    share = float(size[bad].sum() / size.sum())
    if check or not bad.any():
        return int(bad.sum()), share, None
    # faces with a wrong triangle become triangles, the others stay as they are
    f = np.zeros(len(F), bool)
    f[at[bad]] = True
    k = f[at]
    add = new[bad].reshape(-1, 2)
    UT = UT.copy()
    UT[bad] = len(uv) + np.arange(len(add)).reshape(-1, 3)
    tail = lambda a: np.concatenate([a, a[:, 2:3]], 1)
    return int(bad.sum()), share, (np.concatenate([F[~f], tail(T[k])]), np.concatenate([U[~f], tail(UT[k])]), np.concatenate([r[~f], r[at[k]]]), add)


def one(id, tiers="234", check=False):
    t0, note = time.time(), []
    it = library.Item(json.loads((library.ITEMS / id / "item.json").read_text(encoding="utf8")))
    for t in map(int, tiers):
        new = across(it, t)
        if new is not None:
            note.append(f"t{t}: {new[0]} across ({100 * new[1]:.1f} %)")
            if not check:
                it = put(it, t, *new[2:])
        if "--across" in sys.argv or fit._lined(it) is not None:  # where two sheets of different cloth lie close together, the comparison takes the lining for the cloth
            continue
        n, share, new = repair(it, t, check)
        if n:
            note.append(f"t{t}: {n} ({100 * share:.1f} %)")
        if new is not None:
            it = put(it, t, *new)
    if note or not check:
        print(id, ", ".join(note) or "fits", f"{time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    T = "234"
    if "--tiers" in sys.argv:
        T = sys.argv[sys.argv.index("--tiers") + 1]
        a.remove(T)
    cat = library.catalogue()
    ids = [i for x in a for i in ([k for k, d in cat.items() if d["slot"] == x[5:]] if x.startswith("slot:") else [x])] or sorted(cat)
    for i in ids:
        try:
            one(i, T, "--check" in sys.argv)
        except Exception as e:
            print(i, "failed:", type(e).__name__, e, flush=True)
    print("DONE", flush=True)
