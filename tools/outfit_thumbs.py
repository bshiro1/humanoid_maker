"""Small pictures of clothes without Blender.

    outfit_thumbs.py                        thumb.jpg (256x320) for every item that has none or changed since; --all for all of them
    outfit_thumbs.py id id ...              only these
    outfit_thumbs.py --sheet out.jpg id ... one contact sheet instead (--cols 8, --size 184x230, --body woman|man|both, --view side, --slot top)
    outfit_thumbs.py --looks out.jpg id ... complete outfits (--back for the back)
"""
from __future__ import annotations

import argparse
import functools
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import cv2  # noqa: E402

from hm import geom, model, softrender as sr  # noqa: E402
from hm.character import Character  # noqa: E402
from hm.outfit import fit, library, paint, wear  # noqa: E402

VIEW = {"front": (0, 0, 1), "three": (.62, .06, 1), "side": (1, .05, .12), "back": (0, .05, -1), "back3": (-.6, .1, -1), "top": (.35, .75, 1), "low": (.4, -.35, 1), "hand": (.95, .35, 1)}
SKIN = np.array([.50, .43, .39])  # a mannequin, not a person


class Body:
    """What the fitting code needs of a character, for a fixed body."""

    def __init__(self, shape, sex=.5, values=None):
        self.shape, self.sex, self.values, self._c = shape, sex, values or {}, {}

    def cached(self, key, fn, *deps):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]


@functools.lru_cache(maxsize=None)
def _shape(who):
    p = {"woman": {"identity.sex": 0, "body.bmi": 21, "body.height": 170}, "man": {"identity.sex": 1, "body.bmi": 24, "body.height": 180}, "heavy_woman": {"identity.sex": 0, "body.bmi": 35}, "strong_man": {"identity.sex": 1, "body.bmi": 29, "body.muscle": 1}}[who]
    return Character({"params": p | {"outfit.look": "underwear", "identity.distinct": .3, "shoes.item": "none"}})


@functools.lru_cache(maxsize=64)
def body(who, heel=0.0):
    c = _shape(who)
    return Body(Character._tiptoe(c.shape, heel) if heel >= .004 else c.shape, c.sex, c.values)


def dress(who, worn):
    """worn: list of (item, style). Returns the body, the placed garments and the hidden skin."""
    heel = max([float(i.info.get("heel", 0)) for i, _ in worn if i.slot == "shoes"], default=0.0)
    ch = body(who, heel)
    placed = fit.dress(ch, worn)
    V = ch.shape.V.astype(np.float64)
    N = ch.cached("skin_normals", lambda: geom.vertex_normals(V, fit.skin()[0]))
    return ch, placed, fit.hide(placed, V, N)


def env(d, rough):
    """Light of a photo studio from direction d, blurred by roughness."""
    k = (.05 + .9 * rough)[:, None]
    up = .5 + .5 * d[:, 1:2]
    out = (.07 + .30 * up ** 1.5) * np.array([1, 1.02, 1.06])
    for p, w, e, c in (((-.55, .62, .55), .22, 5.0, (1, .96, .90)), ((.85, .25, .45), .16, 1.6, (.9, .97, 1.08)), ((.3, .5, -.8), .18, 2.6, (1, 1, 1.05)), ((0, 1, .1), .3, 1.6, (1, 1, 1))):
        a = np.clip(d @ geom.normalize(np.array(p, float)), -1, 1)[:, None]
        t = 1 - w * .5
        s = np.clip((a - (t - k)) / (2 * k), 0, 1)
        out = out + e * s * s * (3 - 2 * s) * np.minimum(1, w / (w + k * 1.6)) * np.array(c)
    return out


def look_up(a, x, y, w=2048):
    """Picture values at pixel positions (OpenCV wants a rectangle of them)."""
    n = len(x)
    k = -(-n // w) * w
    p = lambda q: np.pad(q, (0, k - n)).reshape(-1, w)
    out = cv2.remap(a, p(x), p(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape((k,) + a.shape[2:])[:n]


def render(ch, placed, hidden, view="three", center=None, height=None, size=(256, 320), maps=None, tex=512, ss=2, bg=(.62, .63, .65), skin=SKIN):
    """A studio picture (H, W, 3) uint8."""
    W, H = size[0] * ss, size[1] * ss
    V = ch.shape.V.astype(np.float64)
    SF = fit.skin()[0]
    SF = SF[~hidden[SF].all(1)]
    P, T, own, uvs = [V], [geom.triangulate(SF)[0]], [np.zeros(len(geom.triangulate(SF)[0]), int)], [np.zeros((len(geom.triangulate(SF)[0]), 3, 2))]
    n, mats = len(V), [None]
    clear = [False]
    N = [geom.vertex_normals(V, fit.skin()[0])]
    for p in placed:
        f, uf, _ = p.item.lod(1)
        if p.hidden is not None:
            k = ~p.hidden[f].all(1)
            f, uf = f[k], uf[k]
        if not len(f):
            continue
        t, tu = geom.triangulate(f)[0], geom.triangulate(uf)[0]
        m = (maps or {}).get(p.item.id) or paint.paint(p.item, {k: v for k, v in p.options.items() if k in ("colors", "fabric", "pattern", "pattern_colors", "pattern_size", "fade", "dirt", "wet")}, int(np.clip(2 ** round(np.log2(p.item.metres / .9 * tex * 2)), 128, 1024)))
        o_ = np.full(len(t), len(mats))
        if "alpha" in m:
            c_ = p.item.uv[tu].mean(1)
            al = m["alpha"] if m["alpha"].ndim == 2 else m["alpha"][..., 0]
            h_, w_ = al.shape
            see = al[np.clip(((1 - c_[:, 1]) * h_).astype(int), 0, h_ - 1), np.clip((c_[:, 0] * w_).astype(int), 0, w_ - 1)]
            solid_ = see > (250 if see.dtype == np.uint8 else .98)
            if solid_.any() and not solid_.all() and p.item.info.get("shell"):
                o_[solid_] += 1
                mats.append(m), clear.append(True)
                m = {k: v for k, v in m.items() if k != "alpha"}
        P.append(p.V), T.append(t + n), own.append(o_), uvs.append(p.item.uv[tu]), N.append(geom.vertex_normals(p.V, p.item.F))
        mats.append(m), clear.append("alpha" in m)
        n += len(p.V)
    P, T, own, uvs, N, clear = np.concatenate(P), np.concatenate(T), np.concatenate(own), np.concatenate(uvs), np.concatenate(N), np.array(clear)
    if center is None:
        center, height = (0, V[:, 1].max() * .5, 0), V[:, 1].max() * 1.1
    d = geom.normalize(np.array(VIEW[view] if isinstance(view, str) else view, float))
    R, o = sr.look_at(np.array(center) + d * 5, center)
    Q = (P - o) @ R.T
    k = H / height
    S = np.stack([W / 2 + Q[:, 0] * k, H / 2 - Q[:, 1] * k, np.maximum(Q[:, 2], 1e-4)], 1)
    grad = np.linspace(1.12, .86, H)[:, None, None]
    img = np.empty((H, W, 3))
    img[:] = np.array(bg) ** 2.2 * grad

    def layer(t_ids, under):
        zb, tri, ba = np.zeros((H, W)), np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32)
        Tk = T[t_ids]
        sr._raster(S, Tk, W, H, zb, tri, ba, 32)
        m = tri >= 0
        if not m.any():
            return under
        t = tri[m]
        w = np.concatenate([ba[m], 1 - ba[m].sum(1, keepdims=True)], 1).astype(float)
        v = Tk[t]
        nrm = geom.normalize(np.einsum("nk,nkd->nd", w, N[v]))
        tv = P[v]
        g = geom.normalize(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]))
        view_ = -R[2]
        nrm = np.where((nrm @ view_)[:, None] < 0, -nrm, nrm)
        col, rough, metal, ao, alpha = np.tile(skin, (len(t), 1)), np.full(len(t), .55), np.zeros(len(t)), np.ones(len(t)), np.ones(len(t))
        ow = own[t_ids][t]
        uv = uvs[t_ids][t]
        st = np.einsum("nk,nkd->nd", w, uv)
        for j in range(1, len(mats)):
            q = ow == j
            if not q.any():
                continue
            M = mats[j]
            h_, w_ = M["base_color"].shape[:2]
            x, y = (st[q, 0] * w_ - .5).astype(np.float32), ((1 - st[q, 1]) * h_ - .5).astype(np.float32)
            get = lambda a: look_up(a, x, y)
            c = get(M["base_color"]).astype(float) / 255
            col[q] = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
            orm = get(M["orm"]).astype(float) / 255
            ao[q], rough[q], metal[q] = orm[:, 0], orm[:, 1], orm[:, 2]
            if "alpha" in M:
                alpha[q] = get(M["alpha"]).astype(float) / 255
            nm = get(M["normal"]).astype(float) / 127.5 - 1
            e1, e2, a1, a2 = tv[q, 1] - tv[q, 0], tv[q, 2] - tv[q, 0], uv[q, 1] - uv[q, 0], uv[q, 2] - uv[q, 0]
            det = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
            ok = np.abs(det) > 1e-14
            det = np.where(ok, det, 1)
            tu = geom.normalize((e1 * a2[:, 1:] - e2 * a1[:, 1:]) / det[:, None])
            tv_ = geom.normalize((-e1 * a2[:, :1] + e2 * a1[:, :1]) / det[:, None])
            nq = nrm[q]
            tu = geom.normalize(tu - nq * np.einsum("nd,nd->n", tu, nq)[:, None])
            tv_ = geom.normalize(tv_ - nq * np.einsum("nd,nd->n", tv_, nq)[:, None])
            nn = geom.normalize(nm[:, :1] * tu + nm[:, 1:2] * tv_ + nm[:, 2:] * nq)
            nrm[q] = np.where(ok[:, None], nn, nq)
        z = np.where(m, Q[Tk[np.maximum(tri, 0)], 2].mean(-1) if False else 0, 0).astype(np.float32)
        z[m] = np.einsum("nk,nk->n", w, Q[v][:, :, 2])
        far = z[m].max() + .05
        zz = np.where(m, z, far).astype(np.float32)
        occ = np.zeros(len(t))
        for r_ in (.012, .035):
            s_ = max(r_ * k, 1)
            occ += np.clip((zz - cv2.GaussianBlur(zz, (0, 0), s_))[m] / (r_ * .8) - .06, 0, .8) * .5
        ao = ao * (1 - occ * .75)
        key, fill, rim = (geom.normalize(R[0] * a + R[1] * b_ - R[2] * c_) for a, b_, c_ in ((-.55, .62, .62), (.8, .1, .55), (.55, .45, -.75)))
        up = .5 + .5 * nrm[:, 1:2]
        light = (up * np.array([.40, .42, .46]) + (1 - up) * np.array([.20, .18, .17])) * ao[:, None]
        for L, c in ((key, (1.7, 1.62, 1.5)), (fill, (.42, .46, .52)), (rim, (.5, .52, .56))):
            light = light + np.maximum(nrm @ L + .08, 0)[:, None] / 1.08 * np.array(c) * (.35 + .65 * ao[:, None])
        refl = 2 * (nrm @ view_)[:, None] * nrm - view_
        refl = np.stack([refl @ R[0], refl @ R[1], -(refl @ R[2])], 1)
        F0 = .04 * (1 - metal[:, None]) + col * metal[:, None]
        fres = F0 + (np.maximum(1 - rough, F0.max(1))[:, None] - F0) * (1 - np.clip(nrm @ view_, 0, 1))[:, None] ** 5
        c = col * (1 - metal[:, None]) * light + env(refl, rough) * fres * (.4 + .6 * ao[:, None])
        a = np.clip(alpha + (fres.mean(1) * (alpha < .99)), 0, 1)[:, None]
        out = under.copy()
        out[m] = out[m] * (1 - a) + c * a + (env(refl, rough) * fres * (1 - a) if (alpha < .99).any() else 0)
        return out

    solid = ~clear[own]
    img = layer(np.nonzero(solid)[0], img)
    if clear.any():  # see-through things on top, as far as they are in front
        back = img
        full = layer(np.arange(len(T)), img)
        zb, tri, ba = np.zeros((H, W)), np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32)
        sr._raster(S, T, W, H, zb, tri, ba, 32)
        top = np.zeros((H, W), bool)
        top[tri >= 0] = clear[own[tri[tri >= 0]]]
        img = np.where(top[..., None], full, back)
    img = img.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return (sr.srgb(sr.film(img * 1.02)) * 255 + .5).astype(np.uint8)


def frame(it, X, size):
    """Which way to look at an item, where and from how far."""
    lo, hi = X.min(0), X.max(0)
    view = {"back": "back3", "shoes": "top", "socks": "three", "earrings": "three", "ring": "hand", "bracelet": "hand", "watch": "hand", "piercing": "three", "gloves": "three"}.get(it.slot, "three")
    view = it.info.get("view", view)
    if it.slot in ("ring", "bracelet", "watch", "earrings") and lo[0] < 0 < hi[0]:  # a pair: look at one of them
        lo = X[X[:, 0] > 0].min(0)
    if it.slot == "gloves":
        lo = X[X[:, 0] > 0].min(0)
    c = (lo + hi) / 2
    R, _ = sr.look_at(c + np.array(VIEW[view], float), c)
    q = (np.array(np.meshgrid(*zip(lo, hi))).reshape(3, -1).T - c) @ R.T
    w, h = np.ptp(q[:, 0]), np.ptp(q[:, 1])
    a = size[1] / size[0]
    room = {"earrings": 2.6, "ring": 3.2, "piercing": 5, "eyewear": 1.7, "necklace": 1.35, "watch": 1.7, "bracelet": 1.6, "mask": 1.35}.get(it.slot, 1.12)
    return view, c, max(h, w * a, .03) * room


def who_for(it, who=None):
    if who in (None, "auto"):
        c = it.info.get("cut", "any")
        return {"female": "woman", "male": "man"}.get(c) or ("woman" if sum(map(ord, it.id)) % 2 else "man")
    return who


def picture(id, size=(256, 320), who=None, view=None, style=None, ss=2):
    it = library.item(id)
    ch, placed, hidden = dress(who_for(it, who), [(it, style or {})])
    v, c, h = frame(it, placed[0].V[np.unique(it.F)], size)
    return render(ch, placed, hidden, view or v, c, h, size, ss=ss)


def look(id, size=(256, 512), who=None, view="three"):
    from hm.outfit import looks

    d = looks.table()[id]
    male = d["for"] == "male" or d["for"] == "any" and sum(map(ord, id)) % 2 == 0
    if who:
        male = who == "man"
    ch = Character({"params": {"outfit.look": id, "identity.sex": 1 if male else 0, "body.bmi": 24 if male else 21, "body.height": 180 if male else 170, "identity.distinct": .3}})
    placed = fit.dress(ch, wear.chosen(ch))
    V = ch.shape.V.astype(np.float64)
    N = ch.cached("skin_normals", lambda: geom.vertex_normals(V, fit.skin()[0]), id)
    hidden = fit.hide(placed, V, N)
    X = np.concatenate([V[fit.skin()[1]]] + [p.V for p in placed])
    lo, hi = X[:, 1].min(), X[:, 1].max()
    h = max((hi - lo) * 1.06, np.ptp(X[:, 0]) * .8 * size[1] / size[0])
    return render(ch, placed, hidden, view, (0, (lo + hi) / 2, 0), h, size)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("ids", nargs="*"), a.add_argument("--all", action="store_true"), a.add_argument("--sheet"), a.add_argument("--looks"), a.add_argument("--cols", type=int, default=8)
    a.add_argument("--size", default="184x230"), a.add_argument("--body", default="auto"), a.add_argument("--view"), a.add_argument("--slot"), a.add_argument("--back", action="store_true"), a.add_argument("--color")
    o = a.parse_args()
    cat = library.catalogue()
    size = tuple(int(x) for x in o.size.split("x"))
    ids = o.ids or [k for k in cat if not o.slot or cat[k]["slot"] in o.slot.split(",")]
    if o.sheet or o.looks:
        from hm.outfit import looks

        ims, jobs = [], [(i, w) for i in (ids if o.sheet else o.ids or list(looks.table())) for w in (("woman", "man") if o.body == "both" else (o.body,))]
        for i, w in jobs:
            t = time.time()
            try:
                im = picture(i, size, w, o.view, {"colors": o.color.split(",")} if o.color else None) if o.sheet else look(i, size, None if w == "auto" else w, "back3" if o.back else "three")
            except Exception as x:  # noqa: BLE001
                print(i, w, "FAILED", type(x).__name__, x, flush=True)
                im = np.full((size[1], size[0], 3), 60, np.uint8)
            ims.append(sr.label(im, i[:26], (4, 12), .34))
            print(i, f"{time.time() - t:.0f} s", flush=True)
        cv2.imwrite(o.sheet or o.looks, sr.sheet(ims, o.cols, 3)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(len(ims), "pictures")
        sys.exit()
    n, t0 = 0, time.time()
    for i in ids:
        d = library.ITEMS / i
        f = d / "thumb.jpg"
        if not o.ids and not o.all and f.exists() and f.stat().st_mtime > max(p.stat().st_mtime for p in d.iterdir() if p.name != "thumb.jpg"):
            continue
        try:
            cv2.imwrite(str(f), picture(i)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
            n += 1
        except Exception as x:  # noqa: BLE001
            print(i, "FAILED", type(x).__name__, x, flush=True)
    print(f"{n} pictures in {time.time() - t0:.0f} s")
