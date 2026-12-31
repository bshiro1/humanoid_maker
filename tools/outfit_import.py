"""Turns downloaded MakeHuman garments into items of the wardrobe (data/outfit/items).

usage: python -P -E outfit_import.py <folder with the unpacked packs> [id ...] [--new] [--part 0/2] [--sources]
--new: only items that do not exist yet. --sources: only rewrite data/outfit/SOURCES.json.
The list of garments is tools/wardrobe.json. Only shapes and pictures are read from the packs, no code.

An entry has the fields of item.json (id label slot layer cut tags moves bone gap thickness see_through hair shaft tuck ...) and
    src            the .mhclo file
    fabric         cloth of the main region; "small": what loose pieces under 45 mm are made of (buttons, buckles)
    more           further regions: {"name", "fabric", "where": rule, "color": repaint it, "alpha": 0..1 for lenses}
    keep drop      rules: take only a part of a combined suit
    smooth         rounds of subdivision (default: until there are about 6000 triangles)
    solid          metres: gives a thin shell a real thickness (hats, masks)
    heel           metres, or "auto": the shoe was drawn for a raised foot
    plain          true: leave the picture out, use fabric colours; emboss: how much relief is taken from the picture instead of a normal map
    alpha          false: ignore the picture's transparency, true: use it
    clean          [[u0, v0, u1, v1]]: paint logos over
    tone           [brightness, saturation]
    areas          true: every region is one colour area (for glasses and the like), else areas are found by colour
    shift scale    correct the place (metres) and size
A rule is a dictionary; all its conditions must hold; a list of rules means "any of them":
    pieces [ids, largest first] | small true | x y z [lo, hi] | low metres above the lowest point | uv [u0, v0, u1, v1] | color "#hex" with tol | clear alpha below | not rule
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # run with -P -E, because it reads downloaded files
from outfit_kit import *  # noqa: E402, F403
from outfit_kit import REF, ROOT, Image, atlas, clean, cv2, fit, flip, geom, hexa, kind_of, levels, library, lod, np, pathlib, proper, quadify, rgb, seen, separate, shade_map, sys, thicken, tip, tris, unheel, weld

import mhclo  # noqa: E402
from hm import room  # noqa: E402

HM08 = np.load(ROOT / "data" / "base" / "mh_bridge.npz")["hm08"].astype(np.float64)
SCAN = {}
KEEP = ("id", "label", "slot", "layer", "cut", "tags", "moves", "bone", "gap", "thickness", "see_through", "hair", "shaft", "tuck", "push", "subdiv", "printed", "plain_when_dyed")


class Raw:
    """A downloaded garment on the template body, with what the rules look at."""

    def __init__(self, e, src):
        self.path = src / e["src"]
        c = self.c = mhclo.load_mhclo(str(self.path))
        X = mhclo.fit(c, HM08)
        _, uv, F, uvF = mhclo.load_obj(mhclo.find_ci(str(self.path.parent), c["obj"] or self.path.stem + ".obj"))
        F, uvF = clean(F, uvF)
        X, F, _ = geom.compact(X, F)
        uv, uvF = proper(F, uv, uvF)
        if e.get("scale"):
            m = (X.min(0) + X.max(0)) / 2
            X = m + (X - m) * e["scale"]
        self.X, self.F, self.uv, self.uvF = X + np.array(e.get("shift", [0, 0, 0])), F, uv, uvF
        m = mhclo.find_ci(str(self.path.parent), c["material"] or self.path.stem + ".mhmat")
        self.mat, self.folder = (mhclo.load_mhmat(m), pathlib.Path(m).parent) if m else ({}, self.path.parent)
        self.img = self.picture("diffuseTexture")
        self.facts()

    def picture(self, *names):
        for n in names:
            f = self.mat.get(n) and mhclo.find_ci(str(self.folder), self.mat[n])
            if f:
                try:
                    im = Image.open(f)
                    if max(im.size) > 4096:
                        im.thumbnail((4096, 4096), Image.LANCZOS)
                    return np.asarray(im.convert("RGBA"))
                except OSError:
                    pass
        return None

    def facts(self):
        """Piece number (largest first), size, middle, colour and opacity of every face."""
        F, X = self.F, self.X
        n, lab = geom.connected_components(len(X), F)
        fl = lab[F[:, 0]]
        cnt = np.bincount(fl, minlength=n)
        o = np.argsort(-cnt, kind="stable")
        rank = np.empty(n, int)
        rank[o] = np.arange(n)
        self.rank = rank[fl]
        lo, hi = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(lo, rank[lab], X), np.maximum.at(hi, rank[lab], X)
        self.diag = np.linalg.norm(hi - lo, axis=1)[self.rank]
        self.mid = X[F].mean(1)
        self.color, self.alpha = np.full((len(F), 3), 128.0), np.ones(len(F))
        if self.img is not None:
            h, w = self.img.shape[:2]
            s = cv2.resize(self.img, (min(w, 1024), min(h, 1024)), interpolation=cv2.INTER_AREA).astype(float)
            h, w = s.shape[:2]
            q = self.uv[self.uvF]
            q = np.concatenate([q.mean(1, keepdims=True), q * .6 + q.mean(1, keepdims=True) * .4], 1) % 1
            v = s[np.clip(((1 - q[..., 1]) * h).astype(int), 0, h - 1), np.clip((q[..., 0] * w).astype(int), 0, w - 1)]
            self.color, self.alpha = v[..., :3].mean(1), v[..., 3].max(1) / 255

    def pick(self, rule):
        if rule is None:
            return np.zeros(len(self.F), bool)
        if isinstance(rule, list):
            return np.any([self.pick(r) for r in rule], 0)
        m = np.ones(len(self.F), bool)
        for k, v in rule.items():
            if k == "pieces":
                m &= np.isin(self.rank, v)
            elif k == "small":
                m &= ((self.diag < .045) & (self.rank > 0)) == v
            elif k in ("x", "y", "z"):
                q = self.mid[:, "xyz".index(k)]
                m &= (q >= v[0]) & (q <= v[1])
            elif k == "low":
                m &= self.mid[:, 1] < self.X[:, 1].min() + v
            elif k == "uv":
                q = self.uv[self.uvF].mean(1)
                m &= np.any([(q[:, 0] >= a[0]) & (q[:, 1] >= a[1]) & (q[:, 0] <= a[2]) & (q[:, 1] <= a[3]) for a in (v if isinstance(v[0], list) else [v])], 0)
            elif k == "color":
                L = lambda c: cv2.cvtColor(np.asarray(c, np.uint8).reshape(1, -1, 3), cv2.COLOR_RGB2LAB)[0].astype(float) * [.6, 1, 1]
                m &= np.linalg.norm(L(self.color) - L(rgb(v)), axis=1) < rule.get("tol", 18)
            elif k == "clear":
                m &= self.alpha < v
            elif k == "not":
                m &= ~self.pick(v)
        return m

    def keep(self, m):
        self.F, self.uvF = self.F[m], self.uvF[m]
        self.rank, self.diag, self.mid, self.color, self.alpha = (a[m] for a in (self.rank, self.diag, self.mid, self.color, self.alpha))


def best_heel(X, F):
    """Heel height for which the foot sinks least into the shoe."""
    m = X[:, 1] < .14
    P = X[np.nonzero(m)[0][:: max(1, m.sum() // 6000)]]
    out = []
    for h in np.arange(0, .1301, .01):
        sd = tip(float(h))[1].signed_distance(P)[0]
        out.append(np.maximum(-sd, 0).mean())
    return round(float(np.argmin(out)) * .01, 3), out


def bring(e, src, out=None):
    """One garment. e: an entry of wardrobe.json."""
    t0 = time.time()
    r = Raw(e, src)
    if e.get("keep"):
        r.keep(r.pick(e["keep"]))
    r.keep(~(r.pick(e.get("drop")) | (r.alpha < .04 if e.get("alpha") is not False and r.img is not None else False)))
    regions = [{"name": "main", "fabric": e.get("fabric", "twill")}]
    reg = np.zeros(len(r.F), np.uint8)
    small = r.pick({"small": True}) if e.get("small") else np.zeros(len(r.F), bool)
    if small.any():
        reg[small] = 1
        regions.append({"name": "hardware", "fabric": e["small"], "dye": 0})
    for q in e.get("more", []):
        m = r.pick(q["where"])
        if m.any():
            reg[m] = len(regions)
            regions.append({k: v for k, v in q.items() if k not in ("where", "alpha")} | {"dye": q.get("dye", 0)})
            if "alpha" in q:
                regions[-1]["opacity"] = q["alpha"]
    X, F, uv, uvF, moves = r.X, r.F, r.uv, r.uvF, e.get("moves", "cloth")
    shoe, cloth = e["slot"] == "shoes", moves == "cloth"
    F, uvF, reg = clean(weld(X, F), uvF, reg)
    uv, uvF = proper(F, uv, uvF)
    if tris(F) > 90000:  # nobody needs more than this
        L = lod.simplify(X, F, uv, uvF, target=int(e.get("max", 45000)), fmat=reg if reg.max() else None)
        X, uv, F, uvF, reg = X[L.vertices], uv[L.uvs], L.F, L.uvF, reg[L.face_source]
    X, F, _ = geom.compact(X, F)
    heel = e.get("heel", 0)
    if heel == "auto":
        heel, _ = best_heel(X, F)
    body, surf, N = tip(float(heel))
    # pieces whose faces look at the body are inside out
    lab = geom.connected_components(len(X), F)[1]
    T, fi = geom.triangulate(F)
    P = X[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    if cloth:
        tri, bary, dist, pts = surf.closest(P.mean(1))
        o = np.einsum("nk,nkd->nd", bary, N[surf.T[tri]])
        big = np.bincount(lab, minlength=lab.max() + 1)
        cen = np.stack([np.bincount(lab, X[:, k], lab.max() + 1) for k in range(3)], 1) / big[:, None]
        little = (np.bincount(lab[T[:, 0]], .5 * np.linalg.norm(fn, axis=1), lab.max() + 1) < .004)[lab[T[:, 0]]]
        o[little] = (P.mean(1) - cen[lab[T[:, 0]]])[little] + .001 * o[little]
    else:
        cen = np.array([X[lab == i].mean(0) for i in range(lab.max() + 1)])
        o = P.mean(1) - (cen[lab[T[:, 0]]] if moves == "parts" or e.get("solids") else np.array([0, 1.56, .03]) if e.get("bone", "head") == "head" and e["slot"] in ("head", "mask") else cen[lab[T[:, 0]]])
    s = np.bincount(lab[T[:, 0]], np.einsum("nd,nd->n", fn, o), lab.max() + 1)
    wrong = (s < 0)[lab[F[:, 0]]]
    F[wrong], uvF[wrong] = flip(F[wrong]), flip(uvF[wrong])
    # smoother
    n = e.get("smooth")
    if n is None:
        n = 0 if not cloth else 2 if tris(F) < 1500 else 1 if tris(F) < 7000 else 0
    if n:
        F2, uvF2 = quadify(X, F, uvF)
        uv, uvF2 = proper(F2, uv, uvF2)
        if len(F2) != len(F):  # regions follow by position
            from scipy.spatial import cKDTree

            reg = reg[cKDTree(X[F].mean(1)).query(X[F2].mean(1))[1]]
            F, uvF = F2, uvF2
    uv, uvF = proper(F, uv, uvF)
    for _ in range(n):
        S, F2, _ = geom.subdivide(len(X), F)
        _, U2, Lu = geom.subdivide(len(uv), uvF)
        reg = reg[geom.child_faces(F)]
        X, uv, F, uvF = np.asarray(S @ X, np.float64), np.asarray(Lu @ uv, np.float64), F2, U2
    if e.get("solid"):
        X, F, uv, uvF, reg = thicken(X, F, uv, uvF, e["solid"], (reg,))
    gap = e.get("gap", .0015)
    if cloth and e.get("settle", True):
        X = fit.settle(X, F, [(surf, N, gap, .04)], rounds=8, spread=30)
    # nobody sees linings
    n0 = len(F)
    if e.get("hollow", True) and (cloth or e.get("solid")):
        ok = seen(X, F, body, e.get("rings", 3))
        F, uvF, reg = F[ok], uvF[ok], reg[ok]
    lost = 1 - len(F) / n0
    X, F, _ = geom.compact(X, F)
    e1 = geom.boundary_edges(F)
    shell = bool(lost > .12 or len(e1) == 0)
    uv, uvF = separate(F, uv, uvF)
    # metric layout
    flow = atlas.down(X, REF)
    M, nF, isl, old, did = atlas.metric(X, F, uv, uvF, flow, turn=cloth)
    nuv, metres = atlas.pack(M, nF, isl)
    info = {k: e[k] for k in KEEP if k in e} | {"ref": "template", "metres": round(float(metres), 5), "maps": {}}
    if shell and cloth:
        info["shell"] = True
    if shoe:
        info["heel"] = float(heel)
    folder = pathlib.Path(out) if out else library.ITEMS / e["id"]
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.*"):
        if f.name != "thumb.jpg":
            f.unlink()
    pictures(info, r, nuv, nF, old, isl, did, metres, folder, e, reg, regions)
    info["regions"] = [{k: v for k, v in q.items() if k != "opacity"} for q in regions]
    shade_map(X, F, nuv, nF, folder, body)
    info["maps"]["ao"] = "ao.png"
    Y = unheel(X, F, heel) if heel else X
    mesh = dict(V=Y, F=F, uv=nuv, uvF=nF, region=reg) | levels(X, F, nuv, nF, reg, kind_of(info))
    info |= credit(SCAN.get(e["src"], {}), r.c) | {"changes": "refitted to a new body, new uv layout, new levels of detail" + (", split from a larger set" if e.get("keep") else "")}
    library.save(info, mesh, folder)
    print(f"{e['id']}: {tris(F)} triangles, {metres:.2f} m square, {isl.max() + 1} panels, {len(regions)} regions, hidden {lost * 100:.0f}%{' shell' if shell else ''}{f' heel {heel}' if heel else ''}, {time.time() - t0:.1f} s", flush=True)
    return info


def credit(scan, c):
    v = (scan.get("vault") or [[None] * 5])[0]
    lic = " ".join([str(x) for x in scan.get("lic", [])] + [str(v[1] or "")])
    free = re.search(r"cc.?0", lic, re.I) and not re.search(r"by", str(v[1] or ""), re.I) or (not lic.strip() and "cc0" in scan.get("pack", ""))
    name = scan["path"].split("/")[-2] if scan else ""
    return {"licence": "CC0-1.0" if free else "CC-BY-4.0" if "4" in lic else "CC-BY-3.0" if "3" in lic else "CC-BY-4.0", "author": v[2] or c["author"] or "MakeHuman community", "title": v[4] or c["name"] or name,
            "url": f"http://www.makehumancommunity.org/clothes/{name}.html" if scan else "", "source": scan.get("pack", "")}


def erase(img, box):
    """Paint over a printed logo with the cloth around it."""
    h, w = img.shape[:2]
    x0, x1, y0, y1 = int(box[0] * w), int(box[2] * w), int((1 - box[3]) * h), int((1 - box[1]) * h)
    k = max(1, max(x1 - x0, y1 - y0) // 160)
    p = 12 * k
    a, c = slice(max(0, y0 - p), y1 + p), slice(max(0, x0 - p), x1 + p)
    part = img[a, c, :3].copy()
    m = np.zeros(part.shape[:2], np.uint8)
    m[y0 - a.start:y1 - a.start, x0 - c.start:x1 - c.start] = 1
    s = cv2.resize(part, (part.shape[1] // k, part.shape[0] // k), interpolation=cv2.INTER_AREA)
    sm = cv2.resize(m, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_NEAREST)
    fill = cv2.resize(cv2.inpaint(s, sm, 6, cv2.INPAINT_TELEA), (part.shape[1], part.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    fill = cv2.GaussianBlur(fill, (0, 0), 2.0 * k)
    grain = part.astype(np.float32) - cv2.GaussianBlur(part, (0, 0), 3).astype(np.float32)  # weave from beside the logo
    side = np.roll(grain, (x1 - x0) if x0 - (x1 - x0) > 0 else 0, 1)
    side[np.abs(side).max(-1) > 24] = 0
    f = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0)[..., None]
    out = img.copy()
    out[a, c, :3] = np.clip(part * (1 - f) + (fill + side) * f, 0, 255)
    return out


def sharpen(img, amount, s=1.0):
    f = img.astype(np.float32)
    return np.clip(f + (f - cv2.GaussianBlur(f, (0, 0), s)) * amount, 0, 255).astype(np.uint8)


def pictures(info, r, uv, uvF, old, isl, did, metres, out, e, reg, regions):
    """Redraws colour, transparency, relief and dye areas for the new layout."""
    mat, a = r.mat, r.img
    want = metres / .0009
    if a is not None:  # no use in more pixels than the original has
        T = geom.triangulate(uvF)[0]
        U = old[T] * [a.shape[1], a.shape[0]]
        A = uv[T] * metres
        ar = lambda U: .5 * np.abs((U[:, 1, 0] - U[:, 0, 0]) * (U[:, 2, 1] - U[:, 0, 1]) - (U[:, 1, 1] - U[:, 0, 1]) * (U[:, 2, 0] - U[:, 0, 0])).sum()
        want = min(want, 1.7 * metres * np.sqrt(ar(U) / max(ar(A), 1e-9)))
    size = int(e.get("size", np.clip(2 ** np.round(np.log2(max(want, 1)) + .15), 256, 2048)))
    boxes = e.get("clean", [])
    boxes = [boxes] if boxes and not isinstance(boxes[0], list) else boxes
    for box in boxes:
        a = erase(a, box)
    R, relief = None, None
    alpha_ok = a is not None and e.get("alpha", True) is not False and (e.get("alpha") or info.get("see_through") or str(mat.get("transparent", "")).lower() in ("true", "1"))
    lens = [i for i, q in enumerate(regions) if "opacity" in q]
    if a is not None:
        img, R = atlas.resample(a, uv, uvF, old, size)
        if e.get("tone"):
            g, sat = e["tone"][:2]
            f = img[..., :3].astype(np.float32)
            m = f.mean(-1, keepdims=True)
            img[..., :3] = np.clip((m + (f - m) * sat) * g, 0, 255)
        if e.get("plain") or e.get("emboss"):
            relief = cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    if R is None:
        R = geom.UVRaster(uv, uvF, size)
    f = np.zeros(R.tri.shape, int)
    f[R.mask] = R.face_of_tri[R.tri[R.mask]]
    rp = np.where(R.mask, reg[f], 0)
    own = a is not None and not e.get("plain")
    if own:
        rgbp = sharpen(img[..., :3], .45)
        for i, q in enumerate(regions):
            if q.get("color") and i:
                rgbp[rp == i] = rgb(q["color"])
        op = img[..., 3].copy() if alpha_ok else np.full(R.mask.shape, 255, np.uint8)
        for i in lens:
            op[rp == i] = int(regions[i]["opacity"] * 255)
        if (alpha_ok and (op < 128)[R.mask].mean() > .01) or lens:
            Image.fromarray(geom.dilate(op[..., None], R.mask, 6)[..., 0]).save(out / "alpha.png", optimize=True)
            info["maps"]["alpha"] = "alpha.png"
        Image.fromarray(geom.dilate(rgbp, R.mask, 8)).save(out / "color.jpg", quality=90, subsampling=0)
        info["maps"]["color"] = "color.jpg"
        fixed = np.isin(rp, [i for i, q in enumerate(regions) if i and q.get("dye", 0) == 0 and i not in lens]) if len(regions) > 1 else None
        palette(info, rgbp, R.mask & (op > 100), out, rp if e.get("areas") else None, fixed)
    else:
        for i, q in enumerate(regions):
            q.setdefault("color", hexa(np.median(img[..., :3][R.mask & (rp == i)], 0)) if a is not None and (R.mask & (rp == i)).any() else e.get("color") or hexa([255 * float(x) for x in re.findall(r"[\d.]+", mat.get("diffuseColor", ".6 .6 .6"))[:3]]))
            q["dye"] = 1 if i == 0 else q.get("dye", 0)
        if e.get("color"):
            regions[0]["color"] = e["color"]
        info["colors"] = [q["color"] for q in regions[:1]] + [q["color"] for q in regions[1:3] if q["dye"]]
        if lens:
            op = np.full(R.mask.shape, 255, np.uint8)
            for i in lens:
                op[rp == i] = int(regions[i]["opacity"] * 255)
            Image.fromarray(op).save(out / "alpha.png", optimize=True)
            info["maps"]["alpha"] = "alpha.png"
    # relief: the normal map, else a height map, else the drawing itself
    slope = None
    n = r.picture("normalmapTexture")
    if n is not None and e.get("relief", True):
        n = n[..., :3]
        for box in boxes:
            n = erase(n, box)
        n, _ = atlas.resample(n, uv, uvF, old, size)
        n = n.astype(np.float32) / 127.5 - 1
        fc = R.face_of_tri[R.tri[R.mask]]
        th, fl = np.zeros(R.tri.shape, np.float32), np.zeros(R.tri.shape, bool)
        th[R.mask], fl[R.mask] = did["angle"][isl[fc]], did["flip"][isl[fc]]
        x = np.where(fl, -n[..., 0], n[..., 0])
        c, s = np.cos(th), np.sin(th)
        z = np.maximum(n[..., 2], .25)
        slope = -np.stack([(x * c - n[..., 1] * s) / z, (x * s + n[..., 1] * c) / z], -1)
        if np.degrees(np.arctan(np.hypot(slope[..., 0], slope[..., 1])[R.mask])).mean() < .4:  # some are flat
            slope = None
    h = r.picture("bumpmapTexture", "bumpTexture", "displacementmapTexture") if slope is None else None
    if h is not None:
        h, _ = atlas.resample(h, uv, uvF, old, size)
        relief, e = h[..., 0].astype(np.float32) / 255, e | {"emboss": e.get("emboss", 1.0)}
    if relief is not None and (e.get("emboss") or slope is None):
        g = geom.dilate(cv2.GaussianBlur(relief, (0, 0), .8)[..., None], R.mask, 6)[..., 0]
        g = g - cv2.GaussianBlur(g, (0, 0), .012 / (metres / size))  # details up to about a centimetre
        s2 = slopes(g, metres / size, R.mask)
        k = np.percentile(np.hypot(s2[..., 0], s2[..., 1])[R.mask], 97)
        inner = cv2.erode(R.mask.astype(np.uint8), np.ones((5, 5)))[..., None]
        s2 = np.clip(s2 / max(k, 1e-6) * .45 * e.get("emboss", .8), -1.2, 1.2) * inner
        slope = s2 if slope is None else slope + s2
    if slope is not None:
        for i in lens:
            slope[rp == i] = 0
        normal_picture(slope, R.mask, out / "normal.jpg")
        info["maps"]["normal"] = "normal.jpg"


def palette(info, img, mask, out, areas=None, fixed=None):
    """Up to three main colours and a soft mask for each, so every one of them can be dyed on its own."""
    if areas is not None:
        k = [i for i in range(3) if (mask | True)[areas == i].any()]
        info["colors"] = [hexa(np.median(img[areas == i], 0)) for i in k]
        m3 = np.zeros(img.shape, np.uint8)
        for c, i in enumerate(k):
            m3[..., c] = np.where((areas == i) | (c == 0) & ~np.isin(areas, k), 255, 0)
        if len(k) > 1:
            Image.fromarray(m3).save(out / "mask.png", optimize=True)
            info["maps"]["mask"] = "mask.png"
        return
    hard = fixed is not None and fixed.any()
    main = mask & ~fixed if hard and (mask & ~fixed).sum() > 500 else mask
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    P = lab[main] * [.35, 1, 1]
    r = np.random.default_rng(5)
    S = P[r.choice(len(P), min(len(P), 30000), replace=False)].astype(np.float32)
    cv2.setRNGSeed(3)
    _, L, C = cv2.kmeans(S, 5, None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS)
    w = np.bincount(L.ravel(), minlength=5) / len(S)
    C = [list(c) + [x] for c, x in zip(C, w)]
    most = 2 if hard else 3
    while len(C) > 1:  # join colours that belong together, then drop tiny ones
        D = [(np.linalg.norm(np.array(a[:3]) - np.array(q[:3])), i, j) for i, a in enumerate(C) for j, q in enumerate(C) if i < j]
        d, i, j = min(D)
        small = min(range(len(C)), key=lambda k: C[k][3])
        if d > 26 and len(C) <= most and C[small][3] > .03:
            break
        if d > 26 and C[small][3] <= .03:
            C.pop(small)
            continue
        a, q = C[i], C[j]
        t = a[3] + q[3]
        C[i] = [(a[k] * a[3] + q[k] * q[3]) / t for k in range(3)] + [t]
        C.pop(j)
    C = np.array(sorted(C, key=lambda c: -c[3]))[:, :3]
    d = np.stack([np.linalg.norm(lab * np.array([.35, 1, 1]) - c, axis=-1) for c in C], -1)
    m = np.exp(-(d - d.min(-1, keepdims=True)) / 6)
    m /= m.sum(-1, keepdims=True)
    if hard:
        m = np.concatenate([m * ~fixed[..., None], fixed[..., None].astype(m.dtype)], -1)
    hexes = []
    top = np.argmax(m, -1)
    for i in range(m.shape[-1]):
        k = mask & (top == i)
        hexes.append(hexa(np.median(img[k], 0) if k.any() else np.array([128, 128, 128])))
    info["colors"] = hexes
    if len(hexes) > 1:
        m3 = np.zeros(img.shape, np.uint8)
        m3[..., :len(hexes)] = (m * 255 + .5).astype(np.uint8)
        k = 2 if img.shape[0] >= 1024 else 1
        Image.fromarray(cv2.resize(m3, (img.shape[1] // k, img.shape[0] // k), interpolation=cv2.INTER_AREA)).save(out / "mask.png", optimize=True)
        info["maps"]["mask"] = "mask.png"


def sources():
    """data/outfit/SOURCES.json from the credits inside the items."""
    out = []
    for p in sorted(library.ITEMS.glob("*/item.json")):
        d = json.loads(p.read_text(encoding="utf8"))
        out.append({"id": d["id"], "files": [f"items/{d['id']}/*"], "title": d.get("title") or d.get("label", d["id"]), "author": d.get("author", "Humanoid Maker"), "licence": d.get("licence", "Apache-2.0"), "url": d.get("url", ""), "changes": d.get("changes", "")})
    f = library.DATA / "SOURCES.json"
    f.with_suffix(".tmp").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
    os.replace(f.with_suffix(".tmp"), f)
    print(len(out), "items credited")


if __name__ == "__main__":
    from outfit_kit import normal_picture, slopes

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--sources" in sys.argv:
        sources()
        sys.exit()
    part = None
    if "--part" in sys.argv:
        i = sys.argv.index("--part") + 1
        part = [int(x) for x in sys.argv[i].split("/")]
        args.remove(sys.argv[i])
    src = pathlib.Path(args[0])
    f = ROOT / "tools" / "wardrobe_licences.json"
    SCAN.update({s["path"]: s for s in json.loads(f.read_text(encoding="utf8"))})
    todo = json.loads((ROOT / "tools" / "wardrobe.json").read_text(encoding="utf8"))
    want = set(args[1:])
    if part:
        todo = todo[part[0]::part[1]]
    for e in todo:
        if (not want or e["id"] in want) and not ("--new" in sys.argv and (library.ITEMS / e["id"] / "mesh.npz").exists()):
            room.wait(3)
            try:
                bring(e, src)
            except Exception as x:  # noqa: BLE001
                w = traceback.extract_tb(x.__traceback__)[-2:]
                print(f"{e['id']}: FAILED {type(x).__name__}: {x} " + " < ".join(f"{pathlib.Path(q.filename).name}:{q.lineno}" for q in w), flush=True)
                if len(want) == 1:
                    raise
