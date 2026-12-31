"""Quick pictures of hair without Blender: a body drawn by hm.softrender's rasteriser plus lit, shadowed strands or cards. About 0.3 s each."""
from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from .. import geom, model, softrender
from . import kernels as K


def _axes(az, el):
    a, e = np.radians(az), np.radians(el)
    f = -np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    r = geom.normalize(np.cross(f, [0, 1.0, 0]))
    return np.stack([r, np.cross(r, f), f])


def picture(V, F, hairs, az=25, el=5, size=(300, 360), height=.40, target=None, ss=2, body=(.42, .27, .21), most=42000, light=(-40, 45), backdrop=.16):
    """hairs: list of (P (S, K, 3), R (S, K), colour (3,) or (S, 3)). Returns an (H, W, 3) uint8 image."""
    W, H = size[0] * ss, size[1] * ss
    k = H / height
    R = _axes(az, el)
    t = np.asarray(target, float)
    L = -_axes(az + light[0], el + light[1])[2]
    proj = lambda X: np.stack([W / 2 + (X - t) @ R[0] * k, H / 2 - (X - t) @ R[1] * k, (X - t) @ R[2] + 5.0], -1)
    V = np.asarray(V, float)
    T, _ = geom.triangulate(geom.as_quads(F))
    zb, tri, ba = np.zeros((H, W)), np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32)
    softrender._raster(proj(V), T, W, H, zb, tri, ba, 32)
    # what the main light sees first
    A = _axes(az + light[0], el + light[1])
    n = 420
    kl = n / (height * 1.35)
    pl = lambda X: np.stack([n / 2 + (X - t) @ A[0] * kl, n / 2 - (X - t) @ A[1] * kl, (X - t) @ A[2] + 5.0], -1)
    zl = np.full((n, n), 1e9)
    thin = []
    for P, Rr, col in hairs:
        st = max(1, int(np.ceil(len(P) / most)))
        ks = max(1, P.shape[1] // 40)
        q, r, c = np.asarray(P[::st, ::ks], np.float64), np.asarray(Rr[::st, ::ks]) * np.sqrt(st), np.asarray(col, float)
        thin.append((q, r, c if c.ndim == 1 else c[::st]))
    d1, d2, d3 = np.zeros((n, n, 1)), np.zeros((n, n, 2)), np.zeros((1, 1), np.int32)
    zbody, tl, bl = np.zeros((n, n)), np.full((n, n), -1, np.int32), np.zeros((n, n, 2), np.float32)
    softrender._raster(pl(V), T, n, n, zbody, tl, bl, 16)
    for q, r, _ in thin:
        K.splat(pl(q), np.full(r.shape, .8), np.zeros(q.shape[:2] + (1,)), n, n, zl, d1, d2, 16, False, d3)
    hit = zl < 1e8
    fl = gaussian_filter(np.where(hit, zl, 0), 1.6) / np.maximum(gaussian_filter(hit.astype(float), 1.6), 1e-3)
    cover = gaussian_filter(hit.astype(float), 1.2)

    def shade_of(X, soft):
        x = pl(X)
        i, j = np.clip(x[..., 1].astype(int), 0, n - 1), np.clip(x[..., 0].astype(int), 0, n - 1)
        return 1 - cover[i, j] * (1 - np.exp(-np.maximum(x[..., 2] - fl[i, j] - .002, 0) / soft))

    img = np.zeros((H, W, 3)) + backdrop * np.linspace(1.15, .8, H)[:, None, None]
    m = tri >= 0
    N = geom.vertex_normals(V, F)
    b0, b1 = ba[m][:, :1], ba[m][:, 1:]
    tt = T[tri[m]]
    Nn = geom.normalize(N[tt[:, 0]] * b0 + N[tt[:, 1]] * b1 + N[tt[:, 2]] * (1 - b0 - b1))
    X = V[tt[:, 0]] * b0 + V[tt[:, 1]] * b1 + V[tt[:, 2]] * (1 - b0 - b1)
    base = np.asarray(body) if np.ndim(body) == 1 else body[tt[:, 0]] * b0 + body[tt[:, 1]] * b1 + body[tt[:, 2]] * (1 - b0 - b1)
    dif = np.maximum((Nn @ L)[:, None] + [.3, .13, .07], 0) / 1.2 * shade_of(X, .008)[:, None]
    img[m] = base * (dif * 2.0 + .30 + .22 * Nn[:, 1:2])
    zv = np.where(m, 1 / np.maximum(zb, 1e-9), 1e9)
    tan, ids = np.zeros((H, W, 2)), np.zeros((1, 1), np.int32)
    view = -R[2]
    fill, back = geom.normalize(np.array(R[0]) * .8 + view * .6), geom.normalize(-view * .75 + R[0] * .5 + R[1] * .5)
    for q, r, c in thin:
        Tn = np.gradient(q, axis=1)
        Tn /= np.linalg.norm(Tn, axis=2, keepdims=True) + 1e-9
        sh = shade_of(q, .006)[..., None]
        c = c if c.ndim == 1 else c[:, None]
        kd = lambda l: np.sqrt(np.maximum(1 - (Tn @ l) ** 2, 0))[..., None]
        hv = geom.normalize(L + view)
        sp = np.maximum(1 - (Tn @ hv + .05) ** 2, 0)[..., None]
        rgb = c * (1.75 * kd(L) * sh + .42 * kd(fill) * (.35 + .65 * sh) + .16) + sh * (.10 * sp ** 60 + np.sqrt(c) * .22 * sp ** 14) + .25 * np.sqrt(c) * kd(back) ** 6 * sh * .5
        K.splat(proj(q), r * k, rgb, W, H, zv, img, tan, 32, False, ids)
    img = img.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return (softrender.srgb(softrender.film(img * 1.15)) * 255 + .5).astype(np.uint8)


def style_picture(ch, az=25, el=5, size=(300, 360), height=.42, drop=.0, tier=1, most=42000):
    from . import build, options
    from . import color as C

    b = model.base()
    H = build.scalp_strands(ch, tier)
    t = .5 * (ch.shape.eye["l"][0] + ch.shape.eye["r"][0]) + [0, .012 - drop, -.045]
    hs = []
    if H is not None:
        s = options.tones(ch)["sigma"]
        rng = np.random.default_rng(0)
        hs = [(H.P, H.R, C.seen(np.asarray(s)[None] * np.exp((rng.random((len(H.P), 1)) - .5) * .9)))]
    return picture(ch.shape.V, b.F[b.faces_of("head", "body", "eye_l", "eye_r")], hs, az, el, size, height, t, most=most)


# ---------------------------------------------------------------- game hair as an engine shows it
@njit(cache=True, fastmath=True, parallel=True)
def _cards(P, T, uv, A, cut, W, H, zbuf, tri, bary, bands, jitter):
    """Rasteriser with an alpha test. A: alpha picture (first row = top). jitter > 0 softens the test like alpha to coverage does."""
    step = (H + bands - 1) // bands
    ah, aw = A.shape
    for b in prange(bands):
        y0b, y1b = b * step, min(H, (b + 1) * step)
        for t in range(T.shape[0]):
            i0, i1, i2 = T[t, 0], T[t, 1], T[t, 2]
            ax, ay, az, bx, by, bz, cx, cy, cz = P[i0, 0], P[i0, 1], P[i0, 2], P[i1, 0], P[i1, 1], P[i1, 2], P[i2, 0], P[i2, 1], P[i2, 2]
            lo_y, hi_y = max(int(np.ceil(min(ay, by, cy))), y0b), min(int(np.floor(max(ay, by, cy))), y1b - 1)
            if lo_y > hi_y:
                continue
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(area) < 1e-9:
                continue
            lo_x, hi_x = max(int(np.ceil(min(ax, bx, cx))), 0), min(int(np.floor(max(ax, bx, cx))), W - 1)
            inv = 1.0 / area
            for y in range(lo_y, hi_y + 1):
                for x in range(lo_x, hi_x + 1):
                    w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * inv
                    w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * inv
                    w2 = 1.0 - w0 - w1
                    if w0 < 0 or w1 < 0 or w2 < 0:
                        continue
                    z = w0 * az + w1 * bz + w2 * cz
                    if z >= zbuf[y, x]:
                        continue
                    if cut >= 0:
                        u = w0 * uv[i0, 0] + w1 * uv[i1, 0] + w2 * uv[i2, 0]
                        v = w0 * uv[i0, 1] + w1 * uv[i1, 1] + w2 * uv[i2, 1]
                        gx, gy = u * aw - .5, (1 - v) * ah - .5
                        ix, iy = min(max(int(gx), 0), aw - 2), min(max(int(gy), 0), ah - 2)
                        fx, fy = min(max(gx - ix, 0.0), 1.0), min(max(gy - iy, 0.0), 1.0)
                        a = (A[iy, ix] * (1 - fx) + A[iy, ix + 1] * fx) * (1 - fy) + (A[iy + 1, ix] * (1 - fx) + A[iy + 1, ix + 1] * fx) * fy
                        r = ((x * 73856093) ^ (y * 19349663) ^ (t * 83492791)) & 1023
                        if a < 255 * (cut + jitter * (r / 1023.0 - .5)):
                            continue
                    zbuf[y, x] = z
                    tri[y, x] = t
                    bary[y, x, 0], bary[y, x, 1] = w0, w1


def _pick(tex, u, v):
    """Nearest texel, enough for supersampled pictures."""
    h, w = tex.shape[:2]
    return tex[np.clip(((1 - v) * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)].astype(np.float32) / 255


LAMPS = {"studio": ((-38, 38, 2.6, (1, .97, .93)), (55, 10, .55, (.9, .95, 1)), (165, 35, 1.5, (1, 1, 1)), .42), "outdoor": ((-60, 48, 3.2, (1, .95, .86)), (40, 60, .5, (.7, .85, 1)), (180, 40, .5, (.7, .85, 1)), .75)}


def game_picture(scene, az=25, el=5, size=(300, 360), height=.42, target=None, ss=3, light="studio", backdrop=.16, body=(.42, .27, .21), names=None, exposure=1.0):
    """A tier 2 to 4 scene drawn like a simple game engine does it: alpha tested cards, one light with a shadow map, two without, plain sky light."""
    from ..geom import normalize, triangulate

    W, H = size[0] * ss, size[1] * ss
    k = H / height
    R = _axes(az, el)
    t = np.asarray(target, float)
    lamps = LAMPS[light]
    A = _axes(az + lamps[0][0], el + lamps[0][1])
    n = 900
    kl = n / (height * 1.5)
    proj = lambda X: np.stack([W / 2 + (X - t) @ R[0] * k, H / 2 - (X - t) @ R[1] * k, (X - t) @ R[2] + 5.0], -1)
    pl = lambda X: np.stack([n / 2 + (X - t) @ A[0] * kl, n / 2 - (X - t) @ A[1] * kl, (X - t) @ A[2] + 5.0], -1)
    zb, tri, ba, own = np.full((H, W), 1e9), np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32), np.full((H, W), -1)
    zl, tl, bl = np.full((n, n), 1e9), np.full((n, n), -1, np.int32), np.zeros((n, n, 2), np.float32)
    todo = []
    for m in scene.meshes:
        if names and m.name not in names or m.role in ("cornea", "tear"):
            continue
        mat = scene.materials.get(m.material if isinstance(m.material, str) else m.material[0])
        mp = mat.maps if mat is not None else {}
        al = scene.textures[mp["alpha"]].data if mp.get("alpha") in scene.textures else None
        V = np.asarray(m.V, float)
        F = geom.as_quads(np.asarray(m.F))
        T, _ = triangulate(F)
        uv, Tu = np.zeros((1, 2)), None
        if m.uv is not None:
            Tu, _ = triangulate(geom.as_quads(np.asarray(m.uvF)))
            uv = np.asarray(m.uv, float)
        Nv = np.asarray(m.N, float) if m.N is not None and len(m.N) == len(V) else geom.vertex_normals(V, F)
        # one vertex per corner keeps the rasteriser simple
        X, U = V[T].reshape(-1, 3), (uv[Tu].reshape(-1, 2) if Tu is not None else np.zeros((T.size, 2)))
        Tc = np.arange(len(X)).reshape(-1, 3)
        cut = float(mat.params.get("alpha_cutoff", .4)) if al is not None else -1.0
        al8 = (al if al is not None else np.zeros((2, 2), np.uint8)).astype(np.float32)
        before = tri.copy()
        tri[:] = -1
        _cards(proj(X), Tc, U, al8, cut, W, H, zb, tri, ba, 32, .5 if al is not None else 0)
        own[tri >= 0] = len(todo)
        tri = np.where(tri >= 0, tri, before).astype(np.int32)
        _cards(pl(X), Tc, U, al8, cut, n, n, zl, tl, bl, 16, .5 if al is not None else 0)
        todo.append((X, U, Nv[T].reshape(-1, 3), mat, mp))
    img = np.zeros((H, W, 3), np.float32) + backdrop * np.linspace(1.15, .8, H)[:, None, None].astype(np.float32)
    view = -R[2]
    zblur = zl
    for q, (X, U, Nv, mat, mp) in enumerate(todo):
        y, x = np.nonzero(own == q)
        if not len(y):
            continue
        c = 3 * tri[y, x][:, None] + np.arange(3)[None]
        w = np.stack([ba[y, x, 0], ba[y, x, 1], 1 - ba[y, x].sum(1)], 1)[..., None].astype(np.float64)
        P_, uv_, N_ = (X[c] * w).sum(1), (U[c] * w).sum(1), normalize((Nv[c] * w).sum(1))
        flip = (N_ @ view) < 0
        if mat is not None and mp.get("alpha"):
            N_ = np.where(flip[:, None], normalize(N_ + view * .6 * 1.0), N_)
        base = _pick(scene.textures[mp["base_color"]].data, uv_[:, 0], uv_[:, 1])[:, :3] if mp.get("base_color") in scene.textures else None
        base = np.where(base <= .04045, base / 12.92, ((base + .055) / 1.055) ** 2.4) if base is not None else np.broadcast_to(np.asarray(mat.base_color if mat is not None and mat.kind != "skin" else body, float), (len(y), 3))
        rough, ao = np.full(len(y), mat.roughness if mat is not None else .5), 1.0
        if mp.get("orm") in scene.textures:
            o = _pick(scene.textures[mp["orm"]].data, uv_[:, 0], uv_[:, 1])
            ao, rough = o[:, 0:1], o[:, 1]
        if mp.get("normal") in scene.textures:
            nm = _pick(scene.textures[mp["normal"]].data, uv_[:, 0], uv_[:, 1]) * 2 - 1
            e1, e2 = X[c[:, 1]] - X[c[:, 0]], X[c[:, 2]] - X[c[:, 0]]
            d1, d2 = U[c[:, 1]] - U[c[:, 0]], U[c[:, 2]] - U[c[:, 0]]
            det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
            tg = normalize((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det)
            tg = normalize(tg - (tg * N_).sum(1, keepdims=True) * N_)
            bt = np.cross(N_, tg) * np.sign(det)
            N_ = normalize(tg * nm[:, :1] + bt * nm[:, 1:2] + N_ * nm[:, 2:3])
        spec = float(mat.params.get("specular", .5)) if mat is not None else .4
        out = base * lamps[3] * ao * (.62 + .38 * N_[:, 1:2])
        a2 = np.clip(rough, .08, 1)[:, None] ** 4
        for j, (la, le, power, tint) in enumerate(lamps[:3]):
            L = -_axes(az + la, el + le)[2]
            nl = np.clip(N_ @ L, 0, 1)[:, None]
            if j == 0:
                s = pl(P_ + N_ * .0015)
                sh = np.zeros(len(P_))
                for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 0)):
                    sh += s[:, 2] < zblur[np.clip(s[:, 1] + oy, 0, n - 1).astype(int), np.clip(s[:, 0] + ox, 0, n - 1).astype(int)] + .0035
                nl = nl * (sh / 5)[:, None]
            h = normalize(L + view)
            nh, vh = np.clip(N_ @ h, 0, 1)[:, None], np.clip(h @ view, 0, 1)
            D = a2 / (np.pi * (nh ** 2 * (a2 - 1) + 1) ** 2)
            Fr = .08 * spec + (1 - .08 * spec) * (1 - vh) ** 5
            out = out + nl * power * np.asarray(tint) * (base / np.pi * 1.6 + D * Fr * .25 / np.maximum(np.clip(N_ @ view, .15, 1)[:, None], .15))
        img[y, x] = out
    img = img.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return (softrender.srgb(softrender.film(img * 1.15 * exposure)) * 255 + .5).astype(np.uint8)


def eyes_target(ch, drop=0.0):
    return .5 * (ch.shape.eye["l"][0] + ch.shape.eye["r"][0]) + [0, .012 - drop, -.045]
