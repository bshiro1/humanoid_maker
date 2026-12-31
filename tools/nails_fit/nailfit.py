"""Nail frames and outlines in the template's rest pose. Outline model: x = xc(t) + s w(t), y = lerp(yc(s), yd(s), t), s -1..1, t 0 cuticle .. 1 free edge."""
import pickle
import refnails as RN
from refnails import *
from scipy.optimize import least_squares
Q = 2.3
def outline(p, s, t):
    """p: x0 x1 (centre at cuticle and tip) w0 w1 (half widths) y0 y1 (cuticle, tip) k (depth of the cuticle arc) e (roundness of the tip). mm"""
    x0, x1, w0, w1, y0, y1, k, e = p
    a = np.clip(1 - np.abs(s) ** Q, 0, 1) ** (1 / Q)
    yc = y0 + k * (1 - a); yd = y1 - e * np.abs(s) ** 2.6
    y = yc + (yd - yc) * t; T = (y - y0) / (y1 - y0)
    return x0 + (x1 - x0) * T + s * (w0 + (w1 - w0) * T), y
def border(p, n=40):
    s = np.linspace(-1, 1, n); t = np.linspace(0, 1, n)
    a = [outline(p, s, 0 * s), outline(p, 0 * t + 1, t), outline(p, s[::-1], 0 * s + 1), outline(p, 0 * t - 1, t[::-1])]
    return np.concatenate([np.stack(q, 1) for q in a])
START = {("thumb", "male"): (1.6, 1.4, 5.4, 5.4, -6.3, 5.7, 3, .8), ("index", "male"): (.2, .4, 5.1, 4.9, -3.7, 7.6, 3, .8), ("middle", "male"): (.4, .6, 5.3, 5.0, -5.3, 7.0, 3, 1), ("ring", "male"): (-.6, 1.6, 4.4, 4.7, -5.6, 7.2, 3.5, .8), ("pinky", "male"): (-.3, -.2, 3.6, 3.2, -4.0, 5.1, 2.5, .8),
         ("thumb", "female"): (1.3, 1.2, 5.4, 5.3, -4.0, 8.6, 3, 1), ("index", "female"): (.7, .1, 4.4, 4.0, -1.9, 8.2, 3.2, 1.4), ("middle", "female"): (.7, .5, 4.7, 4.2, -3.2, 8.2, 3, 1.4), ("ring", "female"): (-.3, .5, 4.0, 4.0, -3.3, 8.0, 3, 1.4), ("pinky", "female"): (-.8, -.5, 3.1, 3.0, -3.9, 6.6, 3, 1.4)}
def fit_outline(e, start):
    th = np.linspace(0, 2 * np.pi, 96, endpoint=False); ok = np.isfinite(e["r"])
    P = np.stack([np.cos(th[ok]) * e["r"][ok], np.sin(th[ok]) * e["r"][ok]], 1)
    B0 = border(start, 60); near = np.array([np.min(np.linalg.norm(B0 - q, axis=1)) < 1.3 for q in P]); P = P[near]
    p0 = np.array(start, float); sc = np.array([.5, .5, .5, .5, .5, .35, .6, .4])
    def res(p):
        B = border(p, 40); d = np.sqrt(((P[:, None] - B[None]) ** 2).sum(2).min(1)); return np.r_[np.sqrt(np.log1p((d / .3) ** 2)), (p - p0) / sc * .8, ]
    p = least_squares(res, p0, diff_step=1e-3).x
    B = border(p); return p, np.sqrt(((P[:, None] - B[None]) ** 2).sum(2).min(1)).mean()
def basis(x, y):
    x, y = x / 5, y / 6
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3, x ** 4, x * x * y * y], -1)
def measure(V, F, N, c, d, half, start, turns=3):
    """Frame at the middle of the plate, facing it squarely, then outline and height polynomial."""
    key = id(V)
    if key not in RN.SURF: RN.KEEP[key] = V; RN.SURF[key] = geom.Surface(V, F)
    near = np.linalg.norm(V - c, axis=1) < .0035
    n = geom.normalize(N[near & (N @ N[np.argmin(np.linalg.norm(V - c, axis=1))] > .5)].mean(0))
    mm = half * 2 / (G - 1) * 1000
    def grid(n, c, d):
        H, x, y = RN.height(V, F, N, c, n, d, half); return H, x, y
    for it in range(3):
        H, x, y = grid(n, c, d); m = slice(G // 2 - int(2 / mm), G // 2 + int(2 / mm) + 1)
        g = np.linspace(-half, half, G)[m]; uu, vv = np.meshgrid(g, g)
        A = np.c_[np.ones(uu.size), uu.ravel(), vv.ravel(), uu.ravel() ** 2, uu.ravel() * vv.ravel(), vv.ravel() ** 2]
        k = np.linalg.lstsq(A, H[m, m].ravel(), rcond=None)[0]; n = geom.normalize(n - x * k[1] - y * k[2])
    p = start
    H, x, y = grid(n, c, d); r = crease(H, mm, half); p, err = fit_outline(dict(r=r), start)
    return dict(c=c, n=n, x=x, y=y, H=H, half=half, mm=mm, r=r, p=p, err=err)
def crease(H, mm, half):
    Hs = gaussian_filter(H, .22 / mm); th = np.linspace(0, 2 * np.pi, 96, endpoint=False); r = np.arange(1.8, half * 1000 * .98, .05); rr = np.full(96, np.nan)
    for i, a in enumerate(th):
        pr = map_coordinates(Hs, [G // 2 + np.sin(a) * r / mm, G // 2 + np.cos(a) * r / mm], order=1) * 1000
        dd = np.gradient(np.gradient(pr, .05), .05); pk = np.nonzero((dd[1:-1] > .22) & (dd[1:-1] >= dd[:-2]) & (dd[1:-1] >= dd[2:]))[0]
        if len(pk): rr[i] = r[pk[0] + 1]
    return rr
def plate(e):
    """Height of the plate (mm) as a polynomial of x, y (mm), fitted inside the outline."""
    s, t = np.meshgrid(np.linspace(-.80, .80, 25), np.linspace(.12, .90, 25)); X, Y = outline(e["p"], s, t)
    h = map_coordinates(e["H"], [G // 2 + Y / e["mm"], G // 2 + X / e["mm"]], order=1) * 1000
    B = basis(X.ravel(), Y.ravel()); w = np.ones(len(B))
    for _ in range(6):
        k = np.linalg.solve((B.T * w) @ B + np.diag([0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 4, 4.]) * .3, (B.T * w) @ h.ravel()); r = h.ravel() - B @ k; w = 1 / (1 + (r / .06) ** 2)
    return k, float(np.sqrt((w * r * r).sum() / w.sum()))
def draw(e, name):
    mm, half = e["mm"], e["half"]; Hs = gaussian_filter(e["H"], .15 / mm); gx, gy = np.gradient(Hs * 1000, mm)
    im = np.repeat((np.clip(.55 + .5 * (-gy * .6 + gx * .8), 0, 1) * 200)[..., None], 3, 2)
    im = cv2.resize(im.clip(0, 255).astype(np.uint8), (322, 322)); k = 322 / G
    q = np.round(((border(e["p"]) / mm + G / 2) * k) * 16).astype(np.int32); cv2.polylines(im, [q], True, (90, 255, 90), 1, cv2.LINE_AA, 4)
    return SR.label(im, f"{name} err {e['err']:.2f} w{2*e['p'][2]:.1f} l{e['p'][5]-e['p'][4]:.1f}")
if __name__ == "__main__":
    h = np.load(S + "hand_nrr.npz"); RN.z = {k: z[k] for k in z.files}
    zz = dict(RN.z); tiles, out = [], {}
    lm = {}
    # same landmarks as before, on the bent-back meshes
    orig = {(n, s): (V, F, c, d) for n, s, part, V, F, N, c, d in centres() if part == "hand"}
    for s in ("male", "female"):
        V = h["back_" + s].astype(float); F = z["hand_F"]; N = geom.vertex_normals(V, F)
        for f in FING:
            Vo, Fo, co, do = orig[f, s]; so = RN.SURF.setdefault(id(Vo), geom.Surface(Vo, Fo)); RN.KEEP[id(Vo)] = Vo
            tri, ba, _, _ = so.closest(np.stack([co, co + do * .002, co - do * .008]))
            q = np.einsum("nk,nkd->nd", ba, V[so.T[tri]]); d = geom.normalize(q[0] - q[2])
            e = measure(V, F, N, q[0], d, .0085 if f != "thumb" else .0105, START[f, s]); e["poly"], pe = plate(e); out[f, s] = e
            tiles.append(draw(e, f"{f} {s} p{pe:.3f}"))
    pickle.dump(out, open(S + "nails_hand.pkl", "wb"))
    cv2.imwrite(S + "n2.jpg", SR.sheet(tiles, 5)[..., ::-1], [1, 85])
    for k, e in out.items(): print(k, np.round(e["p"], 2).tolist(), 'edge drop mm', np.round([basis(*outline(e["p"], np.array(q), np.array(.6))) @ e["poly"] for q in (-1., 0., 1.)], 2).tolist())
