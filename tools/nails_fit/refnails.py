"""Find the nail plates on the reference hands and feet: a height map over each nail and its outline (first crease seen from the middle)."""
import sys; sys.path.insert(0, __import__('os').environ['HM_NAILS_WORK'] + '/')
from view import *
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter
z = np.load(S + "ref.npz")
FING = ("thumb", "index", "middle", "ring", "pinky")
PICK = {"thumb": [(208, 268), (128, 335), (146, 316)], "index": [(230, 584), (198, 660), (200, 640)], "middle": [(325, 672), (297, 764), (297, 738)], "ring": [(446, 678), (417, 766), (420, 744)], "pinky": [(618, 648), (611, 722), (615, 705)]}
TOE = {"male": [(233, 287), (290, 268), (318, 235), (342, 193), (357, 155)], "female": [(172, 290), (233, 278), (263, 248), (291, 214), (317, 183)]}
def raypick(surf, V, F, q, d):
    dist, t = surf.raycast(q[None], d[None]); return q + d * dist[0], int(t[0])
out = {}
def centres():
    """(name, sex) -> point, normal, distal direction"""
    M = z["hand_male"].astype(float); F = z["hand_F"]
    tip = M[np.argmax(M[:, 0])]; P = M[np.linalg.norm(M - tip, axis=1) < .16]; c = P.mean(0)
    U = np.linalg.svd(P - c, full_matrices=False)[2]; n = U[2] * np.sign(U[2][0]); R, o = SR.look_at(c + geom.normalize(n) * .8, c)
    surf = geom.Surface(M, F); k = 860 / .215
    lm = {}
    for f in FING:
        lm[f] = []
        for xy in PICK[f]:
            q = np.array([(xy[0] - 430) / k, (430 - xy[1]) / k, 0.]) @ R + o
            dd, t = surf.raycast(q[None], R[2][None]); p = q + R[2] * dd[0]; T = surf.T[t[0]]
            lm[f].append((T, np.linalg.lstsq(np.vstack([M[T].T, np.ones(3)]), np.r_[p, 1], rcond=None)[0]))
    for s in ("male", "female"):
        V = z["hand_" + s].astype(float); N = geom.vertex_normals(V, F)
        for f in FING:
            a, b_, e = (w @ V[T] for T, w in lm[f])
            yield f, s, "hand", V, F, N, e, geom.normalize(b_ - a)
    for s in ("male", "female"):
        V = z["foot_" + s].astype(float); F2 = z["foot_F"]; N = geom.vertex_normals(V, F2); surf = geom.Surface(V, F2)
        cx, cz = .5 * (V[:, 0].min() + V[:, 0].max()), V[:, 2].max() - .05
        for i, (px, py) in enumerate(TOE[s]):
            q = np.array([cx + (px - 185) / 370 * .14, .2, cz + (py - 185) / 370 * .14])
            p, t = raypick(surf, V, F2, q, np.array([0, -1., 0]))
            yield f"toe{i + 1}", s, "foot", V, F2, N, p, geom.normalize(np.array([[.12, -.35, 1], [-.02, -.6, 1], [-.12, -.7, 1], [-.22, -.75, 1], [-.3, -.75, 1]][i]))
G = 161
def height(V, F, N, c, n, d, half):
    y = geom.normalize(d - n * (n @ d)); x = np.cross(y, n)
    g = np.linspace(-half, half, G); u, v = np.meshgrid(g, g)
    O = c + u[..., None] * x + v[..., None] * y + n * .02
    surf = SURF[id(V)]
    dist, t = surf.raycast(O.reshape(-1, 3), np.tile(-n, (G * G, 1)), tmax=.05)
    return np.where(t >= 0, .02 - dist, -.02).reshape(G, G), x, y
SURF = {}
tiles = []; res = {}
KEEP = {}
if __name__ == "__main__":
    for name, s, part, V, F, N, c, d in list(centres()):
        KEEP[id(V)] = V
        if id(V) not in SURF: SURF[id(V)] = geom.Surface(V, F)
        half = .0085 if name in ("index", "middle", "ring", "pinky") else .0105 if name == "thumb" else .0135 if name == "toe1" else .0065
        if s == "female" and part == "foot": half *= .93
        near = np.linalg.norm(V - c, axis=1) < .0035
        n = geom.normalize(N[near & (N @ N[np.argmin(np.linalg.norm(V - c, axis=1))] > .5)].mean(0))
        for it in range(3):  # recentre and turn until the plate faces us
            H, x, y = height(V, F, N, c, n, d, half)
            mm = half * 2 / (G - 1) * 1000
            m = slice(G // 2 - int(2 / mm), G // 2 + int(2 / mm) + 1)
            g = np.linspace(-half, half, G)[m]; uu, vv = np.meshgrid(g, g)
            A = np.c_[np.ones(uu.size), uu.ravel(), vv.ravel(), uu.ravel() ** 2, uu.ravel() * vv.ravel(), vv.ravel() ** 2]
            k = np.linalg.lstsq(A, H[m, m].ravel(), rcond=None)[0]
            n = geom.normalize(n - x * k[1] - y * k[2])
        H, x, y = height(V, F, N, c, n, d, half)
        Hs = gaussian_filter(H, .22 / mm)
        # radial search for the crease
        th = np.linspace(0, 2 * np.pi, 96, endpoint=False); r = np.arange(1.8, half * 1000 * .98, .05)
        rr = np.zeros(len(th))
        for i, a in enumerate(th):
            pr = map_coordinates(Hs, [G // 2 + np.sin(a) * r / mm, G // 2 + np.cos(a) * r / mm], order=1) * 1000
            dd2 = np.gradient(np.gradient(pr, .05), .05)
            pk = np.nonzero((dd2[1:-1] > .22) & (dd2[1:-1] >= dd2[:-2]) & (dd2[1:-1] >= dd2[2:]))[0]
            rr[i] = r[pk[0] + 1] if len(pk) else np.nan
        res[name, s] = dict(c=c, n=n, x=x, y=y, r=rr, H=H, half=half)
        gx, gy = np.gradient(Hs * 1000, mm); lap = gaussian_filter(np.gradient(gx, mm)[0] + np.gradient(gy, mm)[1], 1)
        sh = np.clip(.55 + .5 * (-gy * .6 + gx * .8) , 0, 1)
        im = np.repeat((sh * 200)[..., None], 3, 2); im[..., 0] += np.clip(lap * 60, 0, 90)
        im = cv2.resize(im.clip(0, 255).astype(np.uint8), (322, 322), interpolation=cv2.INTER_LINEAR)
        for a, q in zip(th, rr):
            if np.isfinite(q): cv2.circle(im, (int((G / 2 + np.cos(a) * q / mm) * 2), int((G / 2 + np.sin(a) * q / mm) * 2)), 1, (60, 255, 60), -1)
        for q in range(-12, 13, 2):
            X = int((G / 2 + q / mm) * 2)
            if 0 <= X < 322: cv2.line(im, (X, 0), (X, 5), (255, 255, 0), 1); cv2.line(im, (0, X), (5, X), (255, 255, 0), 1)
        SR.label(im, f"{name} {s} +-{half*1000:.1f}mm"); tiles.append(im)
    import pickle; pickle.dump(res, open(S + "refnails.pkl", "wb"))
    cv2.imwrite(S + "n1.jpg", SR.sheet(tiles, 5)[..., ::-1], [1, 85])
    for k, v in res.items(): print(k, 'found', np.isfinite(v["r"]).sum(), 'curv', )
