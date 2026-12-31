"""Quick mesh views of hands and feet with optional wireframe."""
import sys, numpy as np, cv2
sys.path.insert(0, __import__('os').getcwd())
from hm import model, geom, softrender as SR
b = model.base()
S = __import__('os').environ['HM_NAILS_WORK']

def wire(img, V, F, d, c, h, up=(0, 1, 0), col=(30, 30, 30), hidden=None):
    H, W = img.shape[:2]
    R, o = SR.look_at(c + d, c)
    Q = (V - o) @ R.T
    k = H / h
    P = np.stack([W / 2 + Q[:, 0] * k, H / 2 - Q[:, 1] * k], 1)
    img = img.copy()
    N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vis = (N @ geom.normalize(np.asarray(d, float))) > 0
    for f in F[vis]:
        p = P[f]
        if (p < -50).any() or (p[:, 0] > W + 50).any() or (p[:, 1] > H + 50).any():
            continue
        cv2.polylines(img, [np.round(p * 16).astype(np.int32)], True, col, 1, cv2.LINE_AA, 4)
    return img

def shot(V, F, c, d, h, size=(480, 480), w=False, **kw):
    d = geom.normalize(np.asarray(d, float)) * .8
    im = SR.render(V, F, c + d, c, size=size, ortho=h, **kw)
    return wire(im, V, F, d, c, h) if w else im
