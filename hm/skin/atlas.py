"""The unwrapped face and body as images: for every pixel its place on the template, its region weights, eye and lip coordinates.

    A = atlas("head", 2048)
    A["r_cheek"]     (H, W) float32
    A["P"]           (H, W, 3) template position in metres
    A.up("lip_s", 8192)
Everything is the same for all characters, so it is computed once per size and kept.
"""
from __future__ import annotations

import functools
import pathlib

import cv2
import numpy as np

from .. import geom

FILE = pathlib.Path(__file__).resolve().parents[2] / "data" / "skin" / "fields.npz"


@functools.lru_cache(maxsize=1)
def _file():
    z = np.load(FILE)
    return {k: z[k] for k in z.files}


@functools.lru_cache(maxsize=8)
def atlas(part, size):
    return Atlas(part, size)


def _rim(v):
    """Millimetres along the skin from the edge where the lips turn into the lining of the mouth (99 = far away). Closed lips touch each other at 6 to 8."""
    from scipy.sparse.csgraph import dijkstra

    P = v["P"].astype(np.float64) * 1000
    e = np.unique(geom.boundary_edges(v["F"]))
    e = e[(np.abs(P[e, 0]) < 40) & (np.abs(P[e, 1] - 1537) < 22) & (P[e, 2] > 90)]
    if not len(e):
        return np.full(len(P), 99.0, np.float32)
    A = geom.adjacency(len(P), v["F"]).tocoo()
    A.data = np.linalg.norm(P[A.row] - P[A.col], axis=1)
    return np.minimum(dijkstra(A.tocsr(), indices=e, min_only=True, limit=30), 99.0).astype(np.float32)


class Atlas:
    def __init__(self, part, size):
        z = _file()
        self.part, self.size = part, size
        self.v = {k[len(part) + 1:]: v for k, v in z.items() if k.startswith(part + "_")}
        self.raster = geom.UVRaster(self.v["uv"], self.v["uvF"], size)
        self.mask = self.raster.mask
        m = self.mask.astype(np.uint8)
        _, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(m)
        lut = np.zeros(lab.max() + 1, np.int64)
        lut[lab[ys, xs]] = ys * size + xs
        out = ~self.mask
        self._out = np.nonzero(out.ravel())[0]
        self._src = lut[lab[out]]
        self._c = {}

    def fill(self, img):
        """Extend colours past the edges of the unwrapped islands (whole image)."""
        flat = img.reshape(self.size * self.size, -1)
        flat[self._out] = flat[self._src]
        return img

    def __contains__(self, k):
        return k in self.v

    def __getitem__(self, k):
        if k not in self._c:
            if k == "J":
                self._c[k] = self._jacobian()
            else:
                if k == "rim" and k not in self.v:
                    self.v[k] = _rim(self.v)
                a = self.raster.interpolate(self.v[k].astype(np.float32), self.v["F"])
                self._c[k] = self.fill(np.clip(a, 0, 1) if k.startswith("r_") else a)
        return self._c[k]

    def up(self, k, size, interp=cv2.INTER_LINEAR):
        a = self[k]
        return a if size == self.size else cv2.resize(a, (size, size), interpolation=interp)

    def _jacobian(self):
        """(H, W, 4): millimetres along and across the flow lines per unit of image x and y (0..1, y down)."""
        v = self.v
        P, uv = v["P"].astype(np.float64), v["uv"].astype(np.float64)
        T, ft = geom.triangulate(v["F"])
        U, _ = geom.triangulate(v["uvF"])
        e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]
        a, b = uv[U[:, 1]] - uv[U[:, 0]], uv[U[:, 2]] - uv[U[:, 0]]
        det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        Pu = (e1 * b[:, 1:2] - e2 * a[:, 1:2]) / det[:, None]
        Pv = (e2 * a[:, 0:1] - e1 * b[:, 0:1]) / det[:, None]
        n, own = len(uv), np.zeros(len(uv), np.int64)  # per corner of the unwrapped skin: averaged over a seam (wrists, ankles, neck) two directions make nonsense, seen as a ring of specks
        own[U.ravel()] = T.ravel()
        w = np.abs(det)
        acc = np.zeros((n, 6))
        for c in range(3):
            for i in range(3):
                acc[:, i] += np.bincount(U[:, c], w * Pu[:, i], n)
                acc[:, 3 + i] += np.bincount(U[:, c], w * Pv[:, i], n)
        acc /= np.maximum(np.bincount(U.ravel(), np.repeat(w, 3), n), 1e-20)[:, None]
        f, N = v["flow"][own].astype(np.float64), v["N"][own].astype(np.float64)
        g = np.cross(N, f)
        J = np.stack([(acc[:, :3] * f).sum(1), -(acc[:, 3:] * f).sum(1), (acc[:, :3] * g).sum(1), -(acc[:, 3:] * g).sum(1)], 1) * 1000
        # f and -f mean the same line, but interpolation needs one sign: keep the signs per pixel by blending tensors is overkill, so use the nearest vertex
        R = self.raster
        b0 = R.bary
        w3 = np.stack([1 - b0[..., 0] - b0[..., 1], b0[..., 0], b0[..., 1]], -1)
        k = np.argmax(w3, -1)
        vid = U[np.maximum(R.tri, 0)]
        vid = np.take_along_axis(vid, k[..., None], -1)[..., 0]
        return self.fill(J[vid].astype(np.float32))
