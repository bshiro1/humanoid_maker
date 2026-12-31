"""Checks the geometry core against shapes with known answers. Run: .venv/Scripts/python.exe tests/test_geom.py"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import geom, noise  # noqa: E402


def cube():
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    F = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    return V, F


def main():
    t0 = time.time()
    V, F = cube()
    e, fe = geom.unique_edges(F)
    assert len(e) == 12 and (fe >= 0).all()

    # Catmull-Clark: closed mesh stays closed, Euler number stays 2, cube heads to a rounded, symmetric blob
    v, f = V, F
    for level in range(5):
        S, f2, L = geom.subdivide(len(v), f)
        assert np.allclose(np.asarray(S.sum(1)).ravel(), 1, atol=1e-5), "weights must sum to one"
        assert len(geom.child_faces(f)) == len(f2)
        v, f = S @ v, f2
        ed, _ = geom.unique_edges(f)
        assert len(v) - len(ed) + len(f) == 2, "Euler characteristic"
        assert len(geom.boundary_edges(f)) == 0
    assert np.allclose(v.mean(0), 0, atol=1e-4)
    N = geom.vertex_normals(v, f)
    assert (np.einsum("nd,nd->n", N, geom.normalize(v)) > 0.9).all(), "normals must point outward"

    # mixed triangles and quads, with a border
    Vp = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0.5, 0]], float)
    Fp = np.array([[0, 1, 2, 3], [1, 4, 2, 2]])
    S, fp, L = geom.subdivide(5, Fp)
    assert len(fp) == 4 + 3 and np.allclose(np.asarray(S.sum(1)).ravel(), 1, atol=1e-5)
    vp = L @ Vp
    assert np.isclose(geom.face_areas(vp, fp).sum(), geom.face_areas(Vp, Fp).sum(), atol=1e-5), "split must cover the same area"
    assert (np.cross(vp[fp[:, 1]] - vp[fp[:, 0]], vp[fp[:, 2]] - vp[fp[:, 0]])[:, 2] > 0).all(), "winding preserved"

    # closest point and rays against a unit sphere
    s = geom.normalize(v)
    surf = geom.Surface(s, f)
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(20000, 3)) * 1.5
    tri, bary, dist, pts = surf.closest(Q)
    exact = np.abs(np.linalg.norm(Q, axis=1) - 1)
    assert (tri >= 0).all() and np.abs(dist - exact).max() < 4e-3, np.abs(dist - exact).max()
    d, hit = surf.raycast(np.zeros((5000, 3)), geom.normalize(rng.normal(size=(5000, 3))))
    assert (hit >= 0).all() and np.abs(d - 1).max() < 4e-3
    sd, _, _ = surf.signed_distance(Q)
    assert ((np.linalg.norm(Q, axis=1) > 1.01) <= (sd > 0)).all() and ((np.linalg.norm(Q, axis=1) < 0.99) <= (sd < 0)).all()
    ao = surf.ambient_occlusion(s[:2000], geom.normalize(s[:2000]), rays=32, max_dist=3)
    assert ao.min() > 0.98, "a convex shape is not occluded"
    th = surf.thickness(s[:500], geom.normalize(s[:500]), rays=128, max_dist=3)
    assert abs(th.mean() - 4 / 3) < 0.03, th.mean()  # mean cosine-weighted chord of a unit sphere is 4/3
    M = geom.transfer_matrix(tri, bary, surf.T, len(s))
    assert np.allclose(M @ s, pts, atol=1e-9)

    # rasteriser: a full-tile quad covers everything and interpolates linearly
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    q = np.array([[0, 1, 2, 3]])
    r = geom.UVRaster(uv, q, 256)
    assert r.mask.all()
    im = r.interpolate(uv, q)
    assert abs(im[0, 0, 1] - (1 - 0.5 / 256)) < 1e-4 and abs(im[-1, -1, 0] - (1 - 0.5 / 256)) < 1e-4
    img = np.zeros((64, 64, 3), np.float32)
    m = np.zeros((64, 64), bool)
    m[20:40, 20:40] = True
    img[m] = (1, 2, 3)
    dl = geom.dilate(img, m, 5)
    assert np.allclose(dl[18, 30], (1, 2, 3)) and np.allclose(dl[5, 5], 0)

    n = noise.fbm(rng.random((50000, 3)) * 10, 1.0, 4)
    assert abs(n.mean()) < 0.02 and 0.1 < n.std() < 0.35
    f1, f2_, cid = noise.worley(rng.random((50000, 3)) * 10, 1.0)
    assert (f2_ >= f1).all() and f1.max() < 1.75 and 0 <= cid.min() and cid.max() <= 1
    print("geometry core OK in %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
