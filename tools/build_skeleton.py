"""Makes data/fantasy/skeleton.npz and bones_*.jpg, the skeletons of hm/fantasy/bones.py.

    .venv/Scripts/python.exe tools/build_skeleton.py path/to/human_base_meshes_bundle.blend [folder for the steps between]

Source: "Human Base Meshes" bundle v1.4.1, Blender Studio and the Blender community, CC0 (blender.org, Demo Files, Asset Bundles).
Step 1 (tools/skeleton_blender.py, in Blender): every bone at four levels with one picture layout. Step 2 (here): pictures that belong to the bones and not to a person:
bones_stain (blotches, grain, cracks and pits), bones_form (edges, teeth, slow change), bones_ao (how open the surroundings are), bones_normal (the sculpted
skull, sutures and pores). bones.colours() mixes them with the colour of the bones for each person.
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import bake, geom, noise, render  # noqa: E402

OUT, S = ROOT / "data" / "fantasy", 4096


def curve(V, F):
    """How much a point stands out of its neighbours: -1 hollow, 1 ridge"""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.concatenate([E, E[:, ::-1]])
    A = sp.csr_matrix((np.ones(len(E), np.float32), (E[:, 0], E[:, 1])), (len(V), len(V)))
    n = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    L = np.asarray(A @ V) / n[:, None]
    d = np.bincount(E[:, 0], np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), len(V)) / n
    h = ((V - L) * geom.vertex_normals(V, F)).sum(1) / np.maximum(d, 1e-9)
    for _ in range(3):
        h = .5 * h + .5 * np.asarray(A @ h) / n
    return h


def main(src, work):
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(round(time.time() - t0), *a, flush=True)
    if not (work / "bones.npz").exists() or not (work / "fine.npz").exists():
        subprocess.run([str(render.find_blender()), "-b", "--factory-startup", "-noaudio", "-t", "2", "-P", str(ROOT / "tools" / "skeleton_blender.py"), "--", str(src), str(work)], check=True, stdout=subprocess.DEVNULL)
    say("bones")
    Z = dict(np.load(work / "bones.npz"))
    names = sorted({k.split("|")[0] for k in Z})
    V, F, U, own, n = [], [], [], [], 0
    for i, b in enumerate(names):
        V.append(Z[b + "|1|V"] * 100.0), F.append(Z[b + "|1|F"] + n), U.append(Z[b + "|1|U"]), own.append(np.full(len(F[-1]), i))
        n += len(V[-1])
    V, F, U, own = np.concatenate(V).astype(float), np.concatenate(F).astype(np.int64), np.concatenate(U).astype(float), np.concatenate(own)
    flat = lambda u: (u.reshape(-1, 2), np.arange(len(u) * 3).reshape(-1, 3))
    left = np.isin(own, [i for i, b in enumerate(names) if b.endswith(".L")])
    ao = bake.vertex_occlusion(np.concatenate([V, V * [-1, 1, 1]]) / 100, np.concatenate([F, F[left][:, ::-1] + n]), 48, .045, np.arange(n))[:n]
    say("shade")
    f = np.load(work / "fine.npz")
    Vf, Ff, Uf = f["V"] * 100.0, f["F"].astype(np.int64), f["U"].astype(float)
    fine = bake.vertex_occlusion(Vf / 100, Ff, 20, .010)
    say("fine shade")
    pic = lambda x, A, u: bake.paint(x, A, *flat(u), S)
    AO, on = pic(ao, F, U)
    a, skull = pic(fine, Ff, Uf)
    AO = np.where(skull, AO * np.clip(a * 1.08, 0, 1) ** 1.3, AO)
    edge = pic(curve(V, F), F, U)[0]
    e = pic(curve(Vf, Ff), Ff, Uf)[0]
    edge = np.where(skull, .35 * edge / .05 + .65 * e / .02, edge / .05)
    say("pictures")
    P = np.stack([pic(V[:, i], F, U)[0] for i in range(3)], -1)
    q = P[on]
    full = lambda x: (lambda o: (o.__setitem__(on, x), o)[1])(np.zeros((S, S), np.float32))
    to = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1)
    fb = noise.fbm
    slow = to(fb(q, .045, 3, seed=21), -.45, .45)
    blot = to(.62 * fb(noise.warp(q, .12, 2.0, seed=4), .12, 6, gain=.58, seed=3) + .38 * fb(q, .55, 5, gain=.6, seed=5), -.42, .42)
    grain = to(.6 * fb(q * np.float32([1, .12, 1]), 5.0, 3, seed=7) + .4 * fb(q, 14.0, 2, seed=8), -.5, .5)
    line = np.abs(fb(noise.warp(q, .5, .35, seed=12), .17, 4, gain=.52, seed=11))
    crack = to(line, .011, .0025) * to(fb(q, .09, 3, seed=13), .06, .20)
    f1 = noise.worley(q, 8.5, 1.0, seed=14)[0]
    holes = to(f1, .34, .16) * to(fb(q, .33, 4, seed=15), .02, .22)
    fluff = fb(q, 2.2, 5, gain=.6, seed=16)
    say("noise")
    cell = np.floor(np.clip(Z["skull|1|U"].mean(1), 0, .9999) * 8).astype(int) @ [1, 8]
    count = np.bincount(cell, minlength=64)
    tooth = np.zeros((S, S), np.float32)
    middle = (Z["skull|1|V"] * 100.0)[Z["skull|1|F"]].mean(1)
    for c in np.nonzero(count > 10000)[0]:  # upper and lower teeth fill most of one small square each; a corner of the forehead lies in there too
        r = np.s_[(7 - c // 8) * S // 8:(8 - c // 8) * S // 8, c % 8 * S // 8:(c % 8 + 1) * S // 8]  # row 0 of a picture is its top, v = 1
        m = np.median(middle[cell == c], 0)
        near = np.linalg.norm(P[r] - m, axis=-1) < 5.5
        tooth[r] = near & on[r]
        assert near[on[r]].mean() > .3, "the square of the teeth holds something else"
    H = full(-.034 * np.maximum(crack, .6 * holes) + .010 * (grain - .5) + .011 * fluff) * (1 - tooth)  # centimetres
    du = np.linalg.norm(np.roll(P, -1, 1) - np.roll(P, 1, 1), axis=-1)
    dv = np.linalg.norm(np.roll(P, -1, 0) - np.roll(P, 1, 0), axis=-1)
    inside = cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ok = inside & (du > 1e-4) & (dv > 1e-4) & (du < .2) & (dv < .2)
    gx = np.where(ok, (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / np.maximum(du, 1e-4), 0)
    gy = np.where(ok, (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / np.maximum(dv, 1e-4), 0)
    k = np.clip(1.0 / np.maximum(np.hypot(gx, gy) / .9, 1), 0, 1)
    N = np.stack([-gx * k, gy * k, np.ones_like(gx)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    detail = np.uint8(np.clip(N * 127.5 + 128, 0, 255))
    say("relief")
    low = bake.Corners(V, F, *flat(U))
    body = own != names.index("skull")
    rest = bake.Corners(V, F[body], *flat(U[body]), N=bake.smooth_normals(V, F))
    high = bake.Corners(Vf, Ff, *flat(Uf))
    for x in ("P", "N", "UV", "tan"):
        setattr(high, x, np.concatenate([getattr(high, x), getattr(rest, x)]))
    normal, _ = bake.rebase_normals(high, low, S, detail)
    say("normals")
    n8 = lambda x: np.uint8(np.clip(x, 0, 1) * 255 + .5)
    out = {"stain": np.stack([n8(full(blot)), n8(full(grain)), n8(full(np.maximum(crack, .7 * holes)))], -1), "form": np.stack([n8(np.where(on, .5 + .5 * np.clip(edge, -1, 1), .5)), n8(tooth), n8(full(slow))], -1), "ao": np.repeat(n8(AO)[..., None], 3, -1)}
    for x, im in out.items():
        im = bake.pad(im, on, smooth=True)
        cv2.imwrite(str(work / f"bones_{x}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(work / "bones_normal.jpg"), normal[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    for x in ("bones_stain.jpg", "bones_form.jpg", "bones_ao.jpg", "bones_normal.jpg"):
        put(OUT / x, (work / x).read_bytes())
    put(OUT / "skeleton.npz", (work / "bones.npz").read_bytes())
    say("done", [(p.name, p.stat().st_size >> 10) for p in OUT.glob("bones_*.jpg")])


def put(path, data):
    """In one move, so that nobody reads half a file"""
    q = path.with_name(path.name + ".tmp")
    q.write_bytes(data)
    os.replace(q, path)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(tempfile.mkdtemp()))
