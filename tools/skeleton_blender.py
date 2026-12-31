"""Runs inside Blender, started by tools/build_skeleton.py: takes the CC0 skeleton of the Blender Studio "Human Base Meshes" bundle apart.

    blender -b --factory-startup -P tools/skeleton_blender.py -- bundle.blend outfolder

Writes bones.npz: every bone once (the left one of a pair) at four levels of detail in metres, y up, z to the front, with one common picture layout, and
fine.npz: the skull with its sculpted detail in the same layout.
"""
import sys

import bpy
import numpy as np

src, out = sys.argv[-2:]
P = "GEO-skeletion."
with bpy.data.libraries.load(src, link=False) as (a, b):
    b.objects = [n for n in a.objects if n.startswith(P) and not n.endswith(".R")] + ["Skull - Realistic"]
sc = bpy.context.scene
for o in list(sc.objects):
    bpy.data.objects.remove(o)
for o in b.objects:
    sc.collection.objects.link(o)
    o.hide_viewport = o.hide_render = False
bpy.context.view_layer.update()
x0 = bpy.data.objects[P + "hip"].matrix_world.translation.x


def mesh(o, lv):
    """Points (metres, y up), triangles, texture corners of an object at a subdivision level"""
    for m in o.modifiers:
        if m.type in ("SUBSURF", "MULTIRES"):
            m.levels = m.render_levels = lv
    bpy.context.view_layer.update()
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me, M = e.to_mesh(), np.array(o.matrix_world)
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    F, L, uv = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(len(me.loops) * 2)
    me.loop_triangles.foreach_get("vertices", F), me.loop_triangles.foreach_get("loops", L), me.uv_layers[0].data.foreach_get("uv", uv)
    e.to_mesh_clear()
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1), F.reshape(n, 3), uv.reshape(-1, 2)[L].reshape(n, 3, 2)


# ---- the picture layout: every bone has a square of its own, the skull four of them
BIG = {"skull|0": 2, "skull|1": 4, "skull|2": 8, "skull|3": 8, "ripcage": 4, "hip": 4}
for n in ("leg_femur", "leg_tibula", "leg_fibula", "arm_humerus", "arm_ulna", "arm_radius", "shoulder_scapula", "clavicle", "sacral", "hand_center", "foot_center"):
    BIG[n] = 8
names = [o.name[len(P):] for o in b.objects if o.name.startswith(P)]
cells = {}
for n in names:
    for k in (["skull|0", "skull|1", "skull|2", "skull|3"] if n == "skull" else [n]):
        small = any(w in n for w in ("proximal", "middle.", "distal")) and "thumb" not in n
        cells[k] = BIG.get(k.replace(".L", ""), 32 if small else 16)
place, at = {}, 0  # squares along a Z curve, the largest first: no gaps
for k in sorted(cells, key=lambda k: (cells[k], k)):
    q = 64 // cells[k]
    x = sum(((at >> (2 * i)) & 1) << i for i in range(6))
    y = sum(((at >> (2 * i + 1)) & 1) << i for i in range(6))
    place[k] = (x / 64, y / 64, 1 / cells[k])
    at += q * q
print("LAYOUT", len(place), at / 4096)


def lay(n, U):
    t = np.floor(U[..., 0].mean(1)).astype(int) if n == "skull" else np.zeros(len(U), int)
    q = np.array([place[f"skull|{i}" if n == "skull" else n] for i in t])
    u = np.clip(U - np.stack([t, 0 * t], 1)[:, None], 0, 1) * .97 + .015
    return q[:, None, :2] + u * q[:, None, 2:], t


D = {}
real, thin = bpy.data.objects["Skull - Realistic"], bpy.data.objects[P + "skull"]
A, B_ = mesh(real, 0)[0], mesh(thin, 0)[0]
ca, cb = A.mean(0), B_.mean(0)
k_skull = float(np.sqrt(((B_ - cb) ** 2).sum() / ((A - ca) ** 2).sum()))
off = cb - ca * k_skull
print("SKULL fits to", np.abs(A * k_skull + off - B_).max() * 1000, "mm, size", k_skull)


def make(name, V, F, U, tag):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1).tolist(), [], F.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", U.reshape(-1))
    me.attributes.new("tooth", "FLOAT", "FACE").data.foreach_set("value", tag.astype(np.float32))
    me.shade_smooth()
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    return o


def smaller(o, share):
    """The same bone with fewer triangles"""
    m = o.modifiers.new("d", "DECIMATE")
    m.ratio, m.use_collapse_triangulate = share, True
    bpy.context.view_layer.update()
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = e.to_mesh()
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    F, L, uv = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32), np.empty(len(me.loops) * 2)
    me.loop_triangles.foreach_get("vertices", F), me.loop_triangles.foreach_get("loops", L), me.uv_layers[0].data.foreach_get("uv", uv)
    e.to_mesh_clear()
    o.modifiers.remove(m)
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1), F.reshape(n, 3), uv.reshape(-1, 2)[L].reshape(n, 3, 2)


total = [0] * 4
for n in names:
    o = bpy.data.objects[P + n]
    skull, twice = n == "skull", 2 if n.endswith(".L") else 1
    s = np.array([x0 if n in ("hip", "ripcage") or not skull else 0.0, 0, 0])
    shift = lambda V: V * k_skull + off if skull else V
    raw0 = len(mesh(o, 0)[1])
    V, F, U = mesh(real if skull else o, 1)
    V = shift(V)
    if abs(V[:, 0].mean()) > 2:
        V = V - [x0, 0, 0]
    U, t = lay(n, U)
    ob = make("low_" + n, V, F, U, t >= 2)
    if skull:  # the sculpted detail: sutures, foramina, the grain of the bone
        Vh, Fh, Uh = mesh(real, 3)
        np.savez(out + "/fine.npz", V=shift(Vh).astype(np.float32), F=Fh, U=lay(n, Uh)[0].astype(np.float32))
    want = {2: 24000, 3: 5200, 4: 1500} if skull else {2: max(raw0 * .8, 40), 3: max(raw0 * .17, 16), 4: max(raw0 * .062, 8)}
    lv = {1: (V, F, U)}
    for q in (2, 3, 4):
        lv[q] = smaller(ob, min(want[q] / len(F), 1.0))
    for q, (v, f, u) in lv.items():
        total[q - 1] += len(f) * twice
        w, i = np.unique(f, return_inverse=True)
        D[f"{n}|{q}|V"], D[f"{n}|{q}|F"], D[f"{n}|{q}|U"] = v[w].astype(np.float32), i.reshape(-1, 3).astype(np.int32), u.astype(np.float32)
        if skull:  # 1: jaw and lower teeth
            c = np.array([place[f"skull|{j}"] for j in range(4)])
            m = u.mean(1)
            D[f"{n}|{q}|J"] = np.stack([((m >= c[j, :2]) & (m <= c[j, :2] + c[j, 2])).all(1) for j in (1, 3)]).any(0)
    M = np.array(o.matrix_world)[:3, 3]
    D[n + "|O"] = np.array([M[0] - (x0 if abs(M[0]) > 2 else 0), M[2], -M[1]], np.float32)
print("TRIANGLES", total)
np.savez_compressed(out + "/bones.npz", **D)
