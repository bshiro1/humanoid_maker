"""Shared by the export scripts that run inside Blender: empty scene, armature, vertex weights, blend shapes."""
import bmesh
import bpy
import numpy as np
from mathutils import Matrix


def empty():
    """A fresh file. Unlike factory settings this keeps the render device the worker has chosen."""
    bpy.ops.wm.read_homefile(use_empty=True, use_factory_startup=True)
    if bpy.context.scene is None:
        bpy.context.window.scene = bpy.data.scenes.new("Scene")


def restore():
    """Leave the worker ready to render again."""
    import builder

    bpy.context.scene.render.engine = "CYCLES"
    builder.choose_device()


def armature(rig, k, conv=None):
    ad = bpy.data.armatures.new("Armature")
    ob = bpy.data.objects.new("Armature", ad)  # Unreal knows this name from Blender and does not turn it into an extra bone
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    made = []
    for n, M, l in zip(rig["names"], np.asarray(rig["world"]), rig["length"]):
        e = ad.edit_bones.new(n)
        e.head, e.tail = (0, 0, 0), (0, max(l * k, .1), 0)
        M = M.copy()
        M[:3, 3] *= k
        if conv is not None:
            M = conv @ M
        e.matrix = Matrix(M)
        made.append(e)
    for e, p in zip(made, rig["parents"]):
        if p >= 0:
            e.parent = made[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


def weights(ob, names, J, W):
    """Exact weights through the bmesh deform layer."""
    for n in names:
        ob.vertex_groups.new(name=n)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    d = bm.verts.layers.deform.verify()
    for v, jj, ww in zip(bm.verts, J.tolist(), W.tolist()):
        x = v[d]
        for j, w in zip(jj, ww):
            if w > 0:
                x[j] = w
    bm.to_mesh(ob.data)
    bm.free()


def mesh(name, z, meta, mats, k, conv=lambda p: p):
    V, F, uv, uvF = z["V"], z["F"], z["uv"], z["uvF"]
    tri = F[:, 2] == F[:, 3]
    keep = np.ones(F.shape, bool)
    keep[tri, 3] = False
    size = np.where(tri, 3, 4)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.loops.add(int(keep.sum()))
    me.polygons.add(len(F))
    P = conv(V * k).astype(np.float32)
    me.attributes["position"].data.foreach_set("vector", P.ravel())
    me.loops.foreach_set("vertex_index", F[keep].astype(np.int32))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(size)[:-1]].astype(np.int32))
    l = me.uv_layers.new(name="UVMap", do_init=False)
    l.uv.foreach_set("vector", uv[uvF[keep]].astype(np.float32).ravel())
    (me.shade_flat if meta["flat"] else me.shade_smooth)()
    for m in mats:
        me.materials.append(m)
    a = me.attributes.get("material_index") or me.attributes.new("material_index", "INT", "FACE")
    a.data.foreach_set("value", z["fmat"].astype(np.int32))
    me.update(calc_edges=True)
    if not meta["flat"]:
        me.normals_split_custom_set_from_vertices(conv(z["N"]).astype(np.float32))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    at = z["morph_at"]
    keys(ob, P, {n: (z["morph_i"][at[i]:at[i + 1]], conv(z["morph_d"][at[i]:at[i + 1]] * k)) for i, n in enumerate(meta["morphs"])})
    return ob


def keys(ob, P, shapes):
    """Blend shapes from {name: (index, move)} on top of the points P."""
    if not shapes:
        return
    ob.shape_key_add(name="Basis", from_mix=False)
    for n, (j, d) in shapes.items():
        X = P.copy()
        X[j] += d
        kb = ob.shape_key_add(name=n, from_mix=False)
        kb.points.foreach_set("co", X.astype(np.float32).ravel())
        kb.value = 0.0  # new keys start at 1 and would be stored switched on
