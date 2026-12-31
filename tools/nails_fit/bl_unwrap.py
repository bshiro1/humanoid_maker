import bpy, sys, numpy as np
src, out = sys.argv[sys.argv.index("--") + 1:][:2]
z = np.load(src); V, Q, low = z["V"], z["q1"], z["low"]
me = bpy.data.meshes.new("f"); me.from_pydata([(float(a), -float(c), float(b)) for a, b, c in V], [], [tuple(int(i) for i in q) for q in Q]); me.update()
o = bpy.data.objects.new("f", me); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active = o; o.select_set(True)
side = {}
for p in me.polygons:
    for k in p.edge_keys: side.setdefault(k, []).append(bool(low[p.index]))
for e in me.edges:
    s = side.get(e.key, [])
    if len(s) == 2 and s[0] != s[1]: e.use_seam = True
me.uv_layers.new(name="uv"); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.012)
try:
    bpy.ops.uv.minimize_stretch(iterations=60)
except Exception as ex: print("no minimise", ex)
bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(margin=.015, rotate=True)
bpy.ops.object.mode_set(mode="OBJECT")
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get("uv", uv); np.save(out, uv.reshape(-1, 4, 2)); print("SAVED", uv.min(), uv.max())
