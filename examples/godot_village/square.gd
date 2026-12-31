extends Node3D
## The place: a small village square at dusk, built from boxes, six surfaces and a few props (all CC0, see CREDITS.md).
## Nothing in this file has to do with Humanoid Maker; the people are in village.gd.

const SURFACES := {	# folder name, metres one picture covers
	"stones": ["cobblestone_floor_08", 2.4], "plaster": ["plastered_wall_04", 2.6], "tiles": ["clay_roof_tiles_02", 1.6],
	"beam": ["medieval_wood", 1.1], "planks": ["weathered_planks", 1.6], "blocks": ["medieval_blocks_02", 2.2]}
const WARM := Color(1.0, 0.63, 0.32)

var _tools := {}
var _flames: Array[OmniLight3D] = []
var _noise := FastNoiseLite.new()

func _ready() -> void:
	_sky()
	_quad("stones", Transform3D(Basis.IDENTITY, Vector3.ZERO), Vector2(70, 70))
	_house(Transform3D(Basis(Vector3.UP, 0.05), Vector3(-1.5, 0, -14.5)), Vector3(8.0, 5.2, 6.0), 1)
	_house(Transform3D(Basis(Vector3.UP, -0.12), Vector3(8.0, 0, -13.0)), Vector3(6.4, 3.4, 6.0), 2)
	_house(Transform3D(Basis(Vector3.UP, PI / 2 + 0.08), Vector3(-11.5, 0, -6.0)), Vector3(8.4, 5.0, 6.0), 3)
	_house(Transform3D(Basis(Vector3.UP, PI / 2 - 0.05), Vector3(-12.5, 0, 4.5)), Vector3(7.4, 3.4, 6.0), 4)
	_house(Transform3D(Basis(Vector3.UP, -PI / 2 + 0.06), Vector3(13.0, 0, -4.0)), Vector3(8.0, 5.2, 6.0), 5)
	_house(Transform3D(Basis(Vector3.UP, 0.2), Vector3(-10.5, 0, -19.0)), Vector3(7.0, 5.4, 6.0), 6)
	_house(Transform3D(Basis(Vector3.UP, -0.3), Vector3(16.5, 0, -17.0)), Vector3(7.0, 5.6, 6.0), 7)
	_well(Vector3(-2.6, 0, -5.4))
	_smithy(Vector3(6.4, 0, -4.6))
	_stall(Vector3(-5.4, 0, -0.6), 0.75)
	_prop("wine_barrel_01", Vector3(-7.6, 0, 1.4), 0.4)
	_prop("wine_barrel_01", Vector3(-8.2, 0, 0.7), 1.9)
	_prop("wooden_crate_02", Vector3(-7.5, 0, 2.4), 0.2)
	_prop("wooden_crate_02", Vector3(4.0, 0, -8.6), 1.1)
	_prop("wine_barrel_01", Vector3(3.0, 0, -9.3), 1.1)
	_prop("wooden_bucket_01", Vector3(-1.5, 0, -4.6), 0.0)
	for at: Vector3 in [Vector3(2.9, 0, 1.4), Vector3(-6.9, 0, -2.4), Vector3(1.4, 0, -9.6), Vector3(-2.6, 0, 6.2)]:
		_lantern(at)
	_lantern(Vector3(4.4, 0, 6.3), 4.0)	# beside the hero
	for m: String in _tools:
		var mesh := MeshInstance3D.new()
		mesh.name = m.capitalize()
		_tools[m].generate_normals()
		_tools[m].generate_tangents()
		mesh.mesh = _tools[m].commit()
		mesh.material_override = _surface(m)
		add_child(mesh)

	var probe := ReflectionProbe.new()	# eyes and armour mirror the houses, not the sky behind them
	probe.size = Vector3(44, 16, 44)
	probe.position = Vector3(0, 7.9, 0)
	probe.origin_offset = Vector3(0, -6.2, 0)
	probe.enable_shadows = true
	probe.cull_mask = 1
	add_child(probe)

func _process(_dt: float) -> void:	# fire is never still
	for i in _flames.size():
		var t := Time.get_ticks_msec() * 0.001 + i * 7.0
		_flames[i].light_energy = _flames[i].get_meta("energy") * (1.0 + 0.35 * _noise.get_noise_2d(t * 260.0, i * 50.0))

func _sky() -> void:
	var e := Environment.new()
	var sky := Sky.new()
	var pano := PanoramaSkyMaterial.new()
	pano.panorama = load("res://assets/sky/qwantani_dusk_2_puresky_2k.hdr")
	sky.sky_material = pano
	e.background_mode = Environment.BG_SKY
	e.sky = sky
	e.sky_rotation = Vector3(0, deg_to_rad(200), 0)
	e.background_energy_multiplier = 0.34
	e.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	e.tonemap_mode = Environment.TONE_MAPPER_AGX
	e.tonemap_exposure = 1.12
	e.ssao_enabled = true
	e.ssao_radius = 0.8
	e.ssao_intensity = 1.6
	e.ssil_enabled = true
	e.glow_enabled = true
	e.glow_intensity = 0.5
	e.glow_bloom = 0.04
	e.fog_enabled = true
	e.fog_density = 0.006
	e.fog_light_color = Color(0.16, 0.17, 0.24)
	e.fog_sky_affect = 0.1
	var w := WorldEnvironment.new()
	w.environment = e
	add_child(w)
	var sun := DirectionalLight3D.new()	# the last light from the west
	sun.light_color = Color(1.0, 0.72, 0.52)
	sun.light_energy = 0.3
	sun.light_angular_distance = 4.0
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 32.0
	sun.shadow_blur = 1.5
	sun.rotation = Vector3(deg_to_rad(-17), deg_to_rad(62), 0)
	add_child(sun)

func _surface(m: String) -> StandardMaterial3D:
	var s := StandardMaterial3D.new()
	if m == "glow":
		s.albedo_color = Color(0.9, 0.6, 0.3)
		s.emission_enabled = true
		s.emission = WARM
		s.emission_energy_multiplier = 1.6
		return s
	if m in ["iron", "dark", "cloth"]:
		s.albedo_color = {"iron": Color(0.12, 0.12, 0.13), "dark": Color(0.03, 0.035, 0.05), "cloth": Color(0.36, 0.09, 0.07)}[m]
		s.metallic = 0.8 if m == "iron" else 0.0
		s.roughness = {"iron": 0.42, "dark": 0.15, "cloth": 0.95}[m]
		s.cull_mode = BaseMaterial3D.CULL_DISABLED
		return s
	var file: String = "res://assets/surfaces/" + SURFACES[m][0]
	s.albedo_texture = load(file + "_color.jpg")
	s.normal_enabled = true
	s.normal_texture = load(file + "_normal.jpg")
	s.ao_enabled = true
	s.ao_texture = load(file + "_orm.jpg")
	s.ao_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
	s.roughness_texture = load(file + "_orm.jpg")
	s.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
	s.albedo_color = {"plaster": Color(0.86, 0.8, 0.7), "beam": Color(0.55, 0.45, 0.38), "stones": Color(0.8, 0.78, 0.78), "blocks": Color(0.72, 0.72, 0.74)}.get(m, Color.WHITE)
	s.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	return s

# ---- building blocks: everything of one surface goes into one mesh, pictures in metres

func _tool(m: String) -> SurfaceTool:
	if not _tools.has(m):
		_tools[m] = SurfaceTool.new()
		_tools[m].begin(Mesh.PRIMITIVE_TRIANGLES)
	return _tools[m]

func _corner(st: SurfaceTool, p: Vector3, uv: Vector2) -> void:
	st.set_uv(uv)
	st.add_vertex(p)

func _face(m: String, a: Vector3, b: Vector3, c: Vector3, d: Vector3, turn := false) -> void:	# clockwise from outside; u along a-b
	var st := _tool(m)
	var k: float = 1.0 / SURFACES[m][1] if SURFACES.has(m) else 1.0
	var u := a.distance_to(b) * k
	var v := a.distance_to(d) * k
	var s := Vector2(absf(a.x + a.z * 0.7), absf(a.y)) * k * 0.37	# no two walls alike
	var q := [s, s + Vector2(u, 0), s + Vector2(u, v), s + Vector2(0, v)]
	if turn:
		q = [s, s + Vector2(0, u), s + Vector2(v, u), s + Vector2(v, 0)]
	for i: int in [0, 1, 2, 0, 2, 3]:
		_corner(st, [a, b, c, d][i], q[i])

func _box(m: String, at: Transform3D, size: Vector3, grain := -1) -> void:	# grain: 0 x, 1 y, 2 z = the way the wood runs
	var h := size / 2.0
	for f: Array in [[0, 1, 2], [0, 1, -2], [2, 1, 0], [2, 1, -0.5], [0, 2, 1], [0, 2, -1.5]]:
		var ax: int = f[0]
		var ay: int = f[1]
		var az := int(absf(f[2]))
		var back: bool = f[2] < 0
		if f == [2, 1, -0.5]: az = 0
		elif f == [0, 2, -1.5]: az = 1
		var x := Vector3.ZERO
		var y := Vector3.ZERO
		var z := Vector3.ZERO
		x[ax] = h[ax]
		y[ay] = h[ay]
		z[az] = -h[az] if back else h[az]
		if x.cross(y).dot(z) < 0.0:
			x = -x
		_face(m, at * (z - x + y), at * (z + x + y), at * (z + x - y), at * (z - x - y), grain >= 0 and (grain != ax) != (m == "beam"))

func _quad(m: String, at: Transform3D, size: Vector2) -> void:
	var x := size.x / 2.0
	var z := size.y / 2.0
	_face(m, at * Vector3(-x, 0, -z), at * Vector3(x, 0, -z), at * Vector3(x, 0, z), at * Vector3(-x, 0, z))

func _put(at: Transform3D, x: float, y: float, z: float, turn := Vector3.ZERO) -> Transform3D:
	return at * Transform3D(Basis.from_euler(turn), Vector3(x, y, z))

# ---- things

func _house(at: Transform3D, size: Vector3, luck: int) -> void:	# the front looks to +z
	var w := size.x
	var h := size.y
	var d := size.z
	var rise := d * 0.62
	var r := RandomNumberGenerator.new()
	r.seed = luck * 77
	_box("blocks", _put(at, 0, 0.35, 0), Vector3(w + 0.16, 0.7, d + 0.16))
	_box("plaster", _put(at, 0, h / 2.0, 0), Vector3(w, h, d))
	for s: float in [-1.0, 1.0]:	# gables
		var st := _tool("plaster")
		var k: float = 1.0 / SURFACES["plaster"][1]
		var p := [at * Vector3(s * w / 2, h, s * d / 2), at * Vector3(s * w / 2, h + rise, 0), at * Vector3(s * w / 2, h, -s * d / 2)]
		var uv := [Vector2(0, 0), Vector2(d / 2, -rise) * k, Vector2(d, 0) * k]
		for i in 3:
			_corner(st, p[i], uv[i])
		var slope := Vector2(d / 2 + 0.45, (d / 2 + 0.45) * rise * 2.0 / d)	# roof
		var top := h + rise + 0.05
		var a := at * Vector3(-w / 2 - 0.4, top, 0)
		var b := at * Vector3(w / 2 + 0.4, top, 0)
		var c := at * Vector3(w / 2 + 0.4, top - slope.y, s * slope.x)
		var e := at * Vector3(-w / 2 - 0.4, top - slope.y, s * slope.x)
		var down := Vector3(0, -0.14, 0)
		if s > 0:
			_face("tiles", a, b, c, e)
			_face("beam", e, c, c + down, e + down)
			_face("planks", e + down, c + down, b + down, a + down)
		else:
			_face("tiles", b, a, e, c)
			_face("beam", c, e, e + down, c + down)
			_face("planks", c + down, e + down, a + down, b + down)
		_beam(at, Vector3(s * (w / 2 + 0.36), top - slope.y - 0.08, d / 2 + 0.42), Vector3(s * (w / 2 + 0.36), top - 0.06, 0), 0.14)
		_beam(at, Vector3(s * (w / 2 + 0.36), top - slope.y - 0.08, -d / 2 - 0.42), Vector3(s * (w / 2 + 0.36), top - 0.06, 0), 0.14)
	var floors := 2 if h > 4.5 else 1
	var bays := int(w / 1.6)
	for z: float in [d / 2, -d / 2]:	# timber frame, front and back
		for i in bays + 1:
			var x := -w / 2 + w * i / bays
			_beam(at, Vector3(x, 0.7, z), Vector3(x, h, z), 0.2)
		for y: float in [0.8, h * 0.52, h - 0.1] if floors == 2 else [0.8, h - 0.1]:
			_beam(at, Vector3(-w / 2, y, z), Vector3(w / 2, y, z), 0.2)
		_beam(at, Vector3(-w / 2, 0.8, z), Vector3(-w / 2 + w / bays, h * (0.52 if floors == 2 else 0.95), z), 0.16)
		_beam(at, Vector3(w / 2, 0.8, z), Vector3(w / 2 - w / bays, h * (0.52 if floors == 2 else 0.95), z), 0.16)
	for s: float in [-1.0, 1.0]:	# the sides
		for z: float in [-d / 4, 0.0, d / 4]:
			_beam(at, Vector3(s * w / 2, 0.7, z), Vector3(s * w / 2, h + rise * (1.0 - absf(z) * 2.0 / d), z), 0.18)
		for y: float in [0.8, h - 0.1]:
			_beam(at, Vector3(s * w / 2, y, -d / 2), Vector3(s * w / 2, y, d / 2), 0.2)
	var door := r.randi_range(1, bays - 2)
	for level in floors:
		for i in range(1, bays - 1):
			var x := -w / 2 + w * (i + 0.5) / bays
			if level == 0 and i == door:
				_box("planks", _put(at, x, 1.05, d / 2 + 0.03), Vector3(1.05, 2.1, 0.08), 1)
				_box("beam", _put(at, x, 2.16, d / 2 + 0.07), Vector3(1.4, 0.18, 0.2), 0)
				_box("beam", _put(at, x - 0.6, 1.05, d / 2 + 0.07), Vector3(0.15, 2.1, 0.18), 1)
				_box("beam", _put(at, x + 0.6, 1.05, d / 2 + 0.07), Vector3(0.15, 2.1, 0.18), 1)
				_box("blocks", _put(at, x, 0.07, d / 2 + 0.4), Vector3(1.5, 0.14, 0.7))
				continue
			_window(_put(at, x, (1.75 if floors == 1 else 1.7) if level == 0 else h * 0.76, d / 2 + 0.06), r.randf() < 0.55)
	_box("blocks", _put(at, w * 0.3, h + rise * 0.85, -d * 0.12), Vector3(0.7, 1.7, 0.7))

func _beam(at: Transform3D, a: Vector3, b: Vector3, thick: float) -> void:
	var d := (b - a).normalized()
	var x := d.cross(Vector3.RIGHT if absf(d.x) < 0.7 else Vector3.BACK).normalized()
	_box("beam", at * Transform3D(Basis(x, d, x.cross(d)), (a + b) / 2.0), Vector3(thick, a.distance_to(b) + thick * 0.6, thick), 1)

func _window(at: Transform3D, lit: bool) -> void:
	_box("glow" if lit else "dark", at, Vector3(0.8, 0.95, 0.03))
	for x: float in [-0.43, 0.0, 0.43]:
		_box("beam", _put(at, x, 0, 0.02), Vector3(0.09 if x != 0.0 else 0.05, 1.05, 0.1), 1)
	for y: float in [-0.52, 0.0, 0.52]:
		_box("beam", _put(at, 0, y, 0.02), Vector3(0.96, 0.09 if y != 0.0 else 0.05, 0.1), 0)
	if lit:
		_light(at * Vector3(0, 0, 0.6), 0.6, 4.5, false, false)

func _light(at: Vector3, energy: float, reach: float, shadow := true, flame := true) -> void:
	var o := OmniLight3D.new()
	o.position = at
	o.light_color = WARM
	o.light_energy = energy
	o.omni_range = reach
	o.light_size = 0.1
	o.shadow_blur = 3.0	# the locks of the hair would draw saw teeth on the cheek
	o.shadow_enabled = shadow
	o.shadow_bias = 0.03
	add_child(o)
	if flame:
		o.set_meta("energy", energy)
		_flames.append(o)

func _prop(what: String, at: Vector3, turn: float, size := 1.0) -> Node3D:
	var n: Node3D = load("res://assets/props/%s/%s.gltf" % [what, what]).instantiate()
	n.position = at
	n.rotation.y = turn
	n.scale = Vector3.ONE * size
	add_child(n)
	return n

func _lantern(at: Vector3, energy := 1.7) -> void:
	_box("beam", Transform3D(Basis.IDENTITY, at + Vector3(0, 1.35, 0)), Vector3(0.12, 2.7, 0.12), 1)
	_box("beam", Transform3D(Basis.IDENTITY, at + Vector3(0.2, 2.55, 0)), Vector3(0.62, 0.09, 0.09), 0)
	for m: GeometryInstance3D in _prop("wooden_lantern_01", at + Vector3(0.42, 2.12, 0), 0.4).find_children("*", "GeometryInstance3D", true, false):
		m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF	# the light sits inside it
	_flame(at + Vector3(0.42, 2.27, 0), 0.16)
	_light(at + Vector3(0.42, 2.2, 0.0), energy, 11.0)

func _flame(at: Vector3, size: float) -> void:
	var m := MeshInstance3D.new()
	var q := QuadMesh.new()
	q.size = Vector2(size, size * 1.9)
	var s := ShaderMaterial.new()
	s.shader = load("res://flame.gdshader")
	m.mesh = q
	m.material_override = s
	m.position = at
	m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(m)

func _well(at: Vector3) -> void:
	for i in 12:
		var a := TAU * i / 12.0
		_box("blocks", Transform3D(Basis(Vector3.UP, -a), at + Vector3(cos(a), 0, sin(a)) * 0.95 + Vector3(0, 0.45, 0)), Vector3(0.3, 0.9, 0.56))
	_box("dark", Transform3D(Basis.IDENTITY, at + Vector3(0, 0.3, 0)), Vector3(1.5, 0.05, 1.5))
	var here := Transform3D(Basis(Vector3.UP, 0.35), at)
	for s: float in [-1.0, 1.0]:
		_beam(here, Vector3(s * 1.0, 0, 0), Vector3(s * 1.0, 2.2, 0), 0.15)
		_box("planks", _put(here, 0, 2.42, s * 0.42, Vector3(s * 0.62, 0, 0)), Vector3(2.7, 0.06, 1.05), 0)
	_beam(here, Vector3(-1.0, 1.7, 0), Vector3(1.0, 1.7, 0), 0.13)
	_box("beam", _put(here, 0.1, 1.25, 0), Vector3(0.025, 0.85, 0.025), 1)
	_prop("wooden_bucket_01", at + Vector3(0.05, 0.62, 0), 0.6)

func _stall(at: Vector3, turn: float) -> void:
	var here := Transform3D(Basis(Vector3.UP, turn), at)
	_box("planks", _put(here, 0, 0.86, 0), Vector3(2.5, 0.07, 0.95), 0)
	for x: float in [-1.15, 1.15]:
		for z: float in [-0.4, 0.4]:
			_beam(here, Vector3(x, 0, z), Vector3(x, 2.35 if z < 0 else 2.1, z), 0.09)
	_box("cloth", _put(here, 0, 2.24, 0.05, Vector3(0.22, 0, 0)), Vector3(2.9, 0.03, 1.5))
	_box("cloth", _put(here, 0, 1.98, 0.77), Vector3(2.9, 0.22, 0.02))
	for x: float in [-0.8, 0.1, 0.85]:
		_prop("wicker_basket_01", here * Vector3(x, 0.9, 0.05), x * 3.0, 0.8)

func _smithy(at: Vector3) -> void:
	var here := Transform3D(Basis(Vector3.UP, -0.55), at)
	for x: float in [-2.0, 2.0]:
		for z: float in [-1.6, 1.6]:
			_beam(here, Vector3(x, 0, z), Vector3(x, 2.9 if z < 0 else 2.5, z), 0.2)
	_box("planks", _put(here, 0, 2.8, 0, Vector3(0.12, 0, 0)), Vector3(4.8, 0.09, 4.2), 0)
	_box("blocks", _put(here, 0, 1.3, -1.7), Vector3(4.2, 2.6, 0.3))
	_box("blocks", _put(here, -0.9, 0.42, -1.0), Vector3(1.6, 0.84, 1.1))
	_box("glow", _put(here, -0.9, 0.86, -1.0), Vector3(0.8, 0.04, 0.5))
	for x: float in [-1.1, -0.9, -0.7]:
		_flame(here * Vector3(x, 1.02 + absf(x + 0.9) * -0.3, -0.95), 0.3)
	_light(here * Vector3(-0.9, 1.25, -0.7), 3.6, 8.0)
	_box("beam", _put(here, 0.2, 0.17, 0.45), Vector3(0.42, 0.34, 0.42), 1)	# the anvil
	_box("iron", _put(here, 0.2, 0.38, 0.45), Vector3(0.3, 0.08, 0.2))
	_box("iron", _put(here, 0.2, 0.46, 0.45), Vector3(0.16, 0.12, 0.12))
	_box("iron", _put(here, 0.22, 0.56, 0.45), Vector3(0.58, 0.1, 0.16))
	_box("glow", _put(here, 0.3, 0.62, 0.45), Vector3(0.34, 0.025, 0.04))
	_prop("wooden_bucket_01", here * Vector3(1.1, 0, -0.9), 0.3)
	_prop("wine_barrel_01", here * Vector3(1.6, 0, -1.1), 0.3)
