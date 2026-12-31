@tool
extends GLTFDocumentExtension
## Finishes a character while its .glb is read. The plugin registers it for the editor; a game that loads files itself calls
##   GLTFDocument.register_gltf_document_extension(load("res://addons/humanoid_maker/reader.gd").new())
const CLEAR := ["cornea", "tear", "glass"]

static func info_of(folder: String, file: String) -> String:
	var same := folder.path_join(file.get_basename() + ".humanoid.json")
	if FileAccess.file_exists(same):
		return same
	for f in DirAccess.get_files_at(folder):
		if f.ends_with(".humanoid.json") and FileAccess.get_file_as_string(folder.path_join(f)).contains('"file": "%s"' % file):
			return folder.path_join(f)
	return ""

func _import_post(state: GLTFState, root: Node) -> Error:
	var file := state.filename if state.filename.ends_with(".glb") else state.filename + ".glb"
	var path := info_of(state.base_path, file)
	if path == "":
		return OK
	var info: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(path))
	var tiers: Array = info["materials"].keys()
	tiers.sort()
	for f in info["files"]:	# the levels that are in this very file
		if f["file"] == file and f.get("tiers"):
			tiers = f["tiers"].map(func(t): return str(int(t)))
	if tiers == ["5"]:	# the low-poly figure has its own proportions
		info.merge(info.get("low_poly", {}), true)
	info["lods"] = info["lods"].filter(func(l): return str(int(l["tier"])) in tiers)
	var made := {}
	var faces := {}
	var skeleton: Skeleton3D
	for n: Node in _all(root):
		if n is Skeleton3D:
			skeleton = n
		if n is AnimationPlayer:	# glTF cannot say which clips repeat
			for c in info["animations"]["clips"]:
				if not n.has_animation(c["name"]):
					continue
				if c.get("loop", false):
					n.get_animation(c["name"]).loop_mode = Animation.LOOP_LINEAR
				faces[c["name"]] = _face(n.get_animation(c["name"]))
		if not n.has_method("get_mesh") or n.get_mesh() == null:
			continue
		var level := 0
		var at := String(n.name).find("_LOD")
		if at >= 0:
			level = int(String(n.name).substr(at + 4, 1))
		var tier: String = tiers[mini(level, tiers.size() - 1)]
		var mesh: Object = n.get_mesh()
		for s in mesh.get_surface_count():
			var m: Material = mesh.get_surface_material(s) if mesh is ImporterMesh else mesh.surface_get_material(s)
			if m == null:
				continue
			var key := tier + m.resource_name
			if not made.has(key):
				var bare := m.resource_name.trim_prefix("t%s_" % tier)
				var look: Dictionary = info["materials"][tier].get(bare, info["materials"][tier].get(bare.get_slice("_LOD", 0), {}))
				made[key] = _look(m, look, info.get("textures", {}).get(tier, {}), state.base_path, tier)
			if made[key] != m:
				if mesh is ImporterMesh:
					mesh.set_surface_material(s, made[key])
				else:
					mesh.surface_set_material(s, made[key])
	if skeleton:
		var h: Node = load("res://addons/humanoid_maker/humanoid.gd").new()
		h.name = "Humanoid"
		h.info = {"expressions": info["expressions"], "twist_bones": info["twist_bones"]["bones"], "sockets": info["sockets"]["points"], "joints": _names(info), "height_cm": info["height_cm"], "body_shapes": info["body_shapes"]["shapes"], "folds": _folds(info), "lods": info["lods"], "clips": _clips(info, faces)}
		skeleton.add_child(h)
		h.owner = root
		_springs(skeleton, info, root)
	return OK

func _all(n: Node) -> Array:
	var out := [n]
	for c in n.get_children():
		out.append_array(_all(c))
	return out

func _names(info: Dictionary) -> Dictionary:
	var out := {}
	for j in info["skeleton"]["joints"]:
		out[j["ours"]] = j["name"]
	return out

## Takes the face out of a clip: every mesh with a face has a track for every shape, hundreds for one person.
## The node Humanoid plays them back once, together with mood, speech and blinking: {shape: 30 values a second}
func _face(a: Animation) -> Dictionary:
	var out := {}
	for i in range(a.get_track_count() - 1, -1, -1):
		if a.track_get_type(i) != Animation.TYPE_BLEND_SHAPE:
			continue
		var shape := String(a.track_get_path(i).get_concatenated_subnames())
		if not out.has(shape):
			var x := PackedFloat32Array()
			for f in int(ceilf(a.length * 30.0)) + 1:
				x.append(a.blend_shape_track_interpolate(i, minf(f / 30.0, a.length)))
			if Array(x).max() > 0.01:
				out[shape] = x
		a.remove_track(i)
	return out

func _clips(info: Dictionary, faces: Dictionary) -> Dictionary:
	var out := {}
	for c in info["animations"]["clips"]:
		out[c["name"]] = {"speed": c.get("speed", 0.0), "loop": c.get("loop", false), "seconds": c.get("seconds", 0.0), "events": c.get("events", {}), "moves": c.get("moves", []), "seat": c.get("seat", {}), "face": faces.get(c["name"], {})}
	return out

func _folds(info: Dictionary) -> Dictionary:
	for t in info["materials"].values():
		if t.has("skin_head") and t["skin_head"].get("hints", {}).has("wrinkle_drivers"):
			return t["skin_head"]["hints"]["wrinkle_drivers"]
	return {}

func _picture(folder: String, files: Dictionary, look: Dictionary, slot: String) -> Texture2D:
	var f = files.get(look.get("side", {}).get(slot, ""), null)
	if f == null or not FileAccess.file_exists(folder.path_join(f)):
		return null
	var im := Image.new()
	var bytes := FileAccess.get_file_as_bytes(folder.path_join(f))
	if (im.load_jpg_from_buffer(bytes) if f.ends_with(".jpg") else im.load_png_from_buffer(bytes)) != OK:
		return null
	im.generate_mipmaps(slot == "wrinkle_normal")
	if im.get_width() >= 1024 and Engine.is_editor_hint():
		im.compress(Image.COMPRESS_S3TC, Image.COMPRESS_SOURCE_GENERIC)
	return ImageTexture.create_from_image(im)

func _shader(b: BaseMaterial3D, file: String, more := {}) -> ShaderMaterial:
	var s := ShaderMaterial.new()
	s.resource_name = b.resource_name
	s.shader = load("res://addons/humanoid_maker/%s.gdshader" % file)
	var all := {} if file == "wet" else {"colour": b.albedo_texture, "tint": b.albedo_color, "relief": b.normal_texture, "orm": b.roughness_texture if b.roughness_texture else b.orm_texture}
	for k in all: s.set_shader_parameter(k, all[k])
	for k in more: s.set_shader_parameter(k, more[k])
	return s

func _cloth(b: BaseMaterial3D) -> Material:	# seen from both sides, see cloth_body.gdshaderinc
	if b.cull_mode != BaseMaterial3D.CULL_DISABLED or b.transparency != BaseMaterial3D.TRANSPARENCY_DISABLED or (b.clearcoat_enabled and b.clearcoat_texture):
		return b
	var coat: bool = b.clearcoat_enabled and b.clearcoat > 0.01
	var c := b.emission.srgb_to_linear() * (b.emission_energy_multiplier if b.emission_enabled else 0.0)
	var more := {"relief_strength": b.normal_scale if b.normal_texture else 0.0, "orm_strength": Vector3(1.0 if b.ao_enabled and b.ao_texture else 0.0, b.roughness, b.metallic), "gloss": b.metallic_specular,
		"glow": b.emission_texture, "glow_tint": Vector3(c.r, c.g, c.b), "place": Vector4(b.uv1_scale.x, b.uv1_scale.y, b.uv1_offset.x, b.uv1_offset.y)}
	if coat:
		more.merge({"coat": b.clearcoat, "coat_roughness": b.clearcoat_roughness})
	return _shader(b, "coat" if coat else "cloth", more)

func _look(m: Material, look: Dictionary, files: Dictionary, folder: String, tier: String) -> Material:
	var b := m as BaseMaterial3D
	if b == null or look.is_empty():
		return m
	var kind: String = look.get("kind", "")
	b.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	if look.has("draw_order"):
		b.render_priority = int(look["draw_order"])
	var scatter := _picture(folder, files, look, "scatter") if kind == "skin" else null
	if kind == "skin" and scatter == null:	# phones and crowds: Godot's own material is cheaper, and the shader would take white for the thinnest skin
		b.metallic_specular = .35
	elif kind == "person":	# tier 4: skin, eyes and clothes share one material
		b.metallic_specular = .38
		return _cloth(b)
	elif kind == "skin":
		var folds := _picture(folder, files, look, "wrinkle_normal")
		return _shader(b, "skin", {"scatter": scatter, "folds": folds != null, "fold_relief": folds, "fold_mask": _picture(folder, files, look, "wrinkle_mask"),
			"relief_strength": b.normal_scale * (1.4 if b.normal_texture and b.normal_texture.get_width() <= 2048 else 1.0)})	# a small picture has flat pores: without this the face looks like wax
	var near: bool = tier in ["1", "2", "3"]
	var strong: bool = ProjectSettings.get_setting("rendering/renderer/rendering_method", "forward_plus") != "gl_compatibility"	# phones and browsers: hair is drawn once
	var called := b.resource_name.get_slice("_LOD", 0)
	if called.ends_with("lashes"):	# thin and dark: any shine makes them grey
		b.cull_mode = BaseMaterial3D.CULL_DISABLED
		b.roughness = 1.0
		b.metallic_specular = .05
		b.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		return b
	var fur := kind == "feather" and (called.ends_with("_coat") or called.ends_with("_pile")) and b.normal_texture == null	# locks of fur on an animal or a collar are hair, feathers are not
	if near and strong and (kind == "hair_cards" or fur) and b.albedo_texture:
		var where := {"cut": 0.4} if called.trim_prefix("t%s_" % tier).begins_with("hair") else {"cut": 0.36, "atlas": false, "way": -1.0, "shade": 1.0}
		where["gloss"] = 2.3 * float(look.get("hints", {}).get("specular", 0.28))	# dry curls shine less than combed hair
		var soft := _shader(b, "hair_fine", where)
		soft.render_priority = b.render_priority if look.get("alpha_mode") == "BLEND" else 6
		if look.get("alpha_mode") == "BLEND":	# the cap on the scalp
			return soft
		var dense := _shader(b, "hair", where)	# drawn twice: the dense part with depth, then the fine ends softly over it
		dense.next_pass = soft
		return dense
	if near and kind == "eye" and b.roughness_texture:	# levels 1 and 2: a flat iris behind a clear dome
		var c := b.emission.srgb_to_linear() * (b.emission_energy_multiplier if b.emission_enabled else 0.0)
		return _shader(b, "eye", {"glow": b.emission_texture, "glow_tint": Vector3(c.r, c.g, c.b)})
	if near and kind in ["cornea", "tear"]:
		var wet := _shader(b, "wet", {"rough": maxf(b.roughness, 0.05 if kind == "cornea" else 0.1)})
		wet.render_priority = b.render_priority
		return wet
	if kind == "hair_cards":
		b.cull_mode = BaseMaterial3D.CULL_DISABLED
		b.metallic_specular = .13	# more, and wisps on the top of the head turn into white patches
		b.backlight_enabled = true
		b.backlight = Color(.12, .09, .07)
		b.diffuse_mode = BaseMaterial3D.DIFFUSE_LAMBERT_WRAP
		b.anisotropy_enabled = true
		b.anisotropy = -.6  # hairs run along v
		if look.get("alpha_mode") == "MASK":
			b.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
			b.alpha_scissor_threshold = look.get("cutoff", .38)
			b.alpha_antialiasing_mode = BaseMaterial3D.ALPHA_ANTIALIASING_ALPHA_TO_COVERAGE
			b.alpha_antialiasing_edge = .3
			if ProjectSettings.get_setting("rendering/renderer/rendering_method", "forward_plus") == "forward_plus":
				# drawn twice: the dense part with depth, then the fine ends softly over it. One hard pass leaves dark holes on the top of the head and flakes in a beard
				b.alpha_scissor_threshold = .5
				var fine: BaseMaterial3D = b.duplicate()
				fine.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				fine.depth_draw_mode = BaseMaterial3D.DEPTH_DRAW_DISABLED
				fine.render_priority = 6
				b.next_pass = fine
		else:
			b.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	elif kind == "eye" or kind == "flesh":
		if b.roughness_texture == null:
			b.roughness = maxf(b.roughness, .2)
		b.metallic_specular = .35
	elif kind in ["teeth", "gums", "tongue", "mouth"]:	# wet, but behind the lips: there is no sky to mirror in there
		b.metallic_specular = .25
		b.clearcoat *= .3
		b.clearcoat_roughness = maxf(b.clearcoat_roughness, .3)
		b.ao_light_affect = .6
	elif kind in CLEAR:
		b.albedo_color.a = .06 if kind != "glass" else look.get("alpha", .2)
		b.roughness = .05 if kind == "glass" else .16	# smoother than this, a lamp nearby glows on the eye like a torch
		b.metallic_specular = .5 if kind == "glass" else .3
	elif kind != "skin":
		return _cloth(b)
	return b

func _springs(sk: Skeleton3D, info: Dictionary, root: Node) -> void:
	if info["spring_chains"].is_empty() or not ClassDB.class_exists("SpringBoneSimulator3D"):
		return
	var sim: Node = ClassDB.instantiate("SpringBoneSimulator3D")
	sim.name = "Swing"
	sk.add_child(sim)
	sim.owner = root
	sim.set("setting_count", info["spring_chains"].size())
	var hang := []	# where the joints of the hair are at rest
	for i in info["spring_chains"].size():
		var c: Dictionary = info["spring_chains"][i]
		sim.call("set_root_bone_name", i, c["joints"][0])
		sim.call("set_end_bone_name", i, c["joints"][-1])
		sim.call("set_extend_end_bone", i, true)
		sim.call("set_end_bone_length", i, .05)
		sim.call("set_radius", i, c["radius"])
		sim.call("set_stiffness", i, c["stiffness"] * 4.0)
		sim.call("set_drag", i, c["drag"])
		sim.call("set_gravity", i, 0.0)	# the shape in the file is that of hanging hair: the node Humanoid keeps it hanging when the head is tilted
		for j in c["joints"].slice(1):
			hang.append([sk.get_bone_global_rest(sk.find_bone(j)).origin, c["radius"]])
	for s in info["body_shapes"]["shapes"]:
		var bone: String = s["bone"]
		if not (bone in ["Head", "Neck", "UpperChest", "Chest", "LeftUpperArm", "RightUpperArm"]):
			continue
		var k: Node3D = ClassDB.instantiate("SpringBoneCollisionCapsule3D")
		var a := Vector3(s["offset"][0], s["offset"][1], s["offset"][2])
		var b := Vector3(s["tail"][0], s["tail"][1], s["tail"][2])
		k.name = "Capsule" + bone
		k.set("bone_name", bone)
		var r: float = s["radius"]
		if bone in ["Neck", "UpperChest", "Chest"]:	# hair rests on the clothes, not on the skin: as thick as the locks at rest leave room for
			var at := sk.get_bone_global_rest(sk.find_bone(bone))
			var room := INF
			for h in hang:
				room = minf(room, h[0].distance_to(Geometry3D.get_closest_point_to_segment(h[0], at * a, at * b)) - h[1])
			r = clampf(room, r * .6, r + .07)
		k.set("radius", r)
		k.set("height", a.distance_to(b) + 2.0 * r)
		k.set("position_offset", (a + b) / 2.0)
		if a.distance_to(b) > 1e-4:
			k.set("rotation_offset", Quaternion(Vector3.UP, (b - a).normalized()))
		sim.add_child(k)
		k.owner = root
