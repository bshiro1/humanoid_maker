@tool
class_name Humanoid
extends SkeletonModifier3D
## The living part of a character. It sits under the Skeleton3D of every imported character.
##
## [codeblock]
## var h: Humanoid = $Mara.find_children("*", "Humanoid", true, false)[0]
## h.set_mood("happy", 0.8)            # names: h.moods()
## h.set_expression("jawOpen", 0.3)    # ARKit names, h.expressions() lists them
## h.look_at_target = $Player          # or h.look_at_point(position); null = straight ahead
## h.say("Hello, who are you?")        # lips without sound; gives back the seconds it takes
## h.speak(audio_stream, "Hello, who are you?")	# a voice; with its words the lips form them, without they follow the loudness
## h.play("walk"); position += basis.z * h.clip_speed("walk") * delta	# feet do not slide at this speed
## h.play("sword_slash"); await h.player().animation_finished; h.play("idle")	# the lunge takes the character along
## h.socket("grip_right").add_child(sword)
## [/codeblock]
## It works on top of any animation: Godot applies modifiers after the AnimationPlayer or AnimationTree.

const LETTERS := {"a": "aa", "e": "E", "i": "I", "y": "I", "o": "O", "u": "U", "w": "U", "p": "PP", "b": "PP", "m": "PP", "f": "FF", "v": "FF", "t": "DD", "d": "DD", "k": "kk", "g": "kk", "c": "kk", "q": "kk", "x": "kk", "j": "CH", "s": "SS", "z": "SS", "n": "nn", "l": "nn", "r": "RR"}
const PAIRS := {"th": "TH", "sh": "CH", "ch": "CH", "oo": "U", "ee": "I"}
## The last word of say() or speak() is over.
signal finished_speaking

const BOTH := ["browInnerUp", "mouthPucker", "mouthFunnel", "mouthShrugLower"]

@export var auto_blink := true
@export_range(2, 40) var blinks_per_minute := 15.0
@export var living_eyes := true
## Clips such as "talk_1" move the lips by themselves (speech without meaning). false: only say() and speak() do.
@export var clip_lips := true
## An action that ends somewhere else (a sword lunge, a roll, a fall) takes the whole character along, so nothing slips back when the next clip begins.
## For clips started with play() of this node. false: only the hips go there, the game moves the character by clip_moves().
@export var root_motion := true
## What these actions move: null = the character's own scene. With a CharacterBody3D around it put the body here.
@export var root_motion_node: Node3D
@export var mood := "": set = _mood_changed
@export_range(0, 1) var mood_strength := 1.0
@export var look_at_target: Node3D
## How much of the way to the target the head turns; the eyes do the rest. Below 0.7 people squint from the corners of their eyes.
@export_range(0, 1) var head_share := 0.82
@export_range(0, 80) var head_limit := 55.0
## Which level of a file with several is shown. -1: the one that fits the size of the person in the picture, for every lens. 0 holds the finest, for a cutscene; 1 is the next one.
@export_range(-1, 4) var level := -1: set = _level_changed
## Farther from the camera than this (metres, for a lens of 75 degrees) the face rests: nobody sees it, and a crowd costs less.
@export var face_distance := 25.0
@export_storage var info := {}

var _set := {}
var _mix := {}	# name of a mood or sound -> [shapes, strength now, goal, speed]
var _meshes: Array[MeshInstance3D] = []
var _where := {}
var _names: PackedStringArray
var _point = null
var _time := 0.0
var _last := -1
var _blink_at := 1.5
var _blink := -1.0
var _dart := Vector2.ZERO
var _dart_at := 0.0
var _yaw := 0.0
var _pitch := 0.0
var _script_left := []
var _left := 0.0
var _sound := "sil"
var _talking := false
var _shown := {}	# weights as the meshes have them now
var _fold := {}
var _clip := ""
var _clip_time := 0.0
var _clip_face := {}
var _yield := 1.0	# share of the mood while a clip shows a face of its own
var _bones := {}
var _twists := []
var _skin: Array[MeshInstance3D] = []
var _player: AnimationPlayer
var _voice: AudioStreamPlayer3D
var _loud := 0.05
var _ready_done := false
var _lods := []	# [mesh, its level]
var _lens := 0.0	# how much nearer the lens of the camera brings people than one with 75 degrees
var _swing: Node	# the springs of hair and tails
var _swing_roots := []	# the first bone of every lock on the head
var _fresh := 4	# frames in which the hair starts anew instead of swinging
var _was := Vector3.ZERO	# where the person stood in the last frame
var _ways := []	# the clips of play() that are fading out, last the one that plays: share in the picture, time, and how far its way has been gone

func _sk() -> Skeleton3D:	# also before the character is in the tree
	return get_parent() as Skeleton3D

func _prepare() -> void:
	if _ready_done or _sk() == null:
		return
	_ready_done = true
	for n in _sk().find_children("*", "MeshInstance3D", true, false):
		var m := n as MeshInstance3D
		if m.mesh == null or m.get_blend_shape_count() == 0:
			continue
		_meshes.append(m)
		if String(m.name).begins_with("body") or String(m.name).begins_with("head"):
			_skin.append(m)
		for i in m.get_blend_shape_count():
			var s := String(m.mesh.get_blend_shape_name(i))
			_where.get_or_add(s, []).append([m, i])
	for n in _sk().find_children("*_LOD*", "GeometryInstance3D", true, false):
		_lods.append([n, int(String(n.name).get_slice("_LOD", 1).left(1))])
	_levels(1.0)
	_names = PackedStringArray(_where.keys())
	_swing = _sk().get_node_or_null("Swing")
	if _swing:
		for i in int(_swing.get("setting_count")):
			var b := int(_swing.call("get_root_bone", i))
			if b >= 0 and _sk().get_bone_parent(b) == _sk().find_bone("Head"):	# not the tail of an animal
				_swing_roots.append(b)
	if mood != "":
		set_mood(mood, mood_strength, 0.0)

func _levels(lens: float) -> void:	# a level is used until the next one is good enough
	_lens = lens
	var lods: Array = info.get("lods", [])
	for x in _lods:
		x[0].visible = level < 0 or x[1] == mini(level, lods.size() - 1)
		x[0].visibility_range_begin = _distance(lods, x[1]) * lens if x[1] > 0 and level < 0 else 0.0
		x[0].visibility_range_end = _distance(lods, x[1] + 1) * lens if x[1] + 1 < lods.size() and level < 0 else 0.0

func _distance(lods: Array, l: int) -> float:	# for a camera with 75 degrees
	return info["height_cm"] / 100.0 / (2.0 * tan(deg_to_rad(37.5)) * lods[l]["screen_height"])

func _level_changed(l: int) -> void:
	level = l
	if _ready_done:
		_levels(maxf(_lens, 1.0))

func _camera() -> Camera3D:
	return get_viewport().get_camera_3d() if is_inside_tree() and not Engine.is_editor_hint() else null

func _look_through(c: Camera3D) -> void:	# the engine switches levels by distance alone: a face in a long lens would be a face of the background
	if c == null or c.projection == Camera3D.PROJECTION_ORTHOGONAL:
		return
	var lens := maxf(c.get_camera_projection().y.y * tan(deg_to_rad(37.5)), 0.1)
	if absf(lens / _lens - 1.0) > 0.03:
		_levels(lens)

func expressions() -> PackedStringArray:
	_prepare()
	return _names

func moods() -> PackedStringArray:
	return PackedStringArray(info.get("expressions", {}).get("moods", {}).keys())

func set_expression(shape: String, weight: float) -> bool:
	_prepare()
	_set[shape] = clampf(weight, 0.0, 1.0)
	return _where.has(shape)

## Blend to a mood within some seconds; "" is neutral.
func set_mood(name_: String, strength := 1.0, seconds := 0.35) -> bool:
	for k in _mix:
		if k.begins_with("mood:"):
			_mix[k][2] = 0.0
	var all: Dictionary = info.get("expressions", {}).get("moods", {})
	if not all.has(name_):
		return name_ in ["", "neutral"]
	var key := "mood:" + name_
	_mix[key] = [all[name_], _mix[key][1] if _mix.has(key) else 0.0, strength, 1.0 / maxf(seconds, 0.001)]
	return true

func _mood_changed(m: String) -> void:
	mood = m
	set_mood(m, mood_strength)

func set_viseme(name_: String, weight: float) -> void:
	for k in _mix:
		if k.begins_with("say:"):
			_mix[k][2] = 0.0
	var v = info.get("expressions", {}).get("visemes", {}).get("viseme_" + name_.trim_prefix("viseme_"))
	if v != null and weight > 0.0:
		var key := "say:" + name_
		_mix[key] = [v, _mix[key][1] if _mix.has(key) else 0.0, weight, 11.0]

func blink() -> void:
	if _blink < 0.0:
		_blink = 0.0

func look_at_point(p) -> void:	# Vector3 or null
	look_at_target = null
	_point = p

## Move the lips to English words without a sound. Gives back the seconds it takes; finished_speaking tells the end.
func say(text: String, letters_per_second := 14.0) -> float:
	_script_left = _spell(text, 1.0 / letters_per_second)
	_left = 0.0
	_talking = true
	return _script_left.reduce(func(sum: float, s: Array) -> float: return sum + s[1], 0.0)

func is_speaking() -> bool:
	return not _script_left.is_empty() or (_voice != null and _voice.playing)

func hush() -> void:
	if _voice:
		_voice.stop()
	if not _script_left.is_empty():
		_script_left = [["sil", 0.0]]
		_left = 0.0

func _spell(text: String, k: float) -> Array:	# [[mouth shape, seconds], ...]
	var out := []
	var t := text.to_lower()
	var i := 0
	while i < t.length():
		if PAIRS.has(t.substr(i, 2)):
			out.append([PAIRS[t.substr(i, 2)], k * 1.5])
			i += 1
		elif LETTERS.has(t[i]):
			out.append([LETTERS[t[i]], k * (1.35 if t[i] in "aeiouy" else 1.0)])
		elif t[i] in ".!?":
			out.append(["sil", 0.4])
		elif t[i] in ",;:":
			out.append(["sil", 0.18])
		else:
			out.append(["", k * 0.4])
		i += 1
	return out

## Play a voice at the mouth. With its words the lips form them, spread over the length of the voice; without words they open and close
## with its loudness. Every person has a sound bus of its own, so two can speak at once; it leads into the bus "Voice" when the game has one.
func speak(stream: AudioStream, text := "") -> void:
	if _voice == null:
		_voice = AudioStreamPlayer3D.new()
		socket("mouth").add_child(_voice)
		var bus := "Voice of %d" % get_instance_id()
		AudioServer.add_bus()
		AudioServer.set_bus_name(AudioServer.bus_count - 1, bus)
		AudioServer.set_bus_send(AudioServer.bus_count - 1, "Voice" if AudioServer.get_bus_index("Voice") >= 0 else "Master")
		_voice.bus = bus
		_voice.tree_exiting.connect(func() -> void: if AudioServer.get_bus_index(bus) >= 0: AudioServer.remove_bus(AudioServer.get_bus_index(bus)))
	_voice.stream = stream
	_voice.play()
	_script_left.clear()
	_talking = true
	if text != "":
		var needs := say(text)
		var takes := stream.get_length()
		if takes > 0.2:
			for s in _script_left:
				s[1] *= takes / needs

# ---- clips

## The AnimationPlayer that came with the character.
func player() -> AnimationPlayer:
	if _player == null:
		var n: Node = _sk()
		while n and _player == null:
			for c in n.find_children("*", "AnimationPlayer", false, false):
				_player = c
			n = n.get_parent() if n != owner else null
	return _player

## Blend to a clip of the file: "idle", "walk" ... False when it was not exported.
func play(clip: String, blend := 0.25, speed := 1.0) -> bool:
	var p := player()
	if p == null or not p.has_animation(clip):
		return false
	_set_out(p, clip, blend)
	if blend <= 0.0:
		_fresh = 2
	p.play(clip, blend, speed)
	return true

func _set_out(p: AnimationPlayer, clip: String, blend: float) -> void:	# the shares follow the blending of AnimationPlayer.play()
	if not _ways.is_empty():
		var old: Dictionary = _ways[-1]
		if old["clip"] == clip and p.is_playing() and p.assigned_animation == clip:
			return
		if blend > 0.0:
			old["fade"] = blend
			old["share"] = 1.0
			for i in _ways.size() - 1:
				old["share"] = maxf(old["share"] - _ways[i]["share"], 0.0)
		else:
			_ways.clear()
	var way := {"clip": clip, "share": 1.0, "fade": 0.0, "at": 0.0, "gone": 0.0, "track": -1}
	var goal := clip_moves(clip)
	var a := p.get_animation(clip)
	var hips := _sk().get_bone_name(_bone("hips"))
	for t in a.get_track_count() if goal != Vector3.ZERO else 0:
		if a.track_get_type(t) == Animation.TYPE_POSITION_3D and a.track_get_path(t).get_concatenated_subnames() == hips:
			way.merge({"track": t, "goal": goal, "from": a.position_track_interpolate(t, 0.0)}, true)
	_ways.append(way)

## The character goes the way of a lunge or a roll, the hips stay over it.
func _travel(dt: float) -> void:
	var p := player()
	if _ways.is_empty() or p == null or Engine.is_editor_hint():
		return
	if p.assigned_animation != _ways[-1]["clip"]:	# somebody else plays clips on this player
		_ways.clear()
		return
	var now: Dictionary = _ways[-1]
	now["share"] = 1.0	# AnimationPlayer mixes like this: what the fading clips leave over, then these counted down, all divided by the sum
	for i in _ways.size() - 1:
		now["share"] = maxf(now["share"] - _ways[i]["share"], 0.0)
	var sum: float = now["share"]
	for i in range(_ways.size() - 2, -1, -1):
		var old: Dictionary = _ways[i]
		old["at"] += p.speed_scale * dt
		old["share"] -= absf(p.speed_scale * dt) / old["fade"]
		if old["share"] <= 0.0:
			_ways.remove_at(i)
		else:
			sum += old["share"]
	if sum <= 0.0:
		now["share"] = 1.0
		sum = 1.0
	now["at"] = p.current_animation_position if p.is_playing() else p.get_animation(now["clip"]).length
	var back := Vector3.ZERO
	for way: Dictionary in _ways:
		if way["track"] < 0:
			continue
		var a := p.get_animation(way["clip"])
		var goal: Vector3 = way["goal"]
		var gone: float = (a.position_track_interpolate(way["track"], clampf(way["at"], 0.0, a.length)) - way["from"]).dot(goal) / goal.length_squared()
		if root_motion:
			var who: Node3D = root_motion_node if root_motion_node else (owner as Node3D if owner is Node3D else _sk().get_parent() as Node3D)
			who.position += who.basis * (goal * (gone - way["gone"]))
			back -= goal * gone * way["share"] / sum
		way["gone"] = gone
	if back != Vector3.ZERO:
		var hips := _bone("hips")
		_sk().set_bone_pose_position(hips, _sk().get_bone_pose_position(hips) + back)

func clips() -> PackedStringArray:
	return PackedStringArray(info.get("clips", {}).keys())

## Metres a second at which the feet of a loop do not slide; 0 for clips that stay in place.
func clip_speed(clip: String) -> float:
	return info.get("clips", {}).get(clip, {}).get("speed", 0.0)

## Where a single action ends, seen from where it began: metres, +x to the left of the character, +z ahead. Zero for loops and for actions on the spot.
func clip_moves(clip: String) -> Vector3:
	var m: Array = info.get("clips", {}).get(clip, {}).get("moves", [])
	return Vector3(m[0], 0.0, m[1]) if m.size() == 2 else Vector3.ZERO

## The seat a sitting clip needs: {"top": height of the bench, "centre": [x, z] from the character's place, "size": [wide, deep]}; empty for others.
func clip_seat(clip: String) -> Dictionary:
	return info.get("clips", {}).get(clip, {}).get("seat", {})

## Seconds at which something happens in a clip, for steps and blows: {"step_left": [0.1, 1.2], "hit": [...], ...}
func clip_events(clip: String) -> Dictionary:
	return info.get("clips", {}).get(clip, {}).get("events", {})

## A place on the body to hang things on: grip_right, head_top, holster_left ...
func socket(name_: String) -> Node3D:
	var sk := _sk()
	var have := sk.get_node_or_null("socket_" + name_)
	if have:
		return have.get_child(0)
	for p in info.get("sockets", []):
		if p["name"] == name_:
			var a := BoneAttachment3D.new()
			a.name = "socket_" + name_
			a.bone_name = p["bone"]
			sk.add_child(a)
			var o := Node3D.new()
			o.transform = Transform3D(Basis(Quaternion(p["rotation"][0], p["rotation"][1], p["rotation"][2], p["rotation"][3])), Vector3(p["position"][0], p["position"][1], p["position"][2]))
			a.add_child(o)
			return o
	return null

func _process_modification() -> void:	# time of the game, so slow motion, pauses and films written to disk are right
	var physics := _sk().modifier_callback_mode_process == Skeleton3D.MODIFIER_CALLBACK_MODE_PROCESS_PHYSICS
	var frame := Engine.get_physics_frames() if physics else Engine.get_process_frames()
	var dt := 0.0 if frame == _last else minf(get_physics_process_delta_time() if physics else get_process_delta_time(), 0.1)
	_last = frame
	_travel(dt)
	step(dt)
	if _swing:
		_hang()
		var here := _sk().global_position
		if _fresh > 0 or here.distance_squared_to(_was) > 1.0:	# just made, cut to another clip, or put somewhere else: the hair must not whip
			_swing.call("reset")
			_fresh = maxi(_fresh - 1, 0)
		_was = here

func _hang() -> void:	# springs know the shape in the file, and that is hair which hangs from an upright head: the locks are turned back by the tilt of the head and keep hanging. (Gravity would draw those on the chest into the clothes)
	if _swing_roots.is_empty():
		return
	var sk := _sk()
	var head := sk.get_bone_parent(_swing_roots[0])
	var world := sk.global_basis.orthonormalized()
	var down := (world * sk.get_bone_global_pose(head).basis * sk.get_bone_global_rest(head).basis.inverse() * Vector3.DOWN).normalized()
	var tilt := down.angle_to(Vector3.DOWN)
	if tilt < .005 or tilt > 1.4:	# somebody who lies has the hair along the body
		return
	var back := world.inverse() * Basis(down.cross(Vector3.DOWN).normalized(), tilt * (1.0 - smoothstep(.7, 1.4, tilt))) * world
	for b in _swing_roots:
		var g := sk.get_bone_global_pose(b)
		sk.set_bone_global_pose(b, Transform3D(back * g.basis, g.origin))

## The face that belongs to a clip: moving lips in "talk_1", pain in "death", a smile in "wave".
## In loops a mood of yours takes the place of the mood of the clip; a single action (a hit, a fall) shows its own face until it is over.
func _face_of_clip(dt: float, w: Dictionary, felt: float) -> void:
	var p := player()
	var single := false
	if p and p.is_playing():
		if p.current_animation != _clip:
			_clip = p.current_animation
			_clip_time = 0.0
		_clip_time += dt
		var about: Dictionary = info.get("clips", {}).get(_clip, {})
		var face: Dictionary = about.get("face", {})
		single = not about.get("loop", true) and (face.has("browDownLeft") or face.has("browInnerUp"))
		var k := clampf(_clip_time / 0.25, 0.0, 1.0)
		var at := p.current_animation_position * 30.0
		for n in _clip_face:
			if not face.has(n):
				_clip_face[n] *= 1.0 - k
		for n in face:
			var x: PackedFloat32Array = face[n]
			var i := mini(int(at), x.size() - 1)
			_clip_face[n] = lerpf(_clip_face.get(n, 0.0), lerpf(x[i], x[mini(i + 1, x.size() - 1)], at - floorf(at)), k)
	_yield = move_toward(_yield, 0.2 if single else 1.0, dt * 6.0)
	var lips := clip_lips and not is_speaking()
	var talks := _clip.contains("talk")
	for n: String in _clip_face:
		var mouth := n.begins_with("mouth") or n.begins_with("jaw") or n.begins_with("tongue")
		if (auto_blink and n.begins_with("eyeBlink")) or (mouth and not lips):
			continue
		var share := 1.0 if single or n.begins_with("eye") or (mouth and talks) else 1.0 - felt
		w[n] = w.get(n, 0.0) + _clip_face[n] * share

func _far() -> bool:
	var c := _camera()
	_look_through(c)
	return c != null and not is_speaking() and c.global_position.distance_to(global_position) > face_distance * _lens

## One step of the face. Tests can call it with their own time.
func step(dt: float) -> void:
	_prepare()
	if not _ready_done:
		return
	_time += dt
	if _far():
		_twist()
		return
	var w := _set.duplicate()
	_speech(dt)
	var felt := 0.0
	for k in _mix.keys():
		var m: Array = _mix[k]
		m[1] = move_toward(m[1], m[2], dt * m[3])
		if m[1] <= 0.0 and m[2] <= 0.0:
			_mix.erase(k)
			continue
		var s := smoothstep(0.0, 1.0, m[1])
		if k.begins_with("mood:"):
			felt = minf(felt + s, 1.0)
			s *= _yield
		for n in m[0]:
			w[n] = w.get(n, 0.0) + m[0][n] * s
	_face_of_clip(dt, w, felt)
	_look(dt, w)
	if auto_blink and _blink < 0.0 and _time > _blink_at:
		_blink = 0.0
		_blink_at = _time + 60.0 / blinks_per_minute * randf_range(0.4, 1.7)
	if _blink >= 0.0:
		_blink += dt
		var b := smoothstep(0.0, 1.0, _blink / 0.07 if _blink < 0.07 else 1.0 if _blink < 0.1 else 1.0 - (_blink - 0.1) / 0.15)
		if _blink > 0.25:
			_blink = -1.0
		for side in ["Left", "Right"]:
			w["eyeBlink" + side] = maxf(w.get("eyeBlink" + side, 0.0), b)
			for n in ["eyeWide", "eyeSquint", "eyeLookUp", "eyeLookDown"]:
				if w.has(n + side):
					w[n + side] *= 1.0 - b
	for n in _where:
		var v := clampf(w.get(n, 0.0), 0.0, 1.0)
		if absf(v - _shown.get(n, -1.0)) < 0.001:
			continue
		_shown[n] = v
		for at in _where[n]:
			at[0].set_blend_shape_value(at[1], v)
	_folds(w)
	_twist()

func _folds(w: Dictionary) -> void:
	var drivers: Dictionary = info.get("folds", {})
	if drivers.is_empty():
		return
	for side in ["Left", "Right"]:
		var v := Vector4.ZERO
		for c in 4:
			for n in drivers.get("rgba"[c], {}):
				v[c] += drivers["rgba"[c]][n] * clampf(w.get(n if n in BOTH else n + side, 0.0), 0.0, 1.0)
		v = v.clamp(Vector4.ZERO, Vector4.ONE)
		if v.is_equal_approx(_fold.get(side, -Vector4.ONE)):
			continue
		_fold[side] = v
		for m in _skin:
			m.set_instance_shader_parameter("fold_left" if side == "Left" else "fold_right", v)

func _bone(ours: String) -> int:
	if not _bones.has(ours):
		_bones[ours] = _sk().find_bone(info["joints"].get(ours, ours))
	return _bones[ours]

func _turn(bone: int, by: Basis) -> void:	# in the space of the skeleton
	var sk := _sk()
	var g := sk.get_bone_global_pose(bone)
	g.basis = by * g.basis
	sk.set_bone_global_pose(bone, g)

func _look(dt: float, w: Dictionary) -> void:
	var sk := _sk()
	var l := _bone("left_eye")
	var r := _bone("right_eye")
	var head := _bone("head")
	if l < 0 or r < 0 or head < 0:
		return
	var goal = sk.global_transform.affine_inverse() * (look_at_target.global_position if is_instance_valid(look_at_target) else _point) if is_instance_valid(look_at_target) or _point != null else null
	var frame := func() -> Array:
		var a := sk.get_bone_global_pose(l).origin
		var b := sk.get_bone_global_pose(r).origin
		var right := (b - a).normalized()
		var up := sk.get_bone_global_pose(head).basis.y
		up = (up - right * up.dot(right)).normalized()
		return [a, b, right, up, up.cross(right).normalized()]
	var f: Array = frame.call()
	var angles := func(from: Vector3, now_: Array) -> Vector2:	# a lambda keeps the frame it was born with, so the present one is handed over
		var d: Vector3 = (goal - from).normalized()
		return Vector2(atan2(d.dot(now_[2]), maxf(d.dot(now_[4]), 0.05)), asin(clampf(d.dot(now_[3]), -1.0, 1.0)))
	var a: Vector2 = angles.call((f[0] + f[1]) / 2.0, f) if goal != null else Vector2.ZERO
	var k := 1.0 - exp(-5.0 * dt)
	var limit := deg_to_rad(head_limit)
	_yaw = lerpf(_yaw, clampf(a.x * head_share, -limit, limit), k)
	_pitch = lerpf(_pitch, clampf(a.y * head_share, -limit * 0.6, limit * 0.6), k)
	if absf(_yaw) + absf(_pitch) > 0.001:
		for part in [["neck", 0.4], ["head", 0.6]]:
			var b := _bone(part[0])
			if b >= 0:
				_turn(b, Basis(Vector3.UP, -_yaw * part[1]) * Basis(f[2], _pitch * part[1]))
		f = frame.call()
	if living_eyes and _time > _dart_at:
		_dart_at = _time + randf_range(0.4, 2.4)
		_dart = Vector2(randf() - 0.5, randf() - 0.5) * (0.02 if goal != null else 0.05)
	for e in [[l, f[0], "Left"], [r, f[1], "Right"]]:
		var x: Vector2 = (angles.call(e[1], f) if goal != null else Vector2.ZERO) + (_dart if living_eyes else Vector2.ZERO)
		x = x.clamp(Vector2(-0.6, -0.48), Vector2(0.6, 0.4))
		_turn(e[0], Basis(f[3], -x.x) * Basis(f[2], x.y))
		var h: String = ("eyeLookIn" if (x.x > 0.0) == (e[2] == "Left") else "eyeLookOut") + e[2]
		var v: String = ("eyeLookUp" if x.y > 0.0 else "eyeLookDown") + e[2]
		w[h] = w.get(h, 0.0) + absf(x.x) / 0.61
		w[v] = w.get(v, 0.0) + absf(x.y) / 0.44

func _twist() -> void:
	var sk := _sk()
	if _twists.is_empty():
		for t in info.get("twist_bones", []):
			var b := sk.find_bone(t["bone"])
			var s := sk.find_bone(t["source"])
			if b >= 0 and s >= 0:
				_twists.append([b, s, sk.get_bone_rest(b).basis.get_rotation_quaternion(), sk.get_bone_rest(s).basis.get_rotation_quaternion().inverse(), t.get("about", "own") == "parent", t["share"]])
	for t: Array in _twists:
		var now_ := sk.get_bone_pose_rotation(t[1])
		var q: Quaternion = now_ * t[3] if t[4] else t[3] * now_
		if q.w < 0.0:
			q = -q
		sk.set_bone_pose_rotation(t[0], t[2] * Quaternion(Vector3.UP, 2.0 * atan2(q.y, q.w) * t[5]))

func _speech(dt: float) -> void:
	var open := 1.0
	if _voice and _voice.playing:
		var bus := AudioServer.get_bus_index(_voice.bus)
		var e := db_to_linear(maxf(AudioServer.get_bus_peak_volume_left_db(bus, 0), AudioServer.get_bus_peak_volume_right_db(bus, 0)))
		_loud = maxf(maxf(_loud * exp(-dt * 0.4), e), 0.02)
		open = clampf(e / _loud * 1.3, 0.0, 1.0)
	if not _script_left.is_empty():
		_left -= dt
		while _left <= 0.0 and not _script_left.is_empty():
			var s: Array = _script_left.pop_front()
			if s[0] != "":
				_sound = s[0]
			_left += s[1]
		set_viseme(_sound, 0.8 * lerpf(0.35, 1.0, open) if _sound != "sil" else 0.0)
	elif _voice and _voice.playing:
		var turn: String = ["aa", "E", "O", "I", "aa", "U"][int(_time * 7.0) % 6]
		set_viseme("sil" if open < 0.12 else turn, maxf(open, 0.05))
	if _talking and not is_speaking():
		_talking = false
		_loud = 0.05
		set_viseme("sil", 0.0)
		finished_speaking.emit()
