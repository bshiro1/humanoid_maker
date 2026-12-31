extends Node3D
## The game side: people made with Humanoid Maker (res://people) stand, talk and walk on the square, the camera visits them.
##   godot --headless --path . --import          once, about a minute
##   godot --path .                              the evening on the square; keys 1 to 7 change the camera, 7 lets Runa speak
##   godot --path . -- shots wide,close OUT      writes those pictures into the folder OUT and quits
## Every .glb in res://people is a finished character: an AnimationPlayer with its clips and a node "Humanoid" for face, voice and hands.

const LINE := "Good evening. Has anybody seen a wounded rider come through here?"

var people := {}	# name -> Person
var shots := {	# camera place, what it looks at, degrees of the lens
	"wide": [Vector3(3.1, 1.6, 8.3), Vector3(-0.75, 1.35, -2.0), 40.0],
	"middle": [Vector3(-2.5, 1.55, 2.9), Vector3(-4.75, 1.15, 0.2), 45.0],
	"walkers": [Vector3(1.6, 1.3, 3.4), Vector3(-0.4, 1.0, -1.2), 45.0],
	"guard": [Vector3(3.35, 1.55, 1.7), Vector3(2.45, 1.05, -1.5), 42.0],
	"smith": [Vector3(5.1, 1.45, -1.9), Vector3(6.35, 0.85, -4.6), 45.0],
	"crowd": [Vector3(1.9, 1.75, -0.4), Vector3(-1.4, 1.05, -6.2), 50.0],
	"close": [Vector3(1.40, 1.62, 4.93), Vector3(1.02, 1.59, 4.2), 27.0],
}
var _camera: Camera3D

class Person:
	var body: Node3D
	var face: Humanoid
	var way: Array = []	# points to walk along, over and over
	var next := 0
	var gait := "walk"
	var pace := 0.0
	func walk(dt: float) -> void:
		var to: Vector3 = way[next] - body.position
		to.y = 0.0
		if to.length() < 0.25:
			next = (next + 1) % way.size()
			return
		body.rotation.y = lerp_angle(body.rotation.y, atan2(to.x, to.z), 1.0 - exp(-4.0 * dt))
		body.position += body.basis.z * pace * dt	# characters look to +z

func _ready() -> void:
	seed(7)
	_camera = $Camera
	_camera.position = shots["wide"][0]
	_camera.look_at(shots["wide"][1])
	_camera.fov = shots["wide"][2]
	_camera.near = 0.03
	var runa := enter("Runa", Vector3(1.0, 0, 4.2), 34, "idle_woman", "worried")
	if runa:	# she talks to somebody who stands beside the camera
		runa.face.set_mood("worried", 0.45)
		var listener := Marker3D.new()
		add_child(listener)
		listener.position = Vector3(1.85, 1.66, 5.3)
		runa.face.look_at_target = listener
	enter("Old_Marten", Vector3(-5.3, 0, 0.5), 80, "talk_1", "friendly")
	enter("Ilsabet", Vector3(-4.15, 0, 0.35), -65, "idle_woman", "content")
	enter("Tom_Reed", Vector3(4.5, 0, -0.4), -90, "walk", "happy", [Vector3(-2.9, 0, -1.0), Vector3(-2.7, 0, -0.2), Vector3(3.9, 0, 0.5), Vector3(4.2, 0, -0.5)])
	enter("Sergeant_Harrow", Vector3(2.5, 0, -1.5), 12, "idle", "stern")
	var smith := enter("Borin_Ashhand", Vector3(6.42, 0, -4.78), -31, "hammer", "focused")
	if smith:	# a tool of the game in the hand of a character: +y runs along the handle toward the thumb, +z is where it strikes
		var hammer: Node3D = load("res://assets/props/cross_pein_hammer/cross_pein_hammer.gltf").instantiate()
		hammer.position.y = 0.09
		hammer.rotation.y = PI / 2
		hammer.scale = Vector3.ONE * 1.5
		smith.face.socket("grip_right").add_child(hammer)
	# ten more in the background, tier 4: three pairs who talk, four who are on their way
	enter("Ines_Ivanov", Vector3(-1.0, 0, -3.3), 105, "talk_1", "happy")
	enter("Greta_Lindqvist", Vector3(0.1, 0, -3.6), -75, "listen", "content")
	enter("Carl_Eriksen", Vector3(2.9, 0, -6.6), 112, "talk_1", "friendly")
	enter("Marek_Weber", Vector3(3.9, 0, -7.0), -68, "talk_3", "suspicious")
	enter("Vera_Quinn", Vector3(-7.4, 0, -6.2), 131, "talk_3", "worried")
	enter("Ivan_Brandt", Vector3(-6.6, 0, -6.9), -49, "listen", "stern")
	enter("Vera_Carver", Vector3(-6.7, 0, -1.7), 43, "listen", "friendly")
	enter("Pavel_Garner", Vector3(-7.6, 0, -1.0), 150, "walk", "tired", [Vector3(-3.6, 0, -9.4), Vector3(0.2, 0, -9.0), Vector3(-4.6, 0, -8.1), Vector3(-7.4, 0, -2.6)])
	enter("Alma_Olsen", Vector3(1.6, 0, -1.8), 180, "walk_woman", "content", [Vector3(1.5, 0, -8.4), Vector3(-0.2, 0, -10.4), Vector3(0.9, 0, -2.0)])
	enter("Carl_Varga", Vector3(6.4, 0, 2.4), -90, "walk", "thoughtful", [Vector3(2.2, 0, 1.9), Vector3(-1.6, 0, 2.7), Vector3(-6.6, 0, 3.6), Vector3(-1.6, 0, 2.4), Vector3(8.2, 0, 2.6)])
	watch("Ines_Ivanov", "Greta_Lindqvist")
	watch("Greta_Lindqvist", "Ines_Ivanov")
	watch("Sergeant_Harrow", "Runa")
	watch("Old_Marten", "Ilsabet")
	watch("Ilsabet", "Old_Marten")
	if not "shots" in OS.get_cmdline_user_args():
		var hint := Label.new()
		hint.text = "1 to 7: camera     7: Runa speaks"
		hint.position = Vector2(16, 12)
		add_child(hint)
		get_tree().create_timer(8.0).timeout.connect(hint.queue_free)

func watch(who: String, whom: String) -> void:	# eyes and head follow somebody
	if people.has(who) and people.has(whom):
		people[who].face.look_at_target = people[whom].face.socket("eyes")

## Puts a character on the square. With a way it walks along it, at the speed at which its feet do not slide.
func enter(who: String, at: Vector3, degrees: float, clip: String, mood := "", way := []) -> Person:
	var file := "res://people/%s/%s.glb" % [who, who]
	if not ResourceLoader.exists(file):
		push_warning("There is no " + file)
		return null
	var p := Person.new()
	p.body = load(file).instantiate()
	p.body.position = at
	p.body.rotation_degrees.y = degrees
	$People.add_child(p.body)
	p.face = p.body.find_children("*", "Humanoid", true, false)[0]
	p.face.play(clip, 0.0)
	p.face.player().seek(randf() * 3.0)	# nobody moves in step with the others
	p.face.set_mood(mood)
	p.way = way
	p.gait = clip
	p.pace = p.face.clip_speed(clip)
	people[who] = p
	return p

func _process(dt: float) -> void:
	for p: Person in people.values():
		if not p.way.is_empty():
			p.walk(dt)

func look(shot: String) -> void:
	if shot.begins_with("@"):	# "@Tom_Reed": his face from close by
		var eyes: Node3D = people[shot.substr(1)].face.socket("eyes")
		var side: Vector3 = people[shot.substr(1)].body.global_basis * Vector3(0.28, 0.02, 0.62)
		_camera.position = eyes.global_position + side
		_camera.look_at(eyes.global_position + Vector3(0, -0.045, 0))
		_camera.fov = 32.0
		return
	_camera.position = shots[shot][0]
	_camera.look_at(shots[shot][1])
	_camera.fov = shots[shot][2]
	var lens := CameraAttributesPractical.new()
	if shot == "close":	# a long lens: the village behind her gets soft
		lens.dof_blur_far_enabled = true
		lens.dof_blur_far_distance = 1.6
		lens.dof_blur_far_transition = 2.5
		lens.dof_blur_amount = 0.08
	_camera.attributes = lens

func _unhandled_key_input(e: InputEvent) -> void:
	var k: int = e.keycode - KEY_1 if e.is_pressed() else -1
	if k >= 0 and k < shots.size():
		look(shots.keys()[k])
		if shots.keys()[k] == "close" and people.has("Runa"):
			people["Runa"].face.say(LINE)

# ---- pictures on disk

func _enter_tree() -> void:
	var a := OS.get_cmdline_user_args()
	if a.size() >= 3 and a[0] == "shots":
		_shoot.call_deferred(a[1].split(","), a[2])

func _shoot(names: PackedStringArray, out: String) -> void:
	await _wait(3.0)
	print("people: ", people.keys())
	for n in names:
		var what := n.get_slice(":", 0)	# "close:6" = six pictures, one every 0.2 seconds
		look(what)
		if what == "close":
			people["Runa"].face.say(LINE)
		await _wait(0.7)
		for i in maxi(1, n.get_slice(":", 1).to_int()):
			if what.begins_with("@"):
				look(what)	# he may be walking
			await RenderingServer.frame_post_draw
			await RenderingServer.frame_post_draw
			get_viewport().get_texture().get_image().save_png("%s/%s%s.png" % [out, what.trim_prefix("@"), "_%d" % i if ":" in n else ""])
			await _wait(0.2)
	print("frames a second: ", Engine.get_frames_per_second(), "  draw calls: ", RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME))
	get_tree().quit()

func _wait(seconds: float) -> void:
	await get_tree().create_timer(seconds).timeout
