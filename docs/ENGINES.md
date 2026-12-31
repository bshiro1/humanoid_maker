# Into the game engine

`./humanoid.bat export WHO --engine ENGINE --tiers 2 3 4 --animations idle walk talk_1 -o FOLDER` (MCP: `export_humanoid`) writes everything an engine needs. Give every person a folder of its own inside the project (MCP: `"name": "Anna, Ben"` writes several and makes the folders). Beside the model lies `<name>.humanoid.json`: bones, expressions,
moods, speech sounds, sockets, capsules, hair chains, materials and pictures. Every package here reads that file. Tiers 1 and 2 take minutes and hold up the pictures behind them: export them last, in a call of their own.

**Draw calls.** At tier 3 a dressed person is 7 to 9 surfaces (skin of the body, of the head, face, eyes, clothes, hair, with sheer or cut-out cloth one more each), at tier 4 three (body, head, hair), at tier 5 one: the clothes share one mesh and one picture, and `parts` in the `.humanoid.json` tells where on it each garment lies.
`--opt merge=none` (MCP: `"options": {"merge": "none"}`) keeps every garment a mesh of its own, 20 to 28 surfaces, for a game that takes a hat or a jacket off. Tiers 1 and 2 keep a material for every garment, about 20 surfaces. `--opt morphs=false` brings tier 4 to two surfaces: a crowd without faces.

**A sentence without a package that speaks** (Unreal, Blender, any other): `--opt "says=Halt! | Who goes there?"` puts the clips `say_1` and `say_2` into the file, with lips, eyes, head and hands. To drive the lips yourself, the 15 mouth shapes (names of Oculus) stand in the `.humanoid.json` under `expressions` > `visemes` as weights of the blend shapes:
`"viseme_aa": {"jawOpen": 0.6, "mouthLowerDownLeft": 0.3, "mouthLowerDownRight": 0.3, "mouthUpperUpLeft": 0.2, "mouthUpperUpRight": 0.2}`. Moods stand beside them under `moods` in the same way.

| engine | what is here | state on 24 December 2026 |
|---|---|---|
| Unity | package `engines/unity/com.humanoidmaker.importer` | run in Unity 6000.5.8 with URP 17.5 (pictures and clips checked); the Built-in pipeline was run with the version before. Since then the clothes of tiers 3 and 4 are joined to one mesh and the importer knows their pictures: it compiles against 6000.5.8, but was **not run again** in the editor with such files (`--opt merge=none` writes them as they were). The same holds for the new skin, eyes and hair for close-ups (see below): every pass compiles with the shader sources of 6000.5.8 (`python tests/check_unity_shaders.py`) and the same code was drawn in a small Direct3D 11 test bench, where it looks like the pictures from Godot; **not yet seen in the editor**. HDRP: written, **not run** |
| Godot 4 | addon `engines/godot/addons/humanoid_maker` | a village with 16 people runs in Godot 4.8 (Forward+): pictures, clips, speech, gaze and the change of levels checked; six very different people (gown with long hair, overcoat and hat, armour with cape, robe and staff, wolf man, robot) at tiers 2 to 5 beside our own pictures. Mobile and Compatibility: one face each, all shaders run, Compatibility is a little darker with a warmer rim on the hair |
| Web | `engines/web`: three.js module and page, Babylon page | a small game with six people runs in Edge (three.js r188, tiers 3 and 4 in one file: clips, lunges, sitting, speech, gaze, change of levels); one person in Babylon 9.40 (picture, face, clip). Tier 2 was run only before the files for the web were packed; Firefox, Safari and a real phone were not tried |
| Blender, VRM, Apple | nothing to install | .fbx and .glb of one person opened in Blender 5.1: same size, bones, triangles, materials and clips; .blend with clips written at tiers 4 and 5; .usdz and .obj of one person opened again in Blender: same size, bones, shapes, frames and picture, **not opened** on an Apple device; .vrm compared with the rules of VRM 1.0, **not opened** in a VRM program |
| Unreal 5 | `engines/unreal/humanoid_maker_import.py` | **not tested**, there was no Unreal here |
| Roblox | `engines/roblox/HumanoidMaker.luau` | **not tested** in Studio |

## Sizes, measured on dressed people (tier 2 and 5: afro and kimono, beard and suit, elf ranger with cape, girl in a hoodie; tiers 3 and 4: five villagers and a trapper in furs, clothes joined)
| tier | triangles | one .glb | pictures | video memory at 1 byte a pixel (BC7), with mipmaps | the robot |
|---|---|---|---|---|---|
| 2 realistic | 144,000 - 202,000 | up to 88 MB | 40 - 49 | 250 - 300 MB | 115,000, 27 MB, 55 MB of video memory |
| 3 semi-realistic | 38,000 - 55,000 | 16 - 22 MB | 20 - 24 | 64 - 74 MB | 20,000, 6 MB, 11 MB |
| 4 medium | 10,000 - 19,500 | 4.9 - 6.7 MB | 6 - 7 | 21 MB, with `max_texture=1024` 5 MB | 11,000, 2.6 MB, 2.4 MB |
| 5 low poly | 1,700 - 1,900 | 0.5 MB | 1 | 0.35 MB | - |

Time from the words to the files, three threads, clips idle and walk: tiers 2, 3 and 4 together 105 - 155 seconds, tier 4 alone 25, tiers 4 and 5 35, a tier 1 .blend 120 (240 MB, and 320 MB of pictures beside it).

One tier at a time, measured on 24 December while other programs kept the computer busy: a woman with shoulder-length hair, denim jacket, jeans and sneakers, three threads, `--engine godot`, clips idle and walk. Making her from words takes 0.4 seconds (2.5 the first time).

| tier | first two pictures | export | one .glb | other files beside it | triangles |
|---|---|---|---|---|---|
| 1 film | 50 s | 90 s | 90 MB | 11.5 MB | 329,000 |
| 2 realistic | 45 s | 86 s | 71 MB | 11.6 MB | 153,000 |
| 3 semi-realistic | 40 s | 96 s | 18.9 MB | 3 MB | 44,400 |
| 4 medium | 52 s | 33 s | 5.6 MB | 0.1 MB | 13,700 |
| 5 low poly | 6 s | 33 s | 0.5 MB | 0.1 MB | 1,960 |

An elf in leather armour and cape is above the budgets that the export checks (175,000 / 52,000 / 18,500 triangles); the answer says so in `warnings`, the files are fine.

**For the web** (`--engine three` or `babylon`; the people of examples/web_village): tiers 3 and 4 in one file with 2 to 15 clips, `--opt max_texture=1024 --opt face_texture=2048 --opt quality=86`: a .glb of 6 to 7 MB and 1.1 to 2.1 MB of pictures beside it; before the files were packed 15 to 17 MB. **For a phone** tier 4 alone, `--opt max_texture=512`, clips idle and walk: 1.0 MB, 12,300 triangles, 3 surfaces.

**A face looks like wax** when its pictures are too small: pores are finer than one point of a picture of 1024. For everybody the camera comes near to, keep the skin of the head large and the rest small: `--opt max_texture=1024 --opt face_texture=4096` (tier 2; tier 3 paints 2048).

Less: `--opt max_texture=1024 --opt face_texture=2048 --opt texture_format=jpeg --opt quality=88` makes a tier 3 person of 20 MB one of 10 to 12 MB, `--opt texture_format=jpeg --opt quality=82` a tier 4 person of 6 MB one of 3 to 4 MB, `--opt wrinkle_maps=false` leaves out the pictures beside the model. Heavy pieces at tier 2 are the heart necklace (65,000 triangles), gladiator sandals (53,000) and the tie (40,000). The three.js page draws a person in 28 calls at tier 3 and in 13 at tier 4, the shadows of three lamps included.

## Unity (2022.3 or newer; tested in 6000.5)
1. Package Manager > + > Install package from disk > `engines/unity/com.humanoidmaker.importer/package.json`.
2. Window > Humanoid Maker: words, JSON or a ready-made person, then "Create and import". Or export with `--engine unity` into a folder below Assets. A prefab `<name>.prefab` appears.
3. From code or an AI in the editor: `GameObject p = HumanoidMaker.Create("a tired fisherman, 60, grey beard", "Assets/People/Fisherman");`
   From outside: `Unity -batchmode -quit -projectPath P -executeMethod HumanoidMaker.CreateFromCommandLine -hmSpec "..." -hmFolder Assets/Mara`

The prefab has a Humanoid avatar (every humanoid clip fits), a LODGroup, `Humanoid` and, for long hair, `SpringBones`:
```csharp
var h = GetComponent<HumanoidTools.Humanoid>();
h.SetMood("happy", .8f); h.SetExpression("jawOpen", .3f); h.LookAt(player); h.Say("Hello!"); h.Speak(clip);
h.GetSocket("grip_right"); h.SetTier(0); h.StartRagdoll();
```
* Two or three tiers in one file make the LODGroup; `h.SetTier(0)` holds the finest for a close-up. A person of tier 4 is one mesh for the body and one for the head, so a crowd stays cheap.
* Turn on 4x MSAA in the URP asset: hair edges use it. Without it they are hard but correct. Soft shadows and a shadow distance of about 10 m suit close-ups.
* Skin scatters light by curvature and thickness, ears glow against the light, folds of forehead, brows, eyes and mouth follow the blend shapes. Values: material > Softness, Ears against the light, Shine.
* **Faces right in front of the camera** (tiers 1 to 3, URP and Built-in). Skin: light that has travelled under it sees no pores, only the shine does. Eyes (tiers 1 and 2, shader `Humanoid Maker/Eye`): the iris lies behind a clear dome that bends the
  view and brightens the side away from the lamp; the front of the eye adds only what it mirrors (material > Size of a lamp in the eye, Sky hidden by the upper lid). Hair: pale shine, second shine in its own colour, glow with the lamp behind, and fine
  streaks; a lock mesh carries a second material `<name>_fine` that lays the soft ends over the dense part. Take that material off a renderer if every draw call counts.
* Clips in the file loop where they should, stay in place, and stand as states in `<name>.controller`, which the prefab already uses: `GetComponent<Animator>().CrossFade("walk", .2f)`. Your own controller of that name is never overwritten.
* A clip brings its own face: moving lips in the talk clips, pain in a hit. A mood of yours takes the place of its mood, `Say` and `Speak` take its lips, `h.clipLips = false` keeps its mouth shut. (New on 24 December: compiled against 6000.5.8, not yet seen in the editor. Before, a mood faded away as soon as a clip with a face played.)
* Names of moods: `h.Moods`, blend shapes: `h.Expressions` (ARKit, so face tracking works directly).
* Built-in pipeline: the same shaders; use linear colour space, 4x anti-aliasing and a tone mapper.
* HDRP (not run yet): Lit with a diffusion profile that is added to the default volume. If the skin is green, add `SkinProfile` to the Diffusion Profile List by hand.

## Godot 4.4 or newer (tested in 4.8)
1. Copy `engines/godot/addons/humanoid_maker` into `addons/` of the project and enable it: Project Settings > Plugins, or without the editor in `project.godot`:
   `[editor_plugins]` and below it `enabled=PackedStringArray("res://addons/humanoid_maker/plugin.cfg")`.
2. `./humanoid.bat export Mara --engine godot --animations idle walk talk_1 -o C:/MyGame/people/Mara`: one folder for each person, because Godot unpacks 6 to 50 pictures beside the .glb.
3. Let Godot import: open the editor, or `godot --headless --path C:/MyGame --import`. The .glb is now a finished scene with skin, hair, eyes, levels of detail, an AnimationPlayer and a node `Humanoid`:
```gdscript
extends Node3D
var mara: Node3D
var h: Humanoid

func _ready() -> void:
	mara = load("res://people/Mara/Mara.glb").instantiate()
	add_child(mara)
	h = mara.find_children("*", "Humanoid", true, false)[0]
	h.play("walk")                                       # blends to a clip; h.clips() lists those in the file
	h.play("sword_slash"); await h.player().animation_finished; h.play("idle")	# a lunge or a roll takes the character along
	h.set_mood("happy", .8)                              # h.moods(): 62 moods and mouth shapes; "" is neutral
	h.look_at_target = $Player                           # eyes and head follow; null = straight ahead
	h.socket("grip_right").add_child(sword)              # grip_left, back, belt_front, head_top, mouth ... 32 places

func _process(dt: float) -> void:
	mara.position += mara.basis.z * h.clip_speed("walk") * dt	# people look to +z; at this speed no foot slides

func greet() -> void:
	h.say("Good evening!")                               # lips without sound, gives back the seconds
	h.speak(load("res://voice/evening.ogg"), "Good evening!")   # or a voice with its words; without the words the lips follow its loudness
	await h.finished_speaking
```
**A whole scene to copy from: [examples/godot_village](../examples/godot_village)** (144 MB, surroundings CC0, see its CREDITS.md). A square at dusk: a hero of tier 2 who speaks into the camera, five people of tier 3 (two who chat, a farm boy who walks, a guard, a dwarf at his anvil with a hammer in the hand), ten people of tier 4 in the background; 370 to 1050 draw calls with shadows, 135 to 190 frames a second at 1280 x 720 on an RTX 5080 (80 to 100 while other programs kept the computer busy). Import it once with `godot --headless --path examples/godot_village --import` (one to two minutes, Godot then keeps 0.6 GB more: the folder `.godot` and the pictures it unpacks beside the people), start it with `godot --path examples/godot_village`; keys 1 to 7 are the cameras, with 7 she speaks. `village.gd` (170 lines) shows how people enter, walk without sliding feet, look at each other, hold a tool and speak; `square.gd` the light for skin and eyes. The people as text are in `cast/characters`: with `HM_HOME` set to `examples/godot_village/cast` they can be changed and exported again (`--tiers 3 --opt max_texture=1024 --opt texture_format=jpeg --opt quality=85`; tier 2: 2048, tier 4: 512).
* Speech needs no clip in the file and works on top of every clip. English is read best. Each speaker has a sound bus of its own, so several can talk at once; they lead into the bus `Voice` when the game has one.
* A clip brings its own face: moving lips in the talk clips, pain in a hit or a fall. Your mood takes the place of the mood of a loop, `say` and `speak` take the lips, a single action shows its own face until it is over. `h.clip_lips = false` keeps the mouth of the talk clips shut.
* Sockets: in a hand +y runs along the handle toward the thumb and +z is where the tool strikes; on the body +z points away from it and +y up.
* Eyes, metal and wet things mirror what is around them: put a `ReflectionProbe` around a place with houses, otherwise they mirror the sky through the walls.
* A crowd: tier 4 for people farther than about 8 m, `h.face_distance` (25 m) is where faces go to rest. Start every clip at another moment: `h.player().seek(randf() * 3)`.
* With a CharacterBody3D around the character: `h.root_motion_node = body`, or `h.root_motion = false` and move it yourself by `h.clip_moves("roll")`. `h.clip_seat("sit_idle")` is the seat that fits.
* `h.clip_events("walk")` gives the seconds of the steps, of blows and catches; `h.info["body_shapes"]` the capsules for hit boxes.
* Bones have the names of SkeletonProfileHumanoid (only Jaw is missing, the jaw is a blend shape): for shared animations choose the profile in the import dock (Skeleton3D > Retarget > Bone Map).
* Clips loop where they should, `h.player()` is the AnimationPlayer. Tier 4 and 5 use Godot's own skin material, it is cheaper on phones.
* **Faces right in front of the camera**: tiers 1 and 2 have shaders of their own for skin (pores show in the shine, not in the soft light), eyes (an iris behind a clear dome, lamps and windows mirrored on it) and hair (two shines along every strand). They need Forward+ or Mobile, a lamp with a shadow and a sky or a `ReflectionProbe` to mirror; AgX or ACES as tone mapper, MSAA 3D 4x, and an open lens (`CameraAttributesPractical`, far blur from just behind the head) make it a film close-up. For a cutscene:
```gdscript
h.level = 0                                                             # hold the finest level of the file, -1 = by distance again
env.tonemap_mode = Environment.TONE_MAPPER_AGX; env.background_mode = Environment.BG_SKY	# a room or a street as sky: eyes and lips mirror it
get_viewport().msaa_3d = Viewport.MSAA_4X; lamp.shadow_enabled = true; lamp.light_size = .3	# one large soft lamp from the side, camera.fov 20 to 30
```
  To tune: `softness` and `shine` (skin), `gloss`, `glow` and `spread` (hair), `depth` (eye), `lamp` and `lids` (wet front of the eye).
* Hair is drawn twice, the dense part first, the fine ends over it. The levels switch by the size in the picture: the node `Humanoid` reads the lens of the camera, so a face 10 m away in a long lens keeps its fine level.
* Long hair swings (node `Swing`, a SpringBoneSimulator3D). It hangs by itself when the head tilts, starts without a whip, and does not whip after a jump of more than a metre; `Swing.active = false` stills it. Skirts and capes have no springs, they follow the legs.
* Clothes have a shader of their own (`cloth.gdshader`, `coat.gdshader`), because cloth that folds over would be lit from the wrong side. Another colour: `mesh.get_active_material(i).set_shader_parameter("tint", Color(.4, .1, .1))`.

## three.js, Babylon.js, VRM
* Look at somebody: `./humanoid.bat export Mara --engine three --tiers 3 4 --animations idle walk -o engines/web/Mara`, then `./.venv/Scripts/python.exe -m http.server -d engines/web` (Mac, Linux: `.venv/bin/python`) in the folder of this program, and open `http://localhost:8000/?model=Mara/Mara.glb`. `&clip=walk` takes another clip, `&full` shows the whole person.
* In your own game: copy `engines/web/humanoid.js` and `engines/web/vendor` (three.js r188) beside your page, and one folder for each person (the .glb, the `.humanoid.json` and the folder `_textures` belong together).
```js
// <script type="importmap">{"imports": {"three": "./vendor/build/three.module.js", "three/addons/": "./vendor/"}}</script>
import * as THREE from 'three';
import { loadHumanoid } from './humanoid.js';
const h = await loadHumanoid('people/Mara/Mara.glb');
scene.add(h.object);                             // people look to +z; place and turn h.object yourself
h.play('idle'); h.go(3.2);                       // a clip of the file; or: stand, walk, run, whatever fits these metres a second, feet do not slide
await h.act('sword_slash');                      // one action, then back to the clip before; a lunge or a roll takes h.object along
await h.act('sit_down', 'sit_idle');             // h.clip('sit_idle').seat: height of the bench that fits, and where it stands behind the person
h.setMood('happy'); h.lookAt(other);             // moods: h.moods; eyes and head follow an object, a point or another humanoid
const seconds = h.say('Good evening!');          // lips without sound; h.speak(audioElement) follows a voice
h.socket('grip_right').add(sword);               // in a hand +y runs along the handle toward the thumb, +z is where the tool strikes
renderer.setAnimationLoop(() => { h.setLevelFor(camera); h.update(clock.getDelta()); renderer.render(scene, camera); });
```
* Several tiers go into one file, `setLevelFor(camera)` shows the level for the distance. The head of `humanoid.js` lists every call. With a `THREE.AnimationMixer` of your own update it first, then `h`; `h.clipLips = false` keeps the mouth of the talk clips shut.
* **Faces right in front of the camera** (tiers 1 to 3): `humanoid.js` gives skin, eyes and hair the same shading as in Godot. Give the scene an environment picture (`scene.environment`), one lamp with a shadow and `renderer.toneMapping = THREE.AgXToneMapping`; without an environment eyes and lips look dull. For a cutscene: `h.setLevel(0)` instead of `setLevelFor`; `new THREE.PerspectiveCamera(24, w / h, .02, 50)`; `renderer.shadowMap.enabled = true` with a `SpotLight` from the side, `shadow.mapSize.set(2048, 2048)`. There is no soft shade between hair and face without an ambient occlusion pass (`three/addons/postprocessing/GTAOPass.js`).
* Files for the web are packed: WebP pictures, reliefs as JPEG, directions, blend shapes and clips in half the room (`KHR_mesh_quantization`; three.js and Babylon read it without a decoder). `--opt compact=false --opt texture_format=png` writes them plain.
* **A whole game to copy from: [examples/web_village](../examples/web_village)**: a third-person game in 150 lines (walk, run, jump, sword, bench, five villagers who work, look at you and talk with camera, moods and lips), its village built in code. `./.venv/Scripts/python.exe -m http.server -d examples/web_village`, then `http://localhost:8000`.
* Babylon: `babylon.html` shows moods and blinking in 30 lines (loads Babylon from the net). VRM: `--engine vrm` writes VRM 1.0 for VRChat-like programs.

## Unreal 5.4 or newer (not tested)
1. `./humanoid.bat export Mara --engine unreal --tiers 2 3 4 --formats fbx abc -o C:/people/Mara`. 2. Run `engines/unreal/humanoid_maker_import.py` in the Python console, its first lines say how.
* It makes a subsurface profile, master materials for skin, hair cards, cloth and clear layers, instances with all pictures, the mesh and its LODs.
* Bones have the names of the Mannequin (pelvis, spine_01, upperarm_l ...). IK Rig: retarget root `pelvis`, chains Spine spine_01-spine_03, Arm upperarm-hand, Leg thigh-ball; then an IK Retargeter from SK_Mannequin. Our rest pose is an A-pose like Manny's.
* The blend shapes have the ARKit names: Live Link Face drives them through a Live Link Pose node in the animation blueprint.
* Strand hair: import the .abc with the Groom plugin, bind it to the skeletal mesh, hide the hair cards of LOD 0.
* Expression folds: `wrinkle_normal` and `wrinkle_mask` are imported but not yet wired into the skin material.

## Roblox (not tested)
* `./humanoid.bat export Mara --engine roblox -o Mara` (tier 4, or 5), Studio > Import 3D, rig type **Custom**. Limits from create.roblox.com: 20,000 triangles a mesh, 4 bones a vertex: tiers 4 and 5 fit.
* Not a Marketplace avatar: that needs fifteen separate parts ending in `_Geo`, 10,742 triangles in all and cages. It suits NPCs and your own characters.
* Roblox drives faces by bones and FACS poses, not by blend shapes, so **our expressions do not arrive there**. Head and eyes have bones: `HumanoidMaker.luau` scales the person (28 cm = 1 stud), turns head and eyes, and uses FaceControls when a head has them.

## Blender, Maya and other programs
* .glb and .fbx open in Blender 5.1 with every setting at its default (Maya, 3ds Max and Cinema 4D were not tried): metres, Y up in the file, face toward +Z, at most 4 bones a point (8 in tier 1), T-pose or A-pose as asked.
* An .fbx names colour, relief and opacity of every material. Roughness and metal are averages there, because the format does not know packed pictures; the full picture is `<material>_orm` (red shade, green roughness, blue metal) in the folder beside it, for Unity `<material>_mask`. Take the .glb where a program reads both: nothing is lost in it.
* `--engine blender` writes a .blend with real hair strands and all shaders, camera and lamps, ready to render. Keep the folder `<name>_textures` beside it (tier 1: 240 MB and 320 MB of pictures), or put the pictures inside with `--opt pack=true`.
  With `--animations walk wave` (or `says`) every clip is an action in the file, body and face, and the first one plays with the space bar: `--tiers 4` or `--tiers 5` for a light file. Without clips the person stands in the pose of its description.
* `--formats usdz` (Quick Look and AR on Apple devices, Reality Composer, film programs; the first clip of `--animations` plays) and `--formats obj` (a still figure for any program or a 3D printer, pictures in the folder beside it) hold the finest tier you ask for. Blender makes both, so they need Blender 5.1.

## Motion clips
* 121 clips fit themselves to every body: `./humanoid.bat list motions`. Watch one on your character first: `./humanoid.bat film Mara --motion walk -o walk.mp4` (or `walk.jpg` for a row of moments).
* `--animations idle walk jog` puts them into the files, `--animations starter` the 21 that most games need, `--animations all` everything. glb and vrm get glTF animations, fbx one take per clip.
  The two were compared in Blender, posed: tiers 3 and 4 differ by less than 0.01 mm.
* Loops stay in place; `<name>.humanoid.json` names the speed at which their feet do not slide, and the seconds at which feet land and blows hit.
* Actions that end somewhere else (a sword lunge 1.5 m, a roll 4.8 m, a fall) have `moves`: metres x left, z forward. The hips go there inside the clip: move the character by it when the next clip begins, or it slips back. `play` of the packages for three.js and Godot does that by itself; in Unity it is still up to your game.
* Clips on a chair have `seat`: the height that fits this person's legs, and how far behind the character's place it stands. Put the bench there, or lift the person by the difference.
* The clips are for the exported skeleton. Unity (Humanoid avatar), Unreal (IK Retargeter) and Godot (SkeletonProfileHumanoid) can move them to other characters, and play their own clips on ours.
