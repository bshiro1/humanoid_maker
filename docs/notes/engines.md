# Notes: game engines (engines/, hm/export, docs/ENGINES.md). State 23 December, evening
Exists and tested in the real program:
* Unity package (6000.5.8, URP 17.5 and Built-in): avatar, twist bones, LODs, folds, moods, look-at, blink shape, one-call HumanoidMaker.Create.
  Shaders: Hm*.hlsl are shared, HmURP.hlsl / HmBuiltin.hlsl feed them. Long project paths (over 260 characters) break Unity's own package cache: test with subst.
* engines/web (three r188, Babylon 9, Edge); engines/godot (4.8, Forward+).
Exists, not run: HDRP branch in HumanoidMaterials.cs, Unreal script (only against a stand-in), Roblox module, editor window clicks, ragdoll, spring bones, Speak.
Exporter: side.py (pictures for skin shaders), motion.py (clips of hm.motion into glb), option wrinkle_maps, info: textures, moods, twist_bones.about.
  The old rule for twist bones was wrong for feet (3.4 mm); "about" says whose axis counts. The .blend drivers (export_blend.twist_drivers) still use the old rule.
Tests: python tests/test_export.py (about 100 s), python tests/test_engines.py (25 s on a free computer).
Godot, 24 December (test: a village with 16 people, 5 of them close to the camera): reader.gd takes the blend shape tracks out of the clips and keeps them in info.clips[name].face (30 values a second), so that Humanoid is the only one who writes
  blend shapes (mood, face of the clip, blinks, speech, folds), and only those that changed: 16 people of tier 3 at 1280x720 went from 112 to 213 frames a second. Bones changed by a SkeletonModifier3D can only be read during its signal modification_processed.
  A lambda of GDScript keeps local variables as they were when it was made: the gaze missed its target by 14 to 26 degrees because of that, now 1 to 5. Not looked at: several tiers in one Godot file, Mobile and Compatibility.
  The same mistake (the runtime wipes out the face of a clip) was in the web module: its tracks now lead to mesh.clipFace, clipTalk and clipAct, update() mixes them (tried in Edge: jaw in talk_3 0 before, .40 now; with a mood .43).
  Unity: Humanoid.cs reads the weights that the Animator has just written and mixes them (FacesOfClips). Compiled with the Roslyn of the .NET SDK against the libraries of 6000.5.8, not run in the editor.
  examples/godot_village has its own copy of the addon: copy it again after a change.
Fourth wave, 24 December, morning:
  merge.py joins the pieces of a person after materials and side pictures are made. Tier 3: skin_body, skin_head, face, eyes_soft, clothes, hair (hair_soft, clothes_cut, clothes_sheer, glass when needed); tier 4: person and hair; tiers 1 and 2: only pieces with the very same materials.
  Pictures are packed by how large a piece is on the body (DENSE points a metre, SHARP for eyes, teeth, nails), tints are baked in, `parts` in the .humanoid.json names the place of every old material. Pieces with blend shapes go into the head mesh, so that 62 shapes do not hang on the clothes.
  Brows, stubble and the shade of the hairline are painted on the skin at tier 4 (_stain): as cards with a hard edge they looked like a marker pen. A material that nobody shares keeps its own pictures, nothing is resampled twice.
  prep.face_out: engines turn the normal round on the back of a two-sided card. Locs, braids and the tufts of fur were wound against their normals: grey metal hair in every engine, right in our own pictures. New cards from anybody are repaired there.
  Hair is drawn twice in Godot, three.js and Babylon: dense part with depth (cut at .5), then the fine ends blended without depth. Unity (alpha to coverage) and Unreal were not changed.
  Skin in Godot: the pictures decide. A face of 1024 points looks like wax whatever the shader does: option face_texture.
  motion.spoken: option says, words become clips say_1 ... for engines without our speech. The .blend has its clips as actions with slots (Blender 5): compared with the .glb, 0.01 mm.
  animations.clips of the .humanoid.json is a list, look a clip up by its `name`. humanoid.js asked the list for a key: every single action counted as a loop, the mood of the game covered the pain of a hit.
  Frames a second of the village: take one picture a shot (`-- shots wide,middle,close`). Writing pictures costs time in the measured second: 34 instead of 135 with six pictures of the last shot.
  Unity: HumanoidImporter.cs changed (fine compression for person and face, hair keeps its volume at a distance), compiled with Roslyn against 6000.5.8, not run in the editor.
  Checks that need no engine: tests/test_export.py test_few_surfaces compares colour and relief of every triangle before and after joining.
Next: folds in the Unreal material; faces for Roblox (needs face bones and FACS frames); HDRP run.

The three.js mixer writes a bone only when its value changed: everything humanoid.js adds to a bone (gaze, the way of a lunge) must first be taken back, compared with `equals`, not with an angle: turns from a file are not exactly of unit length.
Files for the web are packed (`KHR_mesh_quantization`); `compact=False` gives plain numbers again. The shade inside the mouth is measured with open lips and used once (hm/export/materials.py): twice, and behind closed lips, teeth looked rotten in every engine.
Fifth wave, 24 December, evening: faces 60, 25 and 12 cm from the camera of a level-1 export, Godot and three.js beside the picture of our film renderer.
  Skin: the diffuse light used the full normal map, so every pore had a lit and a dark side: golf ball. Now light that travels under the skin reads the relief at a coarser level (about 1.4, 1.0 and .8 mm for red, green, blue), only the shine sees the pores. Wider apart, the three colours leave red and cyan specks where the shadow begins.
  Eyes: the iris picture of levels 1 and 2 is brightened by 1 / (1 - VEIL) because the shell above it (alpha VEIL) darkens it in a plain viewer. Godot had set that alpha to .06: irises too bright, lamps in the eye nearly gone (engines multiply the shine by the alpha). Now: wet.gdshader / _wet() add only what is mirrored, eye.gdshader / _eye() take the brightening back (depth .68), bend the view through the dome (size .25 of the picture, height .42 of the radius) and light the far side of the iris.
  A lamp is a point: on a smooth cornea it is thinner than a pixel. We draw a small disc instead. On a canvas (three.js) things are added after the tone curve: a grey wall mirrored in the pupil made it .35 bright; _wet() therefore adds the difference of the curve, not its value.
  Hair: after Marschner (reflected, passed, reflected inside), plus streaks that are made in the shader: a picture of hair loses them in its mipmaps, and then hair looks painted. Both need the direction of the hair = v of the picture, root at the top.
  Godot: `var x := a in b and f()` does not compile (type unknown), and then the whole plugin is silently off during --import: look for "Parse Error" in the log.
  Unity has the same light since 19:30 (HmShading.hlsl, HmSurface.hlsl, HumanoidEye.shader, second material for the ends of the hair in HumanoidImporter.cs). Differences: v runs up the picture there (B = up, no minus signs), lamps are measured
  without the pi that a shine needs (`HM_PI`; the old shine of the skin was three times too weak and also shone in the shadow), the front of an eye is drawn with alpha 0 over "One OneMinusSrcAlpha". Checked without the editor:
  tests/check_unity_shaders.py compiles every pass with the sources in the editor's folder (`pass` is a reserved word in HLSL), the C# files with Roslyn, and the pictures came from a small Direct3D 11 program that feeds the two .hlsl files as HmBuiltin.hlsl does.
  Not done: Babylon page, Unreal have the old skin and eyes.
  Colour of hair, measured in pictures of our film renderer (13 colours, one head): of a hair with the colour c a whole head throws back about .30 * c^.8 in soft light (a dark head more than c^1, a blond one much less), and natural blond, copper and red get
  deeper on the way from hair to hair: times (c / largest channel)^.39. Dyes, white and silver do not. Files keep `baseColorFactor` .4 for viewers without our shaders; ours divide by it. The occlusion picture counts for dark hair only: light goes through pale hair.
  Hair that looks like string or straw from close by: single hairs painted in the picture, a strong normal map and neighbouring locks lit differently. Now locks read their picture three levels coarser (60 %), relief .35, the threads come from the shader, and `cards.one_body` gives
  all locks the normals of the round head. Godot's TAA smears hair into bands: MSAA with FXAA. No pictures of hair with the clock stopped (Engine.time_scale 0): the springs stay bent as the first frame left them.
  Godot hair springs: no gravity, the rest shape is hanging hair already; humanoid.gd _hang() turns the first joint of every lock back by the tilt of the head. A constant force instead bends every joint of the chain and adds up to a flag in the wind.
  Teeth lie behind the lips: an engine without traced light mirrors the open sky on them. Roughness below .3 makes them steel.
  Level 1 for engines (`_hero` in hm/export/__init__.py) = the body of level 1 with hair, clothes and fur of level 2, `close` = thinner locks. Whatever the modules do after building (`fantasy.finish`, `ch._stand`) has to be called there too: wolves had no fur and boots stood in the floor;
  tests/test_export.py test_finest_level_is_complete compares it with level 2.
