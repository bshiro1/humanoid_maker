---
name: humanoid-maker
description: Makes realistic adult human characters (and elves, orcs, animal people, robots) for games and puts them into Godot, Unity, Unreal, three.js, Babylon.js, Roblox, VRM or Blender with clothes, hair, face shapes, animations and levels of detail. Use it whenever a game, film or scene needs a person, an NPC, a crowd, a hero, an avatar or a character model.
---

# Humanoid Maker

The program lies in `C:/path/to/humanoid-maker` (put the real path here and in the commands below). It runs on this computer and costs nothing. Its manuals: `docs/AI_GUIDE.md` (describing, looking, repairing), `docs/ENGINES.md` (into the engine, code for speech, looks and motion).

## How to call it

With MCP (tools `create_humanoid`, `view_humanoid`, `edit_humanoid`, `export_humanoid` ...): copy the block of `.mcp.json.example`, or the one that `humanoid.bat doctor` prints with the right paths, into `.mcp.json` of the game. Without MCP the same from any shell (`--json` for answers a program can read; on macOS and Linux `sh humanoid.sh`):

```
C:/path/to/humanoid-maker/humanoid.bat make "tall old fisherman, weathered face, grey beard, navy sweater" --name Fisherman --json
C:/path/to/humanoid-maker/humanoid.bat look Fisherman --views portrait:20 full:20 --quick --json
C:/path/to/humanoid-maker/humanoid.bat make Fisherman --set nose="wider and crooked" --set age=70 --json
C:/path/to/humanoid-maker/humanoid.bat export Fisherman --engine godot --animations idle walk talk_1 -o C:/MyGame/people/Fisherman --json
```

How long it takes: a picture 10 to 30 seconds (the very first one after the installation up to a minute more), an export per person half a minute at tier 4 or 5, one minute at tier 3, two at tier 2, four at tier 1. Start long exports in the background, or your shell call ends before they do.

Set the environment variable `HM_HOME` to a folder of the game and the cast is kept there.

## The way that works

1. Create each person in one call with everything you know: a role ("night guard", "medieval innkeeper") plus age, sex, origin, build, two or three features of the face, hair, clothes, mood.
2. Read `problems`: a warning is something that was not done.
3. Open the picture and look at it. Change two to five things, look again. `full:back` once before the export.
4. Export with the engine named, one folder for each person inside the project, and only the clips you need.
5. Copy the names from `<name>.CREDITS.txt` into the credits of the game.

Which tier: 2 for a hero in close-ups, 3 for people one talks to and VR avatars (7 to 9 draw calls), 4 for crowds, phones and standalone VR (3 draw calls), 5 for a stylised low-poly figure, 1 for film pictures in Blender. Tiers 2, 3 and 4 together are the levels of detail of one person.

## Into the engine

| Engine | Copy once into the project | Export | Then |
|---|---|---|---|
| Godot 4.4+ | `engines/godot/addons/humanoid_maker` to `addons/`, enable the plugin | `--engine godot` | `load("res://people/X/X.glb").instantiate()`; the node `Humanoid` in it has `play("walk")`, `set_mood("happy")`, `look_at_target`, `say("Hello!")`, `speak(voice, text)`, `socket("grip_right")` |
| Unity 2022.3+ | package `engines/unity/com.humanoidmaker.importer` from disk | `--engine unity`, below Assets | a prefab appears; `GetComponent<HumanoidTools.Humanoid>()`: `SetMood`, `LookAt`, `Say`, `Speak`, `GetSocket`, `StartRagdoll` |
| Unreal 5.4+ | nothing | `--engine unreal` | run `engines/unreal/humanoid_maker_import.py` in the Python console (written, never run by us); for speech export with `--opt "says=Halt! \| Who goes there?"`, it writes the clips `say_1`, `say_2` |
| three.js | `engines/web/humanoid.js` and `engines/web/vendor` beside the page | `--engine three --tiers 3 4` | `const h = await loadHumanoid('X/X.glb'); scene.add(h.object); h.play('idle')`, each frame `h.setLevelFor(camera); h.update(dt)`; `h.go(speed)`, `await h.act('wave')`, `h.setMood('happy')`, `h.lookAt(other)`, `h.say('Hello!')`, `h.socket('grip_right')` |
| Roblox | `engines/roblox/HumanoidMaker.luau` | `--engine roblox` | Import 3D, rig type Custom (never tried by us) |

A walking person moves without sliding feet at `clip_speed("walk")` metres a second, toward +z. To copy from: `examples/godot_village`, a Godot scene with 16 people, and `examples/web_village`, a small third-person game for the browser.

## Rules

Everybody is an adult and wears at least underwear. No likenesses of real people, no characters from films or games, no brands. Cloth and long hair follow the bones; things in the hand come from the game and hang on the sockets.
