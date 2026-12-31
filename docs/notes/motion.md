# Animations (hm/motion, data/motion, tools/build_motion.py)

**What exists**
* 121 clips (2.3 MB) at 30 frames a second in nine groups: standing, talking, gestures, moving, sitting and lying, dancing, doing things, fighting, weapons. `motion.catalogue()` lists them with seconds, loop, speed, events (hit, footsteps), mood and source.
* `motion.clip("walk", ch, root_motion=None)`: local turns `L` (T, 64, 3, 3) in world axes of the A-pose (as hm.poses) and `root`, fitted to the body. Loops stay in place, single actions keep their way; True / False forces one of them.
* `motion.sample(ch, names)`: what hm/export/motion.py writes into glb and vrm. names: list, "idle, walk", "starter" (21 clips for games), "all" or None. Morphs: blinks, eye jumps, mood of the action, moving lips in talk clips.
* `motion.speak(text or [(sound, start, end)], seconds=, mood=)`: ARKit weights with coarticulation, `head` degrees (pitch, yaw, roll) and `sounds`. `motion.alive(seconds)`: blinks and eyes. `motion.moods([(0, "neutral"), (1, "happy")], 3)`.
* `api.film(ch, "walk", "walk.mp4")` shows a clip on the dressed character with hair and face, `says="Hello!"` lets them speak; `.jpg` = moments side by side, `.png` with `transparent=True` = a sprite sheet with cells of one size. It is hm/motion/show.py: `play` turns a clip into matrices, face weights and anchors for one scene (made with posed=False), `_seat` puts a plain block under somebody on a chair, `p.cloth` lets skirts and long coats fall while somebody sits, kneels or lies (hm/drape.py, docs/notes/moving.md), `framing` moves the camera along, `pictures` draws with hm.quick and keeps the painted pictures between frames, `write` makes the file. The same thing is `animate_humanoid` in MCP, `film` on the command line and "Animations" in the studio.
* `motion.preview(ch, "walk", "walk.mp4")`: the bare mannequin, to judge a clip while making it. `motion.find("run")` understands loose names (also jumping, waving, sitting). A gesture that needs the hand in which a thing is held is done with the other one (`motion._other_hand`): a staff went across the face. `motion.sources(names)`: credits that clips need (ACCAD is CC BY 3.0!).

**How it works**
* `tools/motion_sources.py` reads glb and bvh, `tools/retarget.py` maps turns of the actor's bones onto ours from one known stance per actor (stand or T-pose) and finds foot contacts,
  `tools/motion_tools.py` cuts, closes loops, restyles, lays key poses (hm.poses.Rig) over a clip, `tools/build_motion.py` has one small function per clip.
  `python tools/build_motion.py walk "bow_*"` rebuilds only those. Sources: ../_sources/quaternius-ual/glb and ../_sources/accad-mocap/bvh.
* `hm/motion/adapt.py fit()` runs for every body: path scaled by leg length; `tread` calms feet that carry weight; `plant` lets a foot roll over heel and ball without sliding; `_hinge` turns thigh and shin so that a knee only bends like a hinge (recorded motion had up to 39 degrees sideways); hips sink when a leg is too short;
  `_arms` keeps the distance hands and elbows have to the skin on the average body, `_clear` then pushes arms out of the real skin and what is worn on it (every 4th frame),
  `_steady` spreads a sudden turn of an elbow over the frames around it (on heavy bodies the way round the belly can jump from one side to the other).
  Clips marked `ground` (lying, crawling, falling) rest on their lowest skin instead of on leg length.
* `_level` (idle, talk, gesture, move, work, sit): the recorded actors tilt the head up to 44 degrees to one side; neck and head together are scaled to 9 degrees at most, hanging clips and clips with the hint `head` stay as they are. Without it a listening crowd looks as if every neck were broken.
* Hints per clip in the `@clip(...)` line: mood, both (two hands on one thing), head (hand belongs to the face), ground, lock (feet), stance (widen for heavy thighs), room (arm clearance), events.

**Test**: `python tests/test_motion.py` (every clip on a heavy man, each 4th on a woman and a tall thin man; `--all` = all on all, about 80 s). Limits: slide 5 mm a step, loop .5 degrees, no pops, knees forward, hands less than 12 mm inside the skin in ten standard clips.

**Known gaps, next**: hands do not know held objects (hm/props.py) or real furniture; seat height scales with leg length; swim and tread_water float at y = 0; UAL clips have a wide game stance, so a cut from `idle` to `pick_up_table`, `hit_front`, `jump_start` needs a blend of .2 s;
strafe is a slow side step, no fast one; run turns and starts/stops exist in the ACCAD takes (C01-C18) but are not cut yet; lip-sync letters are English.
