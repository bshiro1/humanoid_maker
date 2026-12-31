# People (hm/people.py, hm/people_tables.py, hm/poses.py, hm/props.py, hm/params/pose.py, data/presets, tools/build_presets.py, tests/test_people.py)

Poses and moods
- hm/poses.py: 77 poses (`@_pose`), 21 hand shapes (`HANDS`), 63 moods + 15 lip-sync shapes (`MOODS`, `VISEMES`), joint limits (`LIMITS`). `pose(values, J, V)` returns a `Pose` (joint -> degrees) with `.root` (travel of the hips) and `.seat`.
  A pose is a small function that moves a `Rig`: hips, spine, face, stand, foot, arm/reach/touch/grip/hang, hand. Arms are solved with IK and pushed out of the posed skin and (group "ground") out of the floor.
- `look_at(ch, azimuth, elevation)` gives pose.look_x / look_y so that a person looks into the camera of a shot.
- hm/props.py: plain cup, book, phone, box, hammer, sword, shield, bow, pistol, rifle, microphone, steering wheel for poses with `needs="cup"`; a held item from the wardrobe replaces them. Pictures only (pose.props, pose.seat).
- Default pose of pictures: "relaxed". The rest pose of every export stays the A-pose.
- hm/params/pose.py: pose.hands / left_hand / right_hand / mirror / variation / seat / props. The lists of pose.name and expression.mood come from hm/poses.py.

People
- hm/people.py: `randomize(seed, like, keep, theme, role, **wishes)`, `crowd(n, theme, seed, share, **wishes)`, `mix`, `child`, `sibling`, `parent`, `older`, `themes()`. All return specs {"humanoid","name","seed","about","tags","params"}. Same seed, same person. Everybody is 18 or older.
- hm/people_tables.py: all numbers and lists (names, origins, hair, beards, make-up, colours, 29 themes with 127 roles). An outfit line is `slot=item,item:colour?chance`.
- hm/scenes.py: crowds for a place and a time in words ("harbour 1700", "Japanese village", "space station with aliens"). 40 places with their jobs and weights (`PLACES`), 28 times (data/roles/eras.json), hair and beards of a time (`STYLE`), who lives there (`PEOPLES`, `folk_in`). A place needs one line there. tests/test_people.py `test_scenes` walks through every place in eleven times.

Presets
- data/presets/<group>/<id>.json, 164 of them: everyday 40, leads 12, jobs 13, history 11, fantasy 46, scifi 16, villains 14, showcase 12. "facts": fallback_look, thumb (view of the small picture), shot (light and camera of a portrait).
- `python tools/build_presets.py` checks all and draws missing or outdated pictures into data/presets/thumbs (256x320, tier 3, about 25 s each on a free computer; --tier 2 takes several times as long). --check, --only leads,ada_lindqvist, --force, --sheet out.jpg. Can be stopped and goes on.

Add things
- A pose: a function with `@_pose("id", "Label", "group", "words", "about")`. A theme or role: one entry in `THEMES`. A preset: one JSON file, then tools/build_presets.py.

Test: `python tests/test_people.py` (25 s, no Blender).
