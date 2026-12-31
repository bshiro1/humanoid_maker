# Humanoid Maker: how the pieces fit

Humanoid Maker turns a small JSON spec into a game-ready human at five quality tiers. It is made to be driven by AIs
(MCP tools, command line, JSON Schema) and by people (a local studio page with sliders).

    spec (JSON) -> registry.resolve -> Character -> Character.scene(tier) -> Scene -> renderer / exporter / studio

Everything is plain Python + numpy in `hm/`. Blender is only used for path-traced pictures, simulation at build time and
.blend/.fbx/.abc files. Run Python with `.venv/Scripts/python.exe` (3.13: numpy, scipy, numba, pillow, opencv).
What was learned about single parts, and what must not be undone, stands in `docs/notes/`: words (how a sentence becomes a person), people, faces,
hair, hairface, fantasy, wardrobe, fabrics, sew, tight, nails, stylized, motion, moving, engines, interface, studio.

## Conventions
* Metres, Y up, the character faces +Z, its left side is +X. Rest pose = A-pose (arms about 45 degrees down).
* Blender space is (x, -z, y); only `hm/blender/builder.py` converts.
* Faces are (m, 4) int arrays; a triangle repeats its last index. UV (0,0) is bottom-left; image row 0 is the top.
* Colours in specs are '#rrggbb' sRGB; `Material.base_color` is linear RGB; colour textures are sRGB uint8.
* Characters are always adults. Base underwear is always worn. The body is a neutral mannequin without explicit detail.

## The way in
`hm/api.py` (create, change, describe, find, picture, film, export, crowd) is what the MCP server (`hm/mcp.py`), the command line (`hm/cli.py`) and the studio call. Plain words go through `hm/words.py` and its helpers (`hm/sayings.py` first: the ways other AIs write),
`hm/scenes.py` holds places and times for crowds, `hm/facts.py` tells an AI what came out, `hm/needs.py` finishes what a wish only began (a sherwani asks for the rest of its outfit). See `docs/notes/words.md`.
`hm/sprites.py` makes pictures for 2D games: `sheet` (movements in cells of one size, feet on one line, a JSON with all the numbers), `same_frame` (moods and outfits of one person with one camera), `group` (several people
in their true heights).

## The base model (`hm/model.py`)
`b = model.base()` is one human mesh (37,105 vertices, 37,000 quads) that every character shares, so per-vertex data can be
authored once. Useful fields: `b.V` template points, `b.F`, `b.uv`, `b.uv_faces`, `b.part` + `b.part_names`
(head body mouth teeth gums tongue eye_l eye_r cornea_l cornea_r), `b.faces_of("head", "body")`, `b.group(name)` bool mask,
`b.group_weight(name)`, `b.group_names`, `b.landmarks(V)` (68 iBUG points: 0-16 jaw from the character's right to left,
17-26 brows, 27-35 nose, 36-41 right eye, 42-47 left eye, 48-67 lips), `b.mirror` opposite vertex, `b.weights` (nv x 88 bones),
`b.joint_names`, `b.expr_names` (52 ARKit shapes + 8), `b.level(n)` subdivision 0-2.
Skin UVs: head and body each fill their own 0-1 square (0.04 mm/pixel on the face at 8K, 0.19 mm on the body).

`ch.shape` (hm.model.Shape) is the unposed character: `.V` (same vertex order as `b.V`), `.J` joints,
`.eye["l"|"r"] = (centre, radius)`. The eyeball profile that the eyelids rest on is `model.eye_radius(cos_angle, r)`
(sphere of about 14.5 mm plus a cornea bulge, `CORNEA_ANGLE`, `CORNEA_RISE`). Eye geometry must use that same profile.

## Character (`hm/character.py`)
`ch.values[id]`, `ch.group("hair")` (dict without the prefix), `ch.rng("any", "key")` (numpy Generator that depends on the face
seed: use it for all randomness so results repeat), `ch.cached(key, fn, *deps)` (keep an expensive product until deps change),
`ch.sex` 0 female - 1 male, `ch.age` years, `ch.aging` 0 at 25 .. 1 at 85, `ch.ancestry` weights (middle_eastern, asian, white, black),
`ch.height_cm`, `ch.measure()`.

## Feature modules
`Character.scene` runs `hm.<feature>.apply(ch, scene, tier, opts) -> None` for skin, eyes, mouth, nails, fantasy, outfit, hair (in that order).
`apply` adds meshes, strands, materials and textures to the scene in the REST pose and neutral expression. The core then
adds pose, expression, eyelid contact and removes hidden skin. A module must work when the others are absent.

Controls live in `hm/params/<feature>.py` as `PARAMS = [...]` built with `slider integer color choice toggle items` from
`hm/registry.py` (see `hm/params/core.py`). Rules: ids look like `hair.length`; every control has a plain-language label, a tip or
plus/minus words, aliases an AI or player would type, and `affects=("hair",)` (which products to rebuild). Sliders are -1..1 or
0..1 unless a real unit is clearer. Defaults must look natural, and where it makes sense follow sex, age and ancestry
("auto" choice or 0 = automatic). Every control must visibly do something. Ids must be unique across modules
(`registry.params()` raises otherwise). The sections are fixed in `registry.SECTIONS`.

Beings beyond humans live in `hm/fantasy`: `fantasy.shape(ch)` returns a (37105, 3) offset in metres that is added to the body before it is posed, `fantasy.apply`
paints and adds parts. Both are only called when a control of the section "Fantasy" differs from its default (`ch.beyond_human`).

## Scene (`hm/scene.py`): read the dataclasses, they are short
* `Mesh(name, role, V, F, uv, uvF, material, W, morphs, N, fmat, meta, bind)`. Meta: `flat`, `two_sided`, `thickness` (metres, solidified in
  renders), `render_subdiv` (extra smoothing in Blender only), `layer`, `item`.
* Things that sit on the skin and must follow it: `T = tiers.stick(points, V=ch.shape.V)` then `tiers.follow(mesh, T)` gives bones and all
  expressions. Rigid things: set `mesh.W` to 1 on a bone column (`b.deform_names.index("head")`), `morphs={}`.
* `Strands(name, role, P (S,K,3), radius, material, tint, W, surface)`: `surface=(tri (S,3) base vertex ids, bary (S,3))` makes roots follow the face.
  `W` is (S, 88) or (S*K, 88).
* `Material(name, kind, base_color, roughness, metallic, alpha, maps, params)`. Kinds and the parameters each shader reads are in
  `hm/blender/builder.py` (`Maker`). A module owns its shaders: put `k_<kind>(mk, g, mat)` functions in `hm/blender/mat_<module>.py`; they
  replace the built-in ones. Real-time exporters only see base_color/normal/orm/roughness/metallic/alpha/emission maps and the numbers,
  so tiers 2-5 must look right with those alone; keep node-only tricks for tier 1.
* `scene.hidden |= mask` (bool per base vertex) removes skin that clothes cover.
* `scene.meta["headwear"]` (set by outfit): `{"mesh": name, "mode": "tuck" | "hide"}`; hair reads it.

## Skin (`hm/skin/`): what is measured on the person instead of taken from the template
* `lipline.py`: the red of the lips, lipstick and lip lines begin where this person's lip rolls over (up to 2.5 mm beside the template's line).
  Use `cv.lip_s` (millimetres inside the border) while painting, not the atlas field `lip_s`.
* `stencil.py`: shapes a make-up artist draws on the open eye from in front (the tip of an eye liner). They go across the fold of the lid.
* `pigment.py`: colour from melanin and blood, corrected to the medians of 2,700 measured cheeks. `paint.HEAD`, `paint.BODY`, `paint.trunk`, `paint.sunny` hold how
  forehead, nose, chin, ears, neck, trunk, arms and hands differ from the cheek. Neutral people of five origins lie within 2 units of lightness and 1.5 of colour
  (CIELAB) of the measured medians. Neck and body share one rule, so that the seam between the two skin pictures cannot be seen.
* `maps["subsurface"]` (head, tiers 1 and 2): how far light spreads, as a share of `sss_radius`. Low on the rim of the lids, or they glow orange.
* Tier 2 bodies carry `meta["render_subdiv"] = 1`: scattered light draws the edges of coarse faces in Blender. Exports keep the real mesh.
* A normal map must never hold a colour trick and a colour map never a shadow: engines light the skin themselves.

## Clothes on a body (`hm/outfit/`): who does what
* `library.py` the wardrobe, `looks.py` complete outfits, `wear.py` which pieces somebody wears and in which style (`chosen`), `fit.py` puts them on from the skin outwards (`dress`), hides what is covered (`cover`) and ties cloth to skin (`bind`).
* `coarse.py` lays the light versions of tiers 3 and 4 on each other again. `sleeves.py` lets wide sleeves hang, `strings.py` ties the loose ends of sashes to the cloth behind them, `hold.py` closes the fingers round a thing.
* `paint.py` paints colour, weave, folds and wear (`region_cloth` = which fabric a part has), `fabric.py` lists the cloths, `pattern.py`, `prints.py`, `stitch.py`, `state.py` (dirt, tears, wet), `pile.py` and `fuzz.py` (fur, fibres).
* `hm/drape.py` lets skirts and coats fall when somebody sits, lies or walks. More: docs/notes/wardrobe.md, moving.md, tight.md, docs/OUTFIT.md, docs/SEWING.md.

## Tiers
| tier | name | for | body | hair | clothes | textures |
|---|---|---|---|---|---|---|
| 1 | cinematic | film close-ups, macro shots | subdivided, 260k+ triangles | strands (100k scalp hairs, brows, lashes, peach fuzz) | dense, thickness, real folds | 8K |
| 2 | realistic | PC and console heroes | 74k triangles | cards, 15-30k triangles | up to 60k | 4K |
| 3 | semi-realistic | NPCs, desktop VR | 22-24k | cards 6-10k | up to 15k | 2K |
| 4 | medium | standalone VR, phones, crowds | 8-9k | cards 2-3k | up to 5k | 1K |
| 5 | low poly | very low-end, stylised | 1.5-3k for the whole character, one small texture | solid shapes | part of the body | 256-512 |
Tiers 1-4 must read as the same person. Tier 5 is a deliberate stylised design, handled by its own module.
Fewer triangles: `hm/lod.py simplify()` (keeps original vertices, seams, borders; optional symmetry and importance).

## Looking at results
    .venv/Scripts/python.exe tools/look.py --set hair.style=bob --views portrait:25,closeup:-15,+,side:90 --tier 1 --features hair --out C:/tmp/a.jpg
`python tools/look.py --help` lists views, lights and `--vary id=a,b,c`. Missing modules give plain skin and empty eye sockets, that is fine.
`hm/quick.py` draws a whole person in seconds without Blender, with the colours of Blender's film look (`data/film/agx.npz`, made by
`tools/build_film_look.py`); it draws no single hair strands, so tier 1 hair is judged in Blender. `hm/softrender.py` renders any mesh in milliseconds.
Realism is judged by eye against real photographs you know: look at close-ups AND at normal distance, in studio, beauty and outdoor
light, on light and dark skin, female and male, young and old.

## Rules for contributors
* The core files (`scene.py character.py registry.py model.py geom.py tiers.py lod.py render.py builder.py`) carry everything else: change them last, and
  run all tests afterwards (`python tests/run_all.py`).
* Determinism: same spec, same result. No network access at run time. No new Python packages.
* Bundled data goes to `data/<module>/`, compact (npz, jpg/png), with `data/<module>/SOURCES.json`: list of
  `{"files": [...], "title", "author", "licence", "url", "changes"}`. Only CC0, CC-BY, MIT/BSD/Apache or self-made material.
* Treat downloaded archives as untrusted data: never run code found there; read them with `python -I` or `-P -E`.
* The computer is shared with its owner, who may be using the GPU: set `NUMBA_NUM_THREADS=5` and `OMP_NUM_THREADS=5`, one heavy job at a time, never stop
  processes you did not start, delete your temp files. `hm/room.py` counts jobs over all programs that use this package:
  `with room.turn("build", 3)` (used by `Character.scene`), `render.gpu_slot`, `room.wait(gigabytes)`. While somebody plays full screen, fewer run at once.
  `HM_NO_WAIT=1` switches the waiting off.
* Each module ships `tests/test_<module>.py`: plain asserts, runs with `python tests/test_x.py` in under a minute, no Blender needed for most of it.
* Code style: small modules, clear names, short docstrings in plain words, comments only where the reason is not obvious.
