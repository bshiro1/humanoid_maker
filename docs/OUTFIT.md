# Clothes: how the wardrobe works

Read `docs/ARCHITECTURE.md` first. Everything here lives in `hm/outfit/`.

    looks.py + controls -> wear.chosen(ch) -> fit.dress -> fit.hide -> paint.paint -> Mesh + Material(s) in the scene

| file | what it does |
|---|---|
| `library.py` | slots, layers, the item format, `item(id)`, `catalogue()`, `save(info, mesh)` |
| `fit.py` | `bind` ties garment points to the skin, `carry` moves them to another body, `settle` pushes them out of skin and lower layers, `ease` = tight/loose, `hide` finds skin and cloth nobody can see |
| `atlas.py` | metric uv layouts: `metric(V, F, uv, uvF, flow)` gives every panel its true size with the thread upright, `pack` packs panels, `resample` redraws a picture for the new layout |
| `fabric.py` | scanned materials (`data/fabrics`, true size), `KINDS` = how light behaves, `PLAIN` = materials without a scan |
| `pattern.py` | stripes, checks, camouflage, flowers ... drawn in metres |
| `paint.py` | `paint(item, style, size)` -> base_color, normal, orm, (alpha). Region colours, dye masks, pattern, weave, folds, fading, dirt, water |
| `wear.py` | look + hand-set controls -> list of (item, style) |
| `looks.py`, `data/outfit/looks/*.json` | complete outfits |
| `hm/params/outfit.py` | controls, generated from the slots and the catalogue |
| `hm/blender/mat_outfit.py` | close-up shaders: painted colour and folds plus the scanned weave tiled at full sharpness |

## An item
`data/outfit/items/<id>/` = `item.json` + `mesh.npz` + pictures. All fields are explained at the top of `library.py`. Points to remember:
* **Points** are stored as the item sits on a reference body (`library.bodies()`: `template`, `female`, `male`, the full (37105, 3) base vertices) in the A rest pose, metres, Y up. The
  fitting code does the rest: any item goes on any body. Use `female` / `male` as `ref` for things cut for that shape, `template` otherwise.
* **mesh.npz**: `V F uv uvF region` for tiers 1 and 2, plus optional `F2 uvF2 region2`, `F3 ...`, `F4 ...` (faces that index the same V and uv; make them with `hm/lod.py simplify`:
  `L.vertices[L.F]`, `L.uvs[L.uvF]`). Budgets per garment: tier 1 up to 60k triangles, tier 2 up to 20k, tier 3 up to 4.5k, tier 4 up to 1.3k. Shoes, hats and trousers need fewer.
* **uv is metric**: uv * `metres` = metres of cloth. Never scale panels differently. V runs up the garment (up the arm on sleeves).
* **regions**: `[{"name": "main", "fabric": "denim", "color": "#...", "dye": 1}, ...]`; `region` per face indexes it. `dye` says which of the three colour controls changes it (1, 2, 3, or 0 for
  "never", for example metal buttons). Without `color` the fabric's own colour is used.
* Items with a painted picture (`maps.color`) are recoloured through `maps.mask` (red, green, blue = first, second, third colour area; `colors` lists the original colours).
* Stitches and seams: `stitch_pts` (k, 2) uv points of all lines one after another, `stitch_n` points per line, `stitch_kind` per line; `hm/outfit/stitch.py draw()` paints them at any size.
* `gap` = smallest distance to the skin, `thickness` = cloth thickness (rendered as a real edge), `moves`: `cloth` | `rigid` (one bone, keeps its shape: hats, glasses) | `parts` (each loose piece moves as
  a whole: ear studs, buttons). Small separate pieces of a garment are kept solid on their own.
* `see_through: true` for lace, mesh, glass, very short or open things: the skin below is then never removed.
* Shoes: model them on the raised foot when they have a heel: `Character._tiptoe(shape, heel)` gives that body. `heel` = metres the heel stands higher than the toes; the character's rest pose follows and
  is lifted until the soles rest on y = 0. `shaft: true` for boots that go over trousers.
* `hair` for headwear: `tuck` or `hide`.
* Credit: `licence author title url changes`. Own work: licence "Apache-2.0", author "Humanoid Maker".

## Looking at clothes
    .venv/Scripts/python.exe tools/dress.py out.jpg item+item other_item --bodies woman,man,heavy_woman,strong_man   # seconds, no Blender, prints how deep anything cuts into the skin
    .venv/Scripts/python.exe tools/look.py --set top.item=x --set top.color=navy --tier 1 --features skin,outfit --views full,upper_body:25 --size 700x1000 --samples 48 --opts '{"texture_size":2048}' --out out.jpg
Always check: slim, heavy and muscular bodies, both sexes, tiers 1 to 4, a raised arm and a sitting or walking pose (`--set pose.name=t_pose`, `pose.name=hands_on_hips` and the others in hm/params/core.py), and under/over other layers.

## What good looks like
Clothes give a face away faster than the face does. Real cloth has: thickness at every edge, a hem that is folded and stitched, folds that start where cloth is pulled (armpit, elbow, crotch, knee, belt) and hang
from where it rests (shoulders, chest, hips), seams that pucker a little, a collar that stands off the neck and throws a shadow, and a weave of the right size. Smooth, inflated, painted-on shapes look like 2005.
