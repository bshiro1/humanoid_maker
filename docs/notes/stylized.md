# Tier 5: the designed low-poly character (hm/stylized, hm/params/stylized.py, tests/test_stylized.py)

One mesh, one material, one small texture (512 or 256), 300 to 4000 triangles, at most 4 bones per point, 51 face shapes.

    from hm.stylized import scene, crowd
    sc = scene(ch)                       # ch.scene(5) gives the same; options triangles=, texture_size=, posed=
    sc = crowd(ch, triangles=400)        # painted face, no expressions, same bones, 256 texture
    python tools/lowpoly_sheet.py out [--style chibi] [--budget 400] [--compare]     # 24 dressed people

`sc.meta["low_poly"]`: triangles, crowd, attitude, **body_height** (bare sole to top of the skull: exactly the height of the person times the size
of the design, 1.0 for adventure, heroic, slim) and **sole** (how far the shoe lifts the body). The highest point of the mesh is hair or hat.

## Files
- little.py: proportions of the six designs (`STYLES`), `Move` real body -> small body, `Little` the same character with small joints (exporters, cameras).
- template.py, body.py: the body as rings on the base model, hands, feet. head.py, facepaint.py: simplified head, eyes, face shapes, painted face.
- cap.py, hair.py: hair as cap, locks, shell, tail, bun, braids, crest. Strands are made once per hairstyle on the average head and moved (`strands`).
- wardrobe.py: `Cut` = what a garment covers and how far it stands off, measured with rays, `Look` = its few flat colours. No list of garments: new items work.
- dress.py: puts garments on (rows at hems, offsets, rims, small pictures for ties, stripes, laces), skirts, shoes, heels, trouser hems, masks, necklaces.
- things.py: rigid things (hats, helmets, wings, bags, guitar) reduced by few.py; glasses and earrings are drawn new.
- wings.py: feather and insect wings drawn new for few triangles (pointed feathers like roof tiles, short ones over them, a rounded arm; four leaves). Same place, size, spread and colour as hm/fantasy/wings.py.
- beings.py: colours of peoples (a grey-green skin becomes a clear green here), the leather nose of beasts as a small form, horns, tails and ears reduced from tier 4, robots.
- few.py: mesh reducer for flat colours (numba). lite.py: `thin` keeps any budget, `bake` paints the face for crowds, `outline`.
- figure.py: order of the work, `attitude` (resting expression), `measure` (exact height), `paint`, `output`. palette.py, mesh.py: texture and mesh kit.

## Rules
- Real sizes (metres, real head) until `Move`; the figure is scaled at the end so that the skin has the right height.
- Below 700 triangles (`figure.CROWD`) the face is a picture. Between 700 and the full design `thin` leaves the moving parts of the face alone.
- hm/lod.py `simplify` without uv does not reduce anything (its uv test refuses all moves): use few.simplify.

- Feelings are 1.5 to 2 times as strong as real ones (`head.GAIN`), a nose about three times as big or small as in life (`Face.__init__`, not for beasts); the automatic attitude uses .55 of its numbers.
- Build: how fat, thin or strong somebody is, is exaggerated in `body.shaped` (exponent .62 torso, .45 limbs).
- Two faces must never lie in one place, also not back to back: engines that draw both sides let them flicker (it looked like a dither pattern on the old wings).
- Hair and skull under a hat: `Hair._press` samples the flat faces, not only their points. Long loose hair gets two locks along the face (`Hair.frame`), else it reads as a hood.
- Whatever shows the picture of the face must be named "skin" in `kit.part` (`lite.thin`), else its coordinates point at the eye pictures.

## Next
- Lapels, pockets and collars are not shown yet; hands are simple blocks; very loose sleeves become plain tubes.

## Helmets, hats and masks (24 Dec, second look)

- A clear visor (`see_through` + `hair: inside` + a region of fabric `glass`) is left out at tier 5: the face is what one wants to see. Opaque visors stay, and the face then goes back behind them (`Figure.under_mask`, eyes included).
- `things._few` throws away planes of such a helmet that lie more than 3 cm (or a tenth of the item) from the real surface: the reduction closed the opening with a plane 3 cm before the middle of the head, and `under_mask` then pushed the whole face behind it. (Not for other hats: great helms and crowns lose good planes.)
- `Things.lift`: the brim of an open hat never hangs before the eyes; a helmet with a ring below the chin is not lifted.
- A balaclava is cloth, not a hat (`Figure.hooded`): no hair and no ears outside of it. `Dress._whole`: under a mask no single skin face is left below the nose, and the chin is always covered completely; the skin below the shell goes back .6 cm, because its quads are folded differently and cut through.
- Pale green is only made clearer when the skin is dark enough to be green on purpose (lightness below .70) and nothing is dead (`grave`, `drained`): bones stay bone coloured.
