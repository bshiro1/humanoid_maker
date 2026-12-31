# Notes: fabrics, prints, wear, cloth shading (builder's log)

Owns: hm/outfit/{fabric,pattern,paint,paint_kernels,prints,state,wear,fuzz}.py, hm/params/outfit.py, hm/blender/mat_outfit.py, tools/{build_fabrics,build_prints,fabric_made,fabric_yarn}.py, data/fabrics, data/prints, tests/test_outfit_paint.py

## What exists
* 105 fabrics (fabric.py KINDS / ABOUT / GROUPS; `tools/build_fabrics.py made [ids]`), 89 patterns (pattern.py), 70 graphics + 18 fonts + 6 print styles + 12 places (prints.py; `tools/build_prints.py patterns [names]`), 14 conditions (state.py), loose fibres (fuzz.py), close-up shaders (mat_outfit.py).
* rib_knit is a real 2x2 rib since 23 Dec; the old scan of that name is moss_knit. ABOUT "calm" takes colour specks out of scans of dyed yarn.
* wear.py: look + controls -> [(item, style)]. `_styled` makes the style, `_print` a print, `_carrier` finds the piece for a line of outfit.prints, `_socks` adds socks to closed shoes chosen by hand, `remarks(ch)` = wishes that cannot show and why,
  `said(text, piece)` = controls from a sentence ("ripped jeans", "tee with a wolf print on the back").
  Garments with holes or clear cloth are copied with info["see_through"], so fit.hide keeps the skin and the layers below. Base underwear never tears, and stays on under torn clothes. No tears between the legs.
* hm/params/outfit.py: outfit.<condition> for everything, <piece>.fade/torn/dirt (torn and dirt below 0 = this piece stays whole / clean), <piece>.print* and the list outfit.prints.
* paint._meet shifts panels so that stripes meet at side seams. paint._thread makes self-coloured sewing thread readable. prints._readable picks inks that can be read on the cloth.
* paint() works out dirt and body positions at 1024 (2048 for 4096 pictures).

## Traps
* No matrix product (@) in code that paint's thread pool runs: OpenBLAS locked up for good (all drawn patterns hung).
* data files are written to a new name and swapped (patterns.npz was cut in half once, which stopped every flowered garment).

## How to look
Scratch scripts used for this (not included): try.py + specs.py (contact sheets without Blender and without waiting for a turn), macro.py / m.sh (Blender close-ups; @neck @cuff @hem @waist find the garment themselves)

## Ideas left
stronger fuzz on silhouettes away from the neck (opts fuzz_focus), prints across gathered seams, coloured inks of dagger_rose
