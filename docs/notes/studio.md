# The studio (hm/studio, start_studio.*, tools/build_thumbs.py, tests/test_studio.py)

Start: double-click start_studio.bat, or `python -m hm.studio [--port 8765] [--no-browser] [--open SPEC] [--tier 2] [--fresh]`.

What exists
- hm/studio/live.py: the warm character. `Session.live` computes a new shape (20 ms) and moves every mesh that is there with it; two worker threads
  make stale parts again behind it (body, skin_head, eyes, outfit, hair, skin_body, mouth, nails, fantasy, shade; tier 5 is one part "figure"), newest wins;
  a third sharpens head and hair textures when the camera is near and nothing happens. What a part depends on = Param.affects + the controls it was
  seen reading. `Painter` cuts hm.skin.paint.paint at the tattoo step and keeps the canvas before it, so make-up is quick.
- hm/studio/server.py: standard library web server on 127.0.0.1 with a token, `Studio` (undo, autosave to my_humanoids/.studio/session.json,
  open, save, random, mix, child, find, pictures, exports), jobs in a process of their own (job.py), long poll /api/news.
- "Animations" (key M): op_motions lists the clips, op_film makes a short film with api.film as a job; it lands under "Made" as .mp4 (or .webp without ffmpeg).
- hm/studio/lights.py: surroundings as half-float maps + one lamp with shadows. regions.py: which controls belong to which place on the body.
- hm/studio/web/: app.js (state, change, undo, keys), controls.js (left panel), gallery.js (right side), dialogs.js, view.js + shade.js (three.js r188,
  own skin, hair and cornea shading), net.js, vendor/ (three.js, MIT; only the import path in OrbitControls.js was changed).

Packet of /api/live and /api/news: 4 bytes length, JSON, raw arrays. Pictures: raw RGBA by content hash from /api/tex/<id>.
The view shows tier 2 meshes with 1K textures (2K near the face); tier 1 shows tier 2 meshes and says so.

Test like a user: headless Edge over the DevTools protocol (node has WebSocket built in); `window.studio = {view, S, change, doing}` helps scripts.

State on 23 Dec
- Works, tried in Edge like a user: sliders, search, numbers, reset, lock, undo/redo, galleries, presets, random, mix, child, all five tiers,
  click on the face, wireframe, save, dialogs, export of a glb.
- start_studio.bat finds .venv, then .python, then any Python 3.11+, and explains what to do when there is none. One studio per folder of characters:
  a second start opens the page of the first one (.studio/running.json).
- tests/test_studio.py: access rules, packets, live answers, saving, tiers, memory, jobs. It needs the computer for itself: with other heavy jobs next to it, it takes minutes.
- tools/build_thumbs.py: small pictures for the galleries; can be stopped and started again. Galleries without pictures show compact names.
  The first 37 pictures (first value of each control) came from a version that lost textures: run it once with --force.

Next: run tools/build_thumbs.py --force when the computer is free (about an hour), film picture with the camera of the view, large screens.
