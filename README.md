# Humanoid Maker

**Describe a person in plain words. Get a game-ready human.** Film close-ups, PC and console heroes, VR, phones and stylised low poly, from one description. Built so that AI agents can do all of it on their own.

![License: MIT](https://img.shields.io/badge/license-MIT-blue) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![Blender optional](https://img.shields.io/badge/Blender-optional-orange) ![Engines](https://img.shields.io/badge/engines-Unity%20%7C%20Unreal%20%7C%20Godot%20%7C%20three.js-green)

![Eight close-up faces made with Humanoid Maker](gallery/hero_faces.jpg)

```bash
humanoid make "tall old fisherman, weathered face, grey beard, navy sweater" --name Fisherman
humanoid look Fisherman --views portrait:20 full:20 --quick
humanoid export Fisherman --engine unity
```

On Windows type `./humanoid.bat`, on macOS and Linux `sh humanoid.sh`.

## Highlights

- **Five quality levels**, from a cinematic close-up model to a 1,500-triangle figure.
- **About 1,240 controls** for body, face, skin, eyes, hair, make-up and clothes.
- **660 garments and items**, about 590 complete outfits, 106 fabrics, 101 hairstyles.
- **30 fantasy and science-fiction peoples** and almost 80 kinds of animal people.
- **121 animations**, 77 poses, 64 moods, lip movement for English text.
- **Made for AI agents**: an MCP server, a command line with `--json`, and a Python API.
- **Exports** for Unity, Unreal, Godot, three.js, Babylon.js, Roblox, VRM and Blender.

## One sentence, one person

The text under each figure is (the start of) what was typed.

![24 characters, each with the description that made it](gallery/from_one_sentence.jpg)

## Close enough for a cutscene

Film quality uses single hair strands and needs Blender.

![A woman with long wavy hair, and a close-up of her eyes](gallery/film_close_up.jpg)

## Fantasy and science fiction

![Twenty beings: skeleton king, werewolf, troll, orc, alien, robot and more](gallery/fantasy_beings.jpg)

## Low poly

![The same kinds of beings as stylised low-poly figures](gallery/low_poly.jpg)

## Clothes, jobs and eras

![Soldiers, a firefighter, an astronaut, a knight, a samurai and other outfits](gallery/jobs_and_eras.jpg)

<details>
<summary>More: dresses, hair colours, poses</summary>

![Dresses and formal wear, front and back](gallery/dresses.jpg)

![Dyed hair colours](gallery/hair_colours.jpg)

![Characters in motion](gallery/animation_poses.jpg)

</details>

## In a game engine

Two scenes running in Godot, using exported characters:

![A village square in Godot with characters walking and talking](gallery/godot_village.jpg)

![Close-ups of three characters rendered in Godot](gallery/godot_close_ups.jpg)

Humanoid Maker's own preview next to the exported file in Godot:

![Six characters compared: own preview and Godot](gallery/preview_vs_godot.jpg)

## Test renders

Work-in-progress renders of characters placed in story scenes. The room sets are not part of this repository.

![Characters in dim interior scenes](gallery/test_renders_scenes.jpg)

## Install

The download is large (about 2 GB), mostly clothes and fabrics. You need [Git](https://git-scm.com) and Python 3.13. Python 3.11 and 3.12 also run the program, but the Blender features need 3.13, the version inside Blender 5.1.

**Windows** (PowerShell)

```powershell
git clone https://github.com/YOUR-NAME/humanoid-maker.git
cd humanoid-maker
py -3.13 -m venv .venv          # or: python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.\humanoid.bat doctor
.\humanoid.bat studio
```

**macOS and Linux** (less tested than Windows)

```bash
git clone https://github.com/YOUR-NAME/humanoid-maker.git
cd humanoid-maker
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
sh humanoid.sh doctor
sh humanoid.sh studio
```

[Blender](https://www.blender.org) 5.1 or newer is free and optional. It adds film-quality pictures and the FBX, .blend and Alembic formats. The studio, quick pictures, GLB and VRM work without it.

## Five levels of quality

| Tier | Made for | Triangles, dressed, with hair | Skin texture | Hair | Draw calls |
|---|---|---|---|---|---|
| 1 cinematic | trailers, film, close-ups | 260,000 and more | 8K, in game files 4K | about 100,000 strands (Blender, Alembic) | film |
| 2 realistic | heroes on PC and console | 115,000 to 200,000 | 4K | hair cards | about 20 |
| 3 semi-realistic | NPCs, VR avatars | 35,000 to 60,000 | 2K | hair cards | 7 to 9 |
| 4 medium | phones, standalone VR, crowds | 11,000 to 20,000 | 1K | few large cards | 3 |
| 5 low poly | stylised and very small figures | 1,500 to 3,000 | one of 512 | solid shapes | 1 |

Tiers 1 to 4 show the same person with the same skeleton, so they serve as levels of detail of each other. Tier 5 turns that person into a stylised figure with its own proportions and its own skeleton. Every tier has skin weights and facial expressions (52 ARKit shapes in tiers 1 to 4).

Exports: Unity, Unreal, Godot, three.js, Babylon.js, Roblox, VRM 1.0, Blender. Each with fitting bone names, rest pose and file format. [docs/ENGINES.md](docs/ENGINES.md) tells how a character gets into the engine, walks, looks at the player and speaks there; packages for Unity and Godot and pages for three.js and Babylon.js are in [engines/](engines).

## Use it from an AI

Any AI that speaks MCP can use it: copy the block from `.mcp.json.example` into the settings of the AI program (Claude Code: a file `.mcp.json` in the folder of the game) and put in the path of this folder. `./humanoid.bat doctor` prints the block with the right paths. So that the AI knows when and how to use it, give it [docs/skill/humanoid-maker](docs/skill/humanoid-maker/SKILL.md) as a skill, or paste that text into its rules.

| Tool | What it does |
|---|---|
| `create_humanoid` | makes a person from words and controls; answers with facts, a picture, and everything it did not understand |
| `edit_humanoid` | changes a person: "wider nose, red hair, take off the hat"; can undo |
| `view_humanoid` | takes pictures from any side, in eight lights; compares variants; puts several people side by side; cuts them out for dialogue boxes and icons |
| `animate_humanoid` | shows the person walking, fighting, sitting, dancing or speaking your words; 121 clips; also as a sprite sheet for 2D games |
| `find_options`, `explain_control` | search controls, clothes, hairstyles, make-up, poses, moods and more than 380 roles ("night guard", "tavern keeper") |
| `random_humanoids`, `mix_humanoids` | crowds with a theme; people between two people, children and siblings |
| `export_humanoid` | writes the game files, one person or several in one call; also words as clips with moving lips |
| `saved_humanoids`, `job_status` | keeps order; waits for slow work |

Descriptions may be sloppy: typing errors, slang, "no hat" and simple German or Spanish are read, and the answer says how.

The command line can do the same (every command understands `--json`), and so can Python (`from hm import api`). The manual for AIs is [docs/AI_GUIDE.md](docs/AI_GUIDE.md), the one for engines [docs/ENGINES.md](docs/ENGINES.md); [examples/](examples) has 25 people to start from, a small Godot scene with 16 people who walk, talk and look at each other (`examples/godot_village`) and a small game for the browser, one player and five villagers (`examples/web_village`); more than 160 finished people are built in (`./humanoid.bat list presets`).

**The cast of one game in its own folder**: set the environment variable `HM_HOME` to a folder of the game, and people, pictures and exports go there instead of `my_humanoids`. For an AI it is one more line in the MCP block: `"env": {"PYTHONPATH": "...", "HM_HOME": "C:/MyGame/people"}`; in PowerShell `$env:HM_HOME = "C:/MyGame/people"`, in Git Bash `export HM_HOME=C:/MyGame/people` before the commands.

## What can be changed

- **Body**: height, weight, muscle, build and more than 100 sliders for proportions and measurements.
- **Face**: about 200 sliders, from the bridge of the nose to the ear lobes; asymmetry; ancestry in any mixture; age from 18 to 100.
- **Skin**: tone, pores, freckles, moles, wrinkles, scars, bruises, sunburn, veins, sweat, dirt, tattoos, face paint.
- **Eyes, teeth, nails**: more than 40 eye colours, 18 contact lenses, crooked or missing teeth, nail shapes and varnish.
- **Hair**: 101 hairstyles, 27 beards, brows, lashes and body hair, any colour, grey, streaks.
- **Make-up**: 45 looks, or lipstick, liner, shadow, blush and glitter one by one.
- **Clothes**: about 660 garments, shoes, tools and accessories in 106 fabrics ("a velvet dress", "a tweed waistcoat") and 89 patterns, printed words, signs or your own picture, about 590 complete outfits from ancient Egypt to space, new or worn, clean, muddy or torn, recoloured as you like.
- **Other peoples**: 30 of them (elves, dwarves, orcs, goblins, trolls, vampires, zombies, demons, angels, fairies, lizard, dragon, cat, wolf and fox people, merfolk, aliens, androids, cyborgs, robots), each with its own face, skin, eyes, ears, and as many different individuals as you like; the animal people exist as almost 80 kinds of animal, from fox to raven.
- **Pose, mood and motion**: 77 poses, 64 moods, 121 animations that fit themselves to every body, lip movements for any English text.

## Honest limits

- **Wardrobe.** No list of clothes is complete. When you ask for something that is not there, the program says so and names the closest thing it has. 36 things can be held (swords, axes, a bow, shields, staffs, a few tools, a lantern, a guitar, a phone); for the props of your own game the hands of the exported skeleton have attachment points.
- **Quick pictures are previews.** They are right in shape and colour, but soft in hair and skin. Judge close-ups with film quality, which needs Blender and one to a few minutes for each picture.
- **Strand hair** exists in Blender and Alembic files only. In game files tier 1 has the finest body with the hair cards of tier 2.
- **Animations** are clips on a skeleton: cloth and long hair follow the bones and are not simulated. Hands do not know real furniture or doors.
- **Speed.** The first picture of a person takes 15 to 35 seconds, other views and changes of colour, hair or mood 1 to 10, other clothes or another body 15 to 30. The very first picture after installing takes about half a minute more, because the renderer is compiled once.
- **Only adults, only invented people.** No children, no nudity, no likenesses of real people, no brands.
- **Rough spots.** The lacing on the dirndl is unfinished (one test in `tests/test_worn.py` fails on it). Some long skirts and sitting poses let legs show through at the lower levels, and hair sometimes shows through hats.
- **Realism.** The top level is very detailed, but a careful viewer can still tell a close-up is computer made.

## Contributing

Issues and pull requests are welcome. Start with [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the note for the module in `docs/notes/`. Tests are plain scripts in `tests/`.

## License

[MIT](LICENSE) for Humanoid Maker's own code and content. Bundled work by others keeps its own license: see [NOTICE.md](NOTICE.md) and [CREDITS.md](CREDITS.md).

What you make is yours, also in games you sell. Where a character uses CC-BY material, name the authors listed in the `CREDITS.txt` that comes with the export.
