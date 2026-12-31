# Humanoid Maker: guide for AIs

You describe a person, look at a picture, fix what is wrong and export files for a game engine. Nobody has to sit at the screen for it. The names below are the tools of the MCP server; the same on the command line and in Python is at the end.

## The loop

1. **Create** with `create_humanoid`. Say all you know in one call. What you leave out is chosen to fit age, sex, origin and build.
2. **Read `problems`.** It lists everything that was not understood or does not exist, with the nearest matches. No problems means that all of it arrived. The other notes: `warning` = something was not done or does not exist, `info` = what was decided for you, and the control that changes it. `facts` tells what came out: age, size, skin, hair, `being`, `special` (horns, metal arms, scars), `makeup`, and every garment with its colours and its control.
3. **Look** with `view_humanoid`. Never judge from the facts alone. First `full:20` and `portrait:20`, then `face`, then details.
4. **Fix** with `edit_humanoid`: two to five changes, then look again. `"undo": true` goes back one step. A passer-by is done after one or two rounds, a hero after five to ten.
5. **Search** with `find_options` when words are not enough ("droopy eyelids", "red evening dress"). Every hit has a `set` to copy. `explain_control` shows both ends of a slider or all options of a choice.
6. **Watch it move** with `animate_humanoid` when the character will be animated: `"motion": "walk"`, or `"says": "Halt! Who goes there?"`. The picture shows moments side by side. `"transparent": true` makes pictures for the game itself, without a background. Dialogue portraits, one frame for all moods and outfits, one file each: `view_humanoid` with `"views": ["upper_body:15"], "variants": [{"mood": "happy"}, {"label": "gala", "clothes": "red evening gown"}], "transparent": true, "size": [512, 640]`. A sprite sheet for a 2D game: `animate_humanoid` with `"motion": "idle, walk, run, jump, hurt, death", "transparent": true, "person_px": 160, "tier": 4` gives a PNG and a JSON that Phaser and PixiJS read.
7. **Export** with `export_humanoid` and read its warnings. `"animations": ["idle", "walk"]` puts clips into the files.

### Waiting

| Work | Seconds, about |
|---|---|
| searching, facts, a person or a change with `"picture": false` | 1 to 3 |
| the first picture of a person | 15 to 35 |
| the same person from other sides | 1 to 3 |
| after a change of colour, dirt, mood or pose | 4 to 10 |
| after other hair, other clothes, another size or age | 12 to 30 |
| a line-up of six people | 60 to 120 |
| an export: tier 4, tier 3, tier 2 | 25 to 40, 40 to 75, 80 to 130 |
| film quality, for each view | 60 to 240 |

On a computer that is busy with other work it can take twice as long. What takes longer than 40 seconds answers with a job number and `seconds_left`: call `job_status` with it, it waits for you. Meanwhile searches and people without pictures are answered at once.

**A whole cast** goes fastest like this: write everybody first (`"picture": false`), repair what `problems` says, then look at up to 12 of them in one picture: `view_humanoid` with `"name": "Frank, Evelyn, Walter"` (`"together": true` puts them close, as a family or a crew). After that only the weak ones need work.

## Describing a person

```json
{"name": "Mara Lindholm",
 "params": {
  "age": 47, "sex": "female", "ethnicity": "swedish", "height": "178 cm", "build": "athletic, broad shoulders",
  "skin": "weathered, freckles", "eyes": "pale grey", "nose": "long, slightly crooked", "jaw": "strong", "lips": "thin",
  "hair": "short messy blond with some grey", "scars": ["left cheek"],
  "clothes": {"layer": "navy sweater", "bottom": "black jeans", "shoes": "hiking boots"},
  "mood": "determined", "pose": "hands on hips",
  "wrinkles.forehead": 0.4, "cheekbones.prominence": 0.3}}
```

Words and exact controls can be mixed; an exact control wins over words. One sentence works too (`"description": "tall old fisherman, grey beard, navy sweater"`), but separate keys are read more surely. The keys of other programs are read as well: camelCase, `{"character": {...}}`, `{"clothing": {"upper": "...", "feet": "..."}}`, `"negative_prompt": "no hat"`, `"age": [30, 40]`.

- **A role says the most in one word**: "night guard", "tavern keeper", "SWAT officer", "ghost bride" bring typical age, build, hair and a whole outfit; everything you add yourself wins. `find_options` with `"kind": "roles"` lists about 380, from `"mariachi"` to `"grenadier guard"`, `"eras"` the times that go with them: "a barkeeper from the 1920s" wears the clothes of that time where they exist. An unknown profession becomes a civilian, and a note says so.
- **Whole character sheets and prose** can go into `description` as they are, with Markdown and "Please make an NPC for my game:" in front (of several people in one text only the first is made): "Age: 67. Role: night watchman. Hair: bald on top, grey sides. Backstory: ...", or "Marta is pushing sixty, built like an ox, her hair is tied back in a messy bun". What says nothing about the looks (backstory, voice, usual order) is left out and named in the notes.
- **No and not** are understood: "no hat", "without a beard", "not blond but black hair", "not tall". So are typing errors, slang and simple German or Spanish; the notes say how they were read.
- **Beings**: "an elf", "an orc woman", "a robot painted red", "a red dragonborn woman", "a white tiger man": the colour stands before the being, or in the parameter `"being color"`. "A tiger **woman**" is a person with the head and the coat of the animal, "a tiger **girl**" a human with its ears and tail; about 60 kinds of animals are known, frog, shark, insect, spider and slime people too, mixtures ("a wolf demon") and single features ("with hooves", "with eight eyes", "a broken tusk"). "An eagle warrior" is a human under a badge. What cannot be built (tentacles, four legs, a fish tail, wings instead of arms) comes back as a warning.
- **Words about the picture or the place** ("cinematic lighting, 8k, at sunset, in a forest") are left out. What somebody does ("waving", "sitting on a throne", "running") becomes a pose, and the note names the motion for the game.
- **Materials and small parts**: "leather corset", "silk dress", "fur coat", "gold jewellery"; "black boots with yellow laces", "navy coat with gold buttons", "cape with a red lining" (a note names a part that cannot have a colour of its own). A closed helmet or mask of an outfit is left off when you describe the face; the note tells how to put it on.
- **Parts of the body** are read inside a sentence too: "ram horns", "a metal left arm", "a wooden leg", "one blue eye and one brown eye", "covered in mud", "blood on her hands", "black tears", "grey temples", "balding".
- **"low poly", "chibi", "blocky", "cartoon"** make a small game figure, and the picture shows it like that (tier 5). Without such a word everybody is realistic.
- **In the hands**: "with a sword and a shield", "leaning on a cane", "a cup of coffee in her left hand". The slots `held` and `held_left` have 36 things: swords, axe, spear, bow, shields, staffs, pistol, rifle, torch, lantern, book, phone, tools, bags, flowers ... They are exported on the bone of the hand, and the fingers stay closed round them in every clip.
- **Origin and age**: without an origin, the name ("Yuki Tanaka", "Kenji Rodriguez"), the place, the eyes or chance decide, and a note says so; set `ethnicity` when it matters. The age is the one that people see: "45, looks ten years younger" becomes 35, never below 18.

| What | Write it like this |
|---|---|
| Age, sex, origin | `"age": 41` `"age": "late fifties"` `"sex": "female"` `"ethnicity": "half japanese half irish"` `"ethnicity": {"latin": 0.6, "european": 0.4}` |
| Body | `"height": "6'1"` `"weight": "82 kg"` `"bmi": 24` `"build": "burly"` `"build": "pear shaped"` `"muscle": 0.6` `"belly": "big"` `"shoulders": "broad"` `"legs": "long"` |
| Skin | `"skin": "tan, freckles"` `"skin": "deep brown, glowing"` `"skin": "porcelain"` `"wrinkles": "deep"` `"freckles": 0.6` |
| Face, part by part | `"face": "long and narrow"` `"nose": "wide, crooked"` `"lips": "full"` `"chin": "cleft"` `"cheekbones": "high"` `"ears": "big"` `"forehead": "high"` |
| Eyes, brows, lashes | `"eyes": "green, hooded"` `"left_eye": "blue"` `"eyebrows": "bushy"` `"lashes": "long"` |
| Hair and beard | `"hair": "long wavy red"` `"hair": "black bob with blue streaks"` `"hair": {"style": "mohawk", "color": "pink"}` `"beard": "short grey"` `"beard": "stubble"` |
| Make-up | `"makeup": "smoky eyes, red lips"` `"makeup": "none"` `"lipstick": "dark red matte"` `"eyeliner": "winged"` `"nails": "long red almond"` |
| Marks | `"scars": ["left eyebrow", "cheek"]` `"tattoos": ["rose on the right forearm"]` `"bruises": ["jaw"]` `"face_paint": "war paint"` `"dirt": 0.4` `"sweat": 0.5` |
| Clothes | `"clothes": ["black hoodie", "blue jeans", "sneakers"]` `"dress": "red evening gown"` `"hat": "beanie"` `"glasses": "round"` `"shoes": "none"` |
| Ready outfits | `"outfit": "nurse"` `"outfit": "viking"` `"outfit": "business suit"` `"outfit.dirt": 0.5` |
| Outfits for an occasion | `"clothes": "elegant evening clothes"` `"clothes": "funeral clothes"` `"clothes": "warm winter clothes"` `"clothes": "dirty work clothes"` `"clothes": "traditional Indian clothes"`; they suit the time and the role: a medieval lady in elegant clothes gets a gown |
| Mood and pose | `"mood": "angry"` `"expression": "slight smile"` `"pose": "arms crossed"` `"held": "microphone"` |

When you edit, steps count from the present value: `"nose": "a bit wider"`, `"height": "+5 cm"`, `"age": "10 years older"`, `"nose.width": "+0.2"`, `"hair": "shorter"`. `"none"` takes things off. Everything you do not name stays.

Whole sentences work for changes too: "more wrinkles, fewer freckles", "5 cm taller and more muscular", "a bit less mud on the boots", "take off the hat", "undo". What is worn stays the same piece when only its colour or fit is named: "make the jacket dark red", "make the dress velvet", "make the coat suede, tan", "jeans black, shoes red", "the trousers are too big". Another kind of piece replaces it: "a leather jacket", "swap the jacket for a coat".

### Exact controls

About 1,200 controls have ids like `nose.width`, `hair.messiness`, `top.color`. The part before the point is the place, so ids can often be guessed; a wrong guess is answered with the right names.

- **Shape sliders** go from -1 to 1 and 0 is average. 0.15 is a nuance, 0.3 is clearly visible, 0.6 is striking, 1 is the edge of what exists. Two or three strong features make a character; ten strong ones make a caricature.
- **Amounts** go from 0 to 1: `wrinkles.amount`, `marks.dirt`, `hair.messiness`, `freckles.amount`.
- **Real units**: `body.height` in cm, `body.bmi`, `identity.age` in years (18 to 100).
- **Colours**: names or hex, `"top.color": "burgundy"`, `"hair.dye_color": "#3344aa"`.
- **Clothes** have a slot each: `top`, `bottom`, `dress`, `layer` (sweater, vest), `jacket`, `shoes`, `socks`, `hat`, `glasses`, `gloves`, `belt`, `neckwear`, `necklace`, `earrings`, `bracelet`, `watch`, `ring`, `piercing`, `mask`, `back`, `held`, `held_left`, `armor`; each with `.item`, `.color`, `.color2`, `.fabric`, `.pattern`, and `.fit` where it makes sense.
- **Details switch their main control on.** `"lipstick.liner_color"` alone also turns the liner on, and a note says so. An explicit 0 or "none" always wins.

### Names are faces

Every name is another face. The same words with the same name are always the same person; another `seed` or another name makes another one, and bare words ("a knight") then change age, face and beard too. Without a sex, a first name or a beard decides.

People can refer to each other: "Anna's younger sister, 19, blond plaits" has the face of that family, "a deckhand in the same outfit as Anna" wears her clothes. Create Anna first.

## Looking

| Views | |
|---|---|
| Person | `full` `upper_body` `portrait` `head` |
| Face | `face` `closeup` `eyes` `eye` `mouth` `nose` `cheek` `ear` `hair` |
| Body | `hands` `feet` `legs` |

Turn the camera with degrees or a word: `portrait:35`, `full:side`, `full:back`, `closeup:-15:10` (second number: from above). Three-quarter views (20 to 40) show a face far better than the front.

Light: `studio` (default, neutral), `beauty` (soft), `dramatic` (shows the shape of the face), `outdoor`, `overcast`, `forest`, `night_city`, `flat` (colours without shadows).

Quality `preview` takes seconds and is right for shape, colour, clothes and expression. `film` is path traced with single hair strands and takes one to a few minutes: use it before you judge skin, eyes and hair up close, and for final pictures. `variants` compares up to 8 changes in one picture without saving them:

```json
{"tool": "view_humanoid", "arguments": {"name": "Mara Lindholm", "views": ["portrait:20"], "variants": [{"hair": "bob"}, {"hair": "ponytail"}, {"hair": "crew cut"}]}}
```

### How to judge

Go from large to small, and compare with the wish, not with your taste: 1. silhouette, height, weight, posture; 2. age and origin; 3. the two or three features that make this face; 4. expression and gaze; 5. hair outline and hairline; 6. clothes: fit, colours, anything that pokes through; 7. skin and eyes close up. Look at `full:back` once before you export.

| You see | Change |
|---|---|
| Could be anybody | `identity.distinct` 0.5, or two strong features (`nose.*`, `jaw.*`, `brow_ridge.*`, `eyes.*`) |
| Too perfect, like a doll | `identity.asymmetry` 0.4, `skin.blotchy` 0.3, `skin.texture` up, some `freckles.amount`, `moles.amount`, `wrinkles.expression` |
| Looks younger than the age | `face.age_effect` 1.3 (1 is normal: folds, jowls, lids, lips), `wrinkles.amount` +0.2, `hair.grey` |
| Looks older than the age | `face.age_effect` 0.6, `wrinkles.amount` -0.3, `skin.blotchy` down |
| Staring | `eyes.opening` -0.15, or a mood: "relaxed", "friendly" |
| Expression too strong or too weak | `expression.strength` (1 is normal) |
| Heavier or lighter than wanted | `weight` or `body.bmi` first, then `belly.size`, `face.fullness`, `arms.size` |
| Hair like a helmet | `hair.messiness` 0.3, `hair.flyaways` up, `hair.volume` down |
| Clothes look new | `outfit.dirt` 0.3, `outfit.fade` 0.4 |
| Make-up like a mask | `makeup.amount` 0.5, or `"makeup": "natural"` |

### In motion

121 clips fit themselves to every body, with feet that do not slide and hands that stay outside belly and coat: `find_options` with `"kind": "motions"` lists them. `animate_humanoid` shows one on your character, dressed, with hair and face; `"film": true` also writes an .mp4.
`"says"` moves the lips to any English words, with blinks and small nods.

```json
{"tool": "animate_humanoid", "arguments": {"name": "Mara Lindholm", "motion": "sword attack", "view": "full:40"}}
```

Look for cloth that cuts through a leg in wide steps and for hands inside a skirt or a bag. For the game: `"animations": ["starter"]` in `export_humanoid` is the set of 21 that most games need (idle, walk, jog, sprint, strafe, jump, crouch, talk, wave, sit, pick up, punch, hit, death).

## Tiers and engines

| Tier | For | Triangles, dressed | Skin texture | Surfaces (draw calls) |
|---|---|---|---|---|
| 1 cinematic | trailers, close-ups; hair strands in Blender and Alembic | 260,000 and more | 8K, in game files 4K | about 20 |
| 2 realistic | heroes on PC and console | 115,000 to 200,000 | 4K | about 20 |
| 3 semi-realistic | NPCs, VR avatars | 35,000 to 60,000 | 2K | 7 to 9 |
| 4 medium | phones, standalone VR, crowds | 11,000 to 20,000 | 1K | 3 |
| 5 low poly | stylised games, tiny figures | 1,500 to 3,000 | one of 512 | 1 |

At tiers 3 and 4 the clothes of a person are one mesh with one picture. For a game that takes a hat or a jacket off, `"options": {"merge": "none"}` keeps every garment as a mesh of its own (20 to 28 surfaces).

| `engine` | Files | Tiers written | Made for |
|---|---|---|---|
| `unity` | fbx | 2 3 4 | Humanoid avatar, T-pose |
| `unreal` | fbx | 2 3 4 | names of the UE mannequin, A-pose |
| `godot` | glb | 2 3 4 | humanoid bone names, T-pose |
| `vrm` | vrm | 3 | VRM 1.0: VRChat-like apps, VTubers |
| `three`, `babylon` | glb | 3 | web, Mixamo names, packed files; ask for tiers 3 and 4 in one file, for phones tier 4 alone |
| `roblox` | fbx | 4 | few bones, A-pose |
| `blender` | blend | 1 | materials and hair strands ready to render |
| `generic` | glb | 2 | everything else |

`"name": "Anna, Ben"` writes several people, each into a folder of its own. Export last: a long export (tiers 1 and 2) keeps every picture behind it waiting, so give those tiers a call of their own. `tiers` and `formats` override the table. Useful `options`: `rest_pose` "a" or "t", `naming`, `lods` "files" or "nodes", `merge` "none", `max_texture` 2048 (with `face_texture` 4096 for a face the camera comes near to), `texture_format` "webp" or "jpeg", `morphs` false (smaller files), `vrm_meta`. fbx, blend and abc need Blender; glb and vrm do not. Every export has 52 ARKit face shapes, attachment points for props and a `CREDITS.txt`: its names belong into the credits of the game.

**In the game**: [ENGINES.md](ENGINES.md) tells for each engine what to copy in and how the character then walks, changes its mood, looks at the player and speaks. Speech needs no clip in the file: `say("Halt!")` and `speak(voice)` of the packages for Unity, Godot and three.js move the lips. For Unreal, Blender and others `"options": {"says": "Halt! | Who goes there?"}` writes the clips `say_1` and `say_2` with lips, eyes and hands into the file. To copy from: a Godot scene with 16 people, `examples/godot_village`; a small browser game with a player and five villagers, `examples/web_village`.

**One folder for one game**: people, pictures and exports go to `my_humanoids` of the program, or to the folder in the environment variable `HM_HOME` (one more line under `"env"` in the MCP block: `"HM_HOME": "C:/MyGame/people"`). With `folder` an export goes straight into the project; many people can share one folder.

Tier 5 is a figure with its own proportions (`low_poly.style`), so it has its own skeleton and is always a file of its own; next to other tiers its joints, sockets and hit boxes stand under `low_poly` in the `.humanoid.json`. For the far distance of a realistic person take tier 4.

## Recipes

**Hero** (tier 1 or 2). Start from a clear idea with one contradiction, then work on the face for several rounds.

```json
{"name": "Commander Ilse Brandt",
 "params": {"age": 44, "sex": "female", "ethnicity": "german", "height": 177, "build": "athletic", "nose": "strong, slightly bent", "cheekbones": "high", "jaw": "square", "eyes": "steel grey, tired", "hair": "short dark brown undercut with grey", "scars": ["right eyebrow"], "outfit": "star pilot", "mood": "determined", "wrinkles.expression": 0.4, "identity.asymmetry": 0.35}}
```

**NPC crowd** (tiers 3 and 4). Let the tool invent them, look at the line-up, replace the weak ones with another seed, export each with tiers [3, 4].

```json
{"tool": "random_humanoids", "arguments": {"count": 8, "theme": "medieval village", "seed": 5, "picture": true}}
```

`"wishes": {"ethnicity": "japanese"}` moves the village to another country, `"like": "castle guard, chain mail, red cape"` makes a troop in one uniform. A theme is a place, a time or both: "street market in 1890", "harbour 1700", "army 1965", "hospital 1943", "roman street", "fantasy tavern", "station on mars", "football team", "restaurant kitchen", "refugee camp", "superheroes". Without a time it is today. A whole sentence works too: "10 zombies in office clothes", "4 mercenaries in blackened steel armour, one woman", "a wedding: bride, groom, two bridesmaids in green velvet dresses, a priest" (behind a colon every person is made as you name him). The answer says in `theme_read_as` how the words were taken.

**VR avatar** (tier 3, `"engine": "vrm"`). Friendly neutral mood, clear eyes, no long loose cloth; name the author in the options.

```json
{"name": "Avatar Mika",
 "params": {"age": 23, "sex": "female", "ethnicity": "japanese", "hair": "pastel pink long bob", "eyes": "violet", "eyes.size": 0.3, "makeup": "k-beauty", "clothes": ["white hoodie", "black jeans", "high top sneakers"], "mood": "friendly"}}
```

```json
{"tool": "export_humanoid", "arguments": {"name": "Avatar Mika", "engine": "vrm", "options": {"max_texture": 2048, "vrm_meta": {"authors": ["Your studio"]}}}}
```

**Low poly game** (tier 5). The `low_poly.*` controls shape the figure: `low_poly.style` is adventure, heroic, slim, chibi, blocky or toy. Look at it with `"tier": 5`. Keep colours bold: small features disappear.

```json
{"name": "Forest Ranger",
 "params": {"sex": "female", "age": 24, "hair": "ginger ponytail", "clothes": ["green tunic", "brown leggings", "brown boots"], "low_poly.style": "chibi", "low_poly.head_size": 0.4}}
```

**Villain.** Menace comes from calm, not from grimaces: hollow cheeks, a strong brow, thin lips, pale eyes, a tidy look, `dramatic` light. Contempt or a cold smile reads better than rage.

```json
{"name": "Director Hale",
 "params": {"age": 55, "sex": "male", "build": "slim", "height": 187, "hair": "slicked back grey", "eyes": "ice blue", "cheekbones": "high", "cheeks.hollow": 0.5, "brow_ridge.size": 0.3, "lips": "thin", "nose": "aquiline", "clothes": {"dress": "black suit", "shoes": "oxford shoes"}, "mood": "contempt", "pose": "hands behind back"}}
```

**Old person.** Set the age first: skin, folds, lids, lips, posture, hair, ears and nose follow by themselves. Add what this life left behind instead of turning up all wrinkles.

```json
{"name": "Grandmother Odile",
 "params": {"age": 81, "sex": "female", "height": 156, "hair": "white low bun", "eyes": "pale blue", "wrinkles.smile": 0.4, "marks.age_spots": 0.5, "posture": "stooped", "glasses": "round", "clothes": {"layer": "burgundy cardigan", "dress": "navy dress", "shoes": "loafers"}, "mood": "friendly"}}
```

More in `examples/` (25 files) and in the ready-made people (`find_options` with `"kind": "presets"`), which you can use as a start: `{"preset": "viking_astrid", "params": {"hair": "black"}}`.

## Without MCP

From the folder of the program: `./humanoid.bat` in PowerShell and Git Bash, `humanoid.bat` in cmd, `sh humanoid.sh` elsewhere.

| MCP tool | Command line | Python (`from hm import api`) |
|---|---|---|
| `create_humanoid` | `make "old fisherman, grey beard" --name Tom --json` | `ch = api.create({"name": "Tom", "params": {...}})`, `api.describe(ch)` |
| `edit_humanoid` | `make Tom --set nose=wider --set age=70 --json` | `ch = api.change(ch, "wider nose, red hat")` or `api.change(ch, {"nose.width": .4})`, `api.save(ch)` |
| `view_humanoid` | `look Tom --views portrait:20 --quick`, `... --transparent -o tom.png` | `api.picture(ch, "tom.png", ["portrait:20"], tier=2, engine="quick", transparent=True)`, `api.versions(ch, ["happy", {"clothes": "red gown"}], folder)`, `api.together([ch, anna], "both.png")` |
| `animate_humanoid` | `film Tom --motion walk -o walk.mp4`, `film Tom --says "Hello!" -o hello.jpg` | `api.film(ch, "walk", "walk.mp4")`, `api.sprites(ch, "idle, walk, jump", "sheet.png", tall=160)` |
| `find_options` | `find red dress --kind clothes` | `api.find("red dress", kind="clothes")` |
| `explain_control` | `info nose.width` | `api.control("nose.width")` |
| `export_humanoid` | `export Tom --engine unity -o C:/Game/Assets/Tom` | `api.export(ch, folder, engine="unity")` |
| `random_humanoids` | `random -n 5 --theme tavern --seed 7` | `api.randomize(seed=7)`, `api.crowd(5, "tavern")` |
| `mix_humanoids` | `mix Anna Ben --amount 0.3` (or `--child`) | `api.mix(a, b, .3)`, `api.child(a, b)` |

Every command understands `--json`; `--strict` makes `make` fail when something was not understood. People are saved as small JSON files in `my_humanoids/characters`, pictures in `my_humanoids/pictures`, exports in `my_humanoids/exports`.

## What is not there

The answer says so in `problems` and makes the rest of the wish.

- Children: everybody is 18 or older, "a 12 year old girl" becomes 18. Underwear is always worn and the body below is a neutral mannequin: `"outfit": "none"` or "base body" gives exactly that, for clothes of your own.
- Real people, existing characters, brands: "looks like" somebody famous is left out, and a famous name is only a name. Describe the type instead ("weathered space captain, 50s").
- Extra or missing arms, legs and fingers. An eye patch hides a missing eye, small extra eyes on the forehead are there (`fantasy.extra_eyes`), and horns and tusks can be broken off.
- Some garments. The answer then names the closest one; take it, recolour it, change its `fabric` and `pattern`, or print on it: `top.print` ("skull", "wolf" ...), `top.print_text`, `top.print_image` for a picture of yours.
- Other things for the hands than those of the slot `held`. Poses such as `hammer` or `archery` show a tool of their own, in pictures only; exported skeletons have attachment points on the hands, belt and back for the props of your game.
- Cloth and long hair are not simulated in the clips: they follow the bones (exports for games have chains for the engine's spring bones).
- Animals and creatures without a human body. Peoples of fantasy and science fiction are there: `find_options` "orc", "elf", "robot", "wolf" ... Also "a skeleton king", "a lich", "a medusa" with living snakes, "a werewolf in the middle of the change"; not a see-through slime.
