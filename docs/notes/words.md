# Notes: how plain words become a person

For whoever changes hm/words.py, remarks.py, hear.py, animals.py, parts.py, dressed.py, details.py, aside.py, roles.py, needs.py, origins.py, facts.py or lexicon.py.
What a user may write is in docs/AI_GUIDE.md. After a change run `tests/test_hear.py test_words.py test_people.py test_requests.py test_prose.py` (all fast except prose).

## Order (words.describe_to_spec)
0. `remarks.hear` (hm/remarks.py): how an AI writes. Labels ("supervillain: 60s, bald"), how a garment is worn at this moment ("pushed up on her forehead", "fogged up"), other names for things, relatives of a saved person ("Anna's younger sister"), "the same outfit as Anna", old peoples. It only rewrites the text into words the steps below know, or sets a control and says so. `remarks.wish` does the same for a change and answers wishes that are no change of a person (export, camera, undo, voice); `remarks.keys` reads invented JSON keys. Add a line in one of its tables first when a sentence of an AI comes out wrong.
   Then `details.take` (hm/details.py) cuts coloured small parts out of the sentence ("with white soles", "gold buttons", "red lining") and leaves a note with a "detail". Which garment is worn is only known at the end: `details.settle`, called by `api.create` and `api.change`, colours its region or says that it has none.
1. `hear._prose`, `_bald_top`, `_level`: long prose is cut into facts, "level 3" and "low poly" become the tier.
   `origins.placed` takes "from Spain", "in Bangkok", "nubian" before typing errors are corrected (Spain became stains). A place decides the origin, never the clothes, unless it is a time as well.
2. `aside.take`: words about the picture ("cinematic lighting, 8k", "at sunset", "in a burning house") are left out; what somebody does ("waving", "kicks a ball") becomes a pose or a motion.
3. `animals.tidy`: "a tiger woman" -> "a tigerfolk woman", "a wolf girl" -> a human with ears and a tail, "a goat demon" -> "demon with goat horns", "an eagle warrior" -> "warrior" (a badge). `animals.dye`: "a red demon" -> the parameter "being color".
4. `hear.tidy`: hundreds of ways to say the same thing are turned into the one way the tables know ("with the hood up" -> "with a hood", "arms like tree trunks" -> "muscular arms"). Add a line here first; a new table is rarely needed.
5. `_people`: names, `_dress_code`, `roles.frame`, `roles.find` (339+ jobs in data/roles/roles.json with an age range, chance of a man, look per era), origins.
6. `_phrases_first` (`_patterned`: "a white dress with red dots" -> "a white and red polka dots dress"; `_prints`: pictures and words on a garment), `_fixed_first` (`set_phrases`; `_aged_machine`: a rusty robot), `_describe`: numbers, body, face, hair, clothes, make-up. Every word that nobody took ends in the warning "Not understood".

Changes to somebody who is there (`change(c, "make her older")`) go through `edit_to_params(text, has=values)`, which starts with `remarks.wish`, `details.take` and `animals.wish` ("make him green", "give her white fur"), then `_washed` ("wash him"), `_all_worn` ("make her clothes black"), `dressed.wish`. `along` moves what was said about a garment when it changes its slot; `api._unasked` keeps hair, beard and outfit that "auto" had chosen.

Clothes: `_clothes` -> `hear.worn` -> `_whole_outfit` / `_costume` -> `_prints` -> `_made` (materials) -> `pick` (one garment by its words, lexicon.py names the first choice) -> `_own_piece` -> `_wear`.

## After the words (needs.py, races.py)
`registry.resolve`: preset, exact controls, then plain words by their rank (`@macro(..., rank=)`: species 1, being color 1.5, ethnicity 2, occupation 2.5, skin 4, hair 5 ...), then `needs.switch_on`, then `races.settle`. What was asked for always wins.
`needs` gives a control its partner (a horn length switches horns on), chooses shoes and the rest to go with a named garment (`_company`, `_hinted`), dyes "all in black" (`_dye_all`), keeps the base underwear. An `outfit.look=auto` that a macro sets does not count as asked for.

What came out is told by `api.describe` with hm/facts.py (`being`, `special`, make-up, nails, face paint, dirt) and `api.worn` (second colours with the name of their part: "red tie", "white soles"). A new feature needs a line there, or an AI cannot check it without a picture.

## Times
`roles.era_in` finds a time (a year, "the forties", "victorian", "georgian" for 1600 to 1799); `roles.look(role, man, era)` takes `look@<era>` of the job. A job without clothes of its own for a time before 1900 gets the ordinary clothes of that time and a note (`words._LONG_AGO`), never those of today. "georgian" falls back on `look@pirate`. A gown "baroque", "rococo", "18th century" becomes the look lady_1700 in the colour that was said (`remarks._COURT_GOWN`).

## Rules that took long to find
- "Not a monk's habit but ..." and the other ways to say no are turned round first (`remarks._NOT_BUT`), or the word after "not" is taken as a wish.
- Broken horns and tusks: `remarks._snap` ("break his left horn", "give him whole horns"); the word is only read this way when a horn or tusk stands beside it.
- A picture on a shirt (a wolf) is not a coat of arms: heraldic prints lose points unless arms, crest, tabard, shield or knight is said (hm/outfit/wear.py `said`).
- Colour words are tags of some garments: left over in a sentence they must not choose clothes ("white soles" once put an apron on a man).
- Bare words vary by seed; the seed comes from the text, so the same words give the same person and another name another person.
- Species is read before colours: "a golden angel" is an angel in golden clothes, "a golden robot" has golden plates.
- `V.male`, `V.relative`, `V.notes.seed` inside a macro; `words._nested(params, V)` resolves again inside a role.
- "bat man", "cow girl", "horse boy", "cat lady" are people. "cow girl with horns" is not.
- Never answer with a stand-in that is something else (`lexicon.NO_STANDIN`): better a warning than a bow tie for a monocle.
- Closed helmets are left off when the face is described; hats of a role give way to a described hairstyle.
- All people are adults: ages under 18 are raised to 18 with a note.
- Words left out on purpose: names of real people, existing characters and brands.

## Generators
data/roles/*.json is written by a generator that is not part of the product; edit the JSON files directly and run `tests/test_requests.py every`.
tests/requests/*.txt: one request per line. Add a line whenever something came out wrong.

## The sayings of other AIs (hm/sayings.py, Dec 24, evening)
`clean()` runs before anything else (lists with bars, picture tags), `before()` rewrites a description (table RULES: pattern, replacement, controls, note), `wish()` rewrites a change, `flat_keys()` reads the JSON keys of other programs, `age_of` and `era_of` find what nobody said outright. A new way of writing goes there, and its sentence into tests/requests/found.txt.
`api.crowd` reads whole sentences too: "6 punks at a concert", "3 women and 2 men in a bar", "a wedding: bride, groom, two bridesmaids in green velvet dresses, a priest" (everybody gets a name of the list).

## Newer parts (Dec 24, noon)
- Order at the very start: `describe_to_spec` and `edit_to_params` are wrappers: `hands.take` (hm/hands.py) first takes out what is held, the old bodies are `_person_in_words` and `_change_in_words`.
- `remarks._genres` (table `_GENRES`) reads how people write for all kinds of games, `remarks._strands` coloured tips, streaks and roots. `origins.sex_of_sound`: a given name nobody knows (Vexra, Grimsson).
- `remarks._SHOPS`: "an Irish pub owner" keeps the word before the shop. Every pattern there has to match the whole word ("bar" is not the start of "barber shop").
- `words._folk_alone`: "a French florist with a bob"; `words._undone`: "open denim shirt" hangs over a T-shirt. When the sex changes, the height changes with it if none was asked for.
- A lone text under another name ("about", "summary", "params" as a text) is taken as the description.
- People of other lands: roles in data/roles/roles.json with outfits in data/outfit/looks/lands.json. Queens and warriors of Asia, Africa and the old world: `OF_RANK` in hm/dressed.py.
- A garment that only stands for a name ("tweed jacket", "leather coat", "puffer vest") also gets the cloth of that name: `words._made_of` with `lexicon.PASSES_FOR` (a wool beanie is knitted, steel armour is polished metal: no change).
- Bare chest: `hear._on_skin` finds the open garments that are named, so "a shirtless biker in a leather jacket" keeps the jacket; without a stated sex it is a man (`remarks.hear`).
- What goes under an open layer: `wear.UNDER` puts a shirt under a vest, waistcoat or cardigan over an everyday outfit that had a closed sweater there; `needs._company` gives a waistcoat a shirt, chinos and good shoes.
- tests/requests/found.txt: `shoes.fabric=` (nothing after the sign) means that nothing was chosen.
