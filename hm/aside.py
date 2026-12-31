"""What a sentence says besides the person: the picture ("cinematic lighting, 8k, white background"), the place ("in a dark street at night") and what somebody does
("waving at the camera", "holding a cup of coffee", "sitting on a bench"). Many AIs write their wishes like that, and words that mean no face and no clothes would otherwise
be taken for some: the colour of coffee for the skin, sharp focus for a sharp jaw. Poses become a pose for pictures; the rest is left out, and a note says so."""
from __future__ import annotations

import functools
import re

_THE = r"(?:(?:an?|the|his|her|their|my|your|some|one)\s+)?"
_GO_ON = r"(?![A-Za-z])(?=\s*(?:$|[,.;:!?)]|(?:and|with|in|at|on|to|while|who|that|through|across|like|under|by|near|for|as|his|her|their|toward|towards|down|around|outside|inside|from|wearing|dressed|holding|looking|against|over|behind|of)\b))"
_PLACE_ENDS = (r"(?![A-Za-z])(?=\s*(?:$|[,.;:!?)]|(?:and|with|without|in|at|on|to|while|when|where|who|that|which|through|across|like|under|by|near|for|as|his|her|their|he|she|they|toward|towards|down|around|outside|inside|from|against|over|behind|of|full|during|before|after|next|beside|between|is|are|has|have|or|but|so|then|dressed|lit|surrounded|covered|a|an|the)\b"
               r"|(?!clothing|building|evening|wedding|king|ring|string|painting)[a-z]+ing\b))")
_PLACE = ("street|streets|road|alley|alleyway|sidewalk|pavement|highway|field|meadow|hill|hilltop|cliff|cave|pub|bar|cafe|café|coffee shop|restaurant|diner|kitchen|bedroom|living room|bathroom|hallway|corridor|garage|classroom|library|museum|stage|arena|stadium|harbou?r|dock|pier|train|bus|"
          "subway|taxi|airport|elevator|swamp|river|riverbank|lake|waterfall|bridge|roof|rooftop|balcony|window|doorway|door|wall|fence|bench|chair|stool|sofa|couch|bed|table|counter|desk|campfire|fire|fireplace|tree|trees|garden|park|market|shop|store|mall|warehouse|basement|cell|graveyard|cemetery|"
          "ruins|carpet|rug|floor|ground|grass|sand|rock|rocks|stairs|steps|staircase|lamp post|railing|puddle|crowd|mirror|room|house|building|city street|town square|square|bus stop|parking lot|backyard|yard|porch|barn|stable|beach|shore|camera|viewer|audience|horizon|distance|sky|stars|zombies|enemies|monsters")
_NIGHT = "night|nighttime|dawn|dusk|sunset|sunrise|noon|midday|midnight|twilight"

_OF = re.compile(r"(?i)^\s*(?:(?:please|now)\s+)?(?:(?:create|make|generate|build|give me|i need|i want|draw|render|design|show me|imagine)\s+(?:me\s+)?)?(?:an?\s+|the\s+)?(?:[\w'/-]+,?\s+){0,5}?(?:photo(?:graph)?s?|portraits?|pictures?|images?|render(?:ing)?s?|shots?|close[- ]?ups?|headshots?|3d models?|models?|paintings?|drawings?|illustrations?|concept art|character (?:design|sheet|model|concept)s?|depictions?|views?|scans?|characters?|avatars?|figures?|busts?|humanoids?)\s+(?:of|for|showing|depicting)\s+(?=(?:an?|the|one|my|our)\s)")

_MADE = r"(?:unreal(?:\s+engine)?(?:\s*[456](?:\.\d+)?)?|ue ?[456]|unity(?:\s*(?:3d|engine|hdrp|urp|6|asset store))?|godot(?:\s+engine)?(?:\s*\d(?:\.\d+)?)?|blender|octane|v-?ray|corona render|maya|zbrush|substance painter|cryengine|metahuman|marmoset(?: toolbag)?|arnold|redshift|keyshot|cinema 4d|c4d|daz ?3?d?|character creator|roblox studio)"
_LIGHT = r"(?:cinematic|dynamic|studio|soft|softbox|dramatic|volumetric|rim|natural|warm|cold|cool|golden hour|neon|moody|rembrandt|harsh|hard|low[- ]key|high[- ]key|beauty|ambient|side|back|top|under|candle|street|day|sun|moon|global|overcast|professional|atmospheric|diffused|diffuse|bright|dim|dappled|beautiful|perfect|good|three[- ]point|bounce|key|fill|stage|spot)"
_STYLE = r"(?:anime|manga|pixar|disney|ghibli|dreamworks|comic(?: book)?|cartoon(?:ish)?|cel[- ]shaded|toon|claymation|stylised|stylized|hand[- ]painted|fortnite|overwatch|borderlands|minecraft|ps[1-5]|retro game|pixel art|chibi|semi[- ]realistic|documentary|editorial|fashion|film noir|national geographic|vogue|magazine|instagram|polaroid|vintage film)"
_PICTURE = tuple(re.compile(rf"(?i)(?:(?<=^)|(?<=[\s,.;(]))(?:{a})(?=$|[\s,.;:!?)])") for a in (
    r"(?:shot|captured|photographed|filmed|taken)\s+(?:on|with|by|using|in)\s+(?:an?\s+)?[\w-]+(?:\s+(?:film|camera|lens|alexa|studio|\d+\w*))?", rf"(?:(?:in\s+)?(?:the\s+)?(?:an?\s+)?){_STYLE}(?:[- ]like)?\s+(?:style|look|art|photo|aesthetic|photography|shoot)",
    rf"(?:(?:in|for|with|using|inside|like)\s+)?(?:the\s+)?(?:(?:made|modell?ed|rendered|created|built|sculpted|designed|animated|exported)\s+(?:in|with|for|by|on|using)\s+)(?:the\s+)?{_MADE}(?:\s+(?:render(?:er|ing)?|engine|style|quality|game|project))?",
    rf"(?:(?:in|for|with|using|inside|like)\s+)?(?:the\s+)?(?!maya\b|arnold\b|corona\b|unity\b(?!\s+(?:3d|engine|hdrp|urp|6|asset|game|project)))(?:{_MADE})(?:\s*(?:,\s*)?(?:render(?:er|ed|ing)?|engine|style|quality|game|project))?", r"(?:in|for|with|using)\s+unity",
    r"(?:(?:in|at)\s+)?(?:\d{1,2}k|uhd|hdr|full hd|4k uhd)(?:\s+(?:resolution|textures?|quality|render|uhd|hdr))?", r"(?:(?:in|at|with)\s+)?(?:very\s+|ultra\s+|super\s+)?high[- ]?res(?:olution)?(?:\s+(?:textures?|scan|photo|image|render))?", r"(?:with\s+)?(?:highly|ultra|extremely|super|very|intricately|insanely|hyper|incredibly|finely)[- ]?detailed(?:\s+(?:face|skin|textures?|eyes|hair|clothing|clothes|features|model|character|and realistic))?",
    r"(?:with\s+)?(?:intricate|fine|rich|lots of|high|sharp|crisp)\s+(?:details?|textures?)", r"(?:with\s+)?detailed(?:\s+(?:face|skin|textures?|features|model|character))", r"(?:in\s+)?(?:sharp|soft|tack sharp|perfect)\s+focus|tack sharp", r"(?:of\s+)?(?:the\s+)?(?:best|high|highest|top|premium|aaa|triple[- ]a|film|movie|cinema|studio|professional|ultra|cutscene|cinematic|good|great)[- ](?:quality|grade)", r"masterpiece|stunning (?:photo|image|render|visuals?)|aaa(?:\s+game)?|triple[- ]a",
    r"(?:an?\s+)?award[- ]winning(?:\s+(?:photo(?:graph(?:y)?)?|portrait|image|render))?", r"(?:trending|featured)\s+on\s+\w+|artstation(?:\s+hq)?|deviantart|behance", r"(?:raw\s+)?(?:photo|photograph|photography|photographic|image|picture)(?:\s+(?:style|quality|shoot))?|raw photo", r"(?:in\s+(?:an?\s+)?)?(?:photo|hyper|ultra|super|life|semi)[- ]?(?:real(?:istic|ism)?|like)(?:\s+(?:style|look|render|3d|skin))?", r"(?:very |extremely |totally |completely )?(?:realistic|lifelike|life-like|true to life)(?:\s+(?:style|look|render|3d|proportions|human))?",
    r"(?:in\s+)?(?:3d|cg|cgi)(?:\s+(?:model|render(?:ing)?|character|art|asset|scan|style|game))?|render|rendering", r"(?:game\s+)?concept(?:\s+(?:art|design))|character\s+(?:design|sheet|concept|art|model|reference|turnaround|asset)|turnaround|reference sheet|model sheet|digital\s+(?:art|painting)|splash art|key art|(?:game|3d)\s+asset|asset",
    r"cel[- ]shaded|toon[- ]shaded|manga|anime|editorial",
    r"(?:an?\s+)?(?:(?:extreme|medium|full|wide|long|low|high|dutch|upper|half|eye|cowboy|american|studio|waist|knee|chest|head|bust|big|beauty|hero|action|establishing|tight)[- ])*(?:(?:body|close[- ]?up|angle|level|up|length|and shoulders)[- ])?(?:shot|framing)", r"(?:an?\s+)?(?:extreme\s+|medium\s+|full\s+|facial\s+|cinematic\s+)?close[- ]?up(?:\s+(?:shot|portrait|photo|view|of (?:the|his|her) face|face))?", r"(?:an?\s+)?(?:[\w-]+\s+)?(?:portrait|headshot|head shot|mugshot|mug shot|selfie)(?:\s+(?:photo|photography|shot|style|orientation|mode|lens))?|full[- ]body(?:\s+(?:view|portrait|picture))?|full[- ]length|half[- ]body",
    r"(?:from\s+(?:the\s+)?|in\s+)?(?:front|side|back|rear|profile|three[- ]quarters?|3/4|isometric|top|bottom|orthographic|first[- ]person|third[- ]person|low angle|high angle)\s+view|from (?:the front|the side|behind|below|above)", r"(?:(?:with|on|using)\s+(?:an?\s+)?)?\d{2,3} ?mm(?:\s+(?:lens|film|photo(?:graphy)?|portrait))?|f/?\d(?:\.\d)?", r"(?:with\s+)?(?:shallow\s+)?(?:depth of field|dof)|bokeh|blurr(?:y|ed) background|film grain|lens flare|vignette|motion blur|wide[- ]angle(?:\s+lens)?|macro(?:\s+(?:lens|photo|photography|shot))?|telephoto",
    rf"(?:(?:with|in|under|and)\s+)?(?:{_LIGHT},?\s+)*{_LIGHT}[- ]?(?:lighting|lights?|lit|shadows|glow)(?!\s+(?:skin|hair|eyes|brown|blond|blonde|gr[ae]y|blue|green|armou?r|jacket|coat|dress|shirt|clothes|weight|build|colou?r))|(?:with\s+|and\s+)?lighting|backlit|sunlit|moonlit|candlelit|(?:at\s+|during\s+)?(?:golden|blue) hour|global illumination|ray[- ]?trac(?:ed|ing)|path[- ]?trac(?:ed|ing)|pbr(?:\s+(?:materials?|textures?))?|subsurface scattering|sss",
    r"(?:(?:on|against|with|in front of|over)\s+(?:an?\s+|the\s+|no\s+)?)(?:(?!on\b|against\b|with\b|in\b|and\b|a\b)[\w-]+\s+){0,3}?(?:background|backdrop|environment)", r"(?<=,)\s*(?:an?\s+|the\s+|no\s+)?(?:(?!on\b|against\b|with\b|in\b|and\b)[\w-]+\s+){0,3}?(?:background|backdrop)|isolated(?:\s+on\s+(?:white|black|grey|gray|transparent))?|transparent background",
    r"(?:game|vr|ar|mobile|production|animation|engine|print)[- ]?(?:ready|friendly|optimi[sz]ed|compatible)(?:\s+(?:model|asset|character|mesh))?|(?:fully\s+)?rigged(?:\s+and\s+animated)?|(?:low|high|mid|medium)[- ]?poly(?:gon)?(?:\s+(?:count|model|character|mesh|style|art))?|optimi[sz]ed(?:\s+for\s+(?:games?|mobile|vr|web))?|clean topology|good topology|good silhouette|(?:with\s+)?(?:4k\s+|high quality\s+)?textures|lod\s*\d?|\d+k? (?:polys|polygons|triangles|tris)",
    r"(?:for|in|from)\s+(?:an?\s+|my\s+|our\s+|the\s+|this\s+)?(?:next[- ]gen\s+|aaa\s+)?(?:vr|ar|mobile|pc|console|web|browser|ps5|xbox|switch|steam)(?:\s+(?:games?|headsets?|platforms?|projects?))?", r"(?<=female )lead(?: character| role)?|(?<=male )lead(?: character| role)?", r"side character|supporting character|background character|(?:playable|non[- ]playable|game|video game|human|humanoid|original|single)\s+character|npc|oc",
    r"(?:with\s+)?(?:an?\s+)?(?:(?:hard|easy|rough|tough|dark|troubled|tragic|mysterious|difficult|long|sad|good|rich|secret|criminal|military)\s+)+(?:past|life|backstory|childhood|history|story|secret)|with (?:an?\s+)?(?:backstory|past|secret|story)|who (?:has|have) seen (?:a lot|too much|it all|better days|things)|(?:who\s+)?(?:loves?|likes?|hates?|enjoys?|fears?)\s+(?:(?:her|his|their|the)\s+)?(?:cats?|dogs?|animals?|music|books?|money|nature|people|children|cooking|the sea|war|magic|food|coffee|football|crowds|fire|her job|his job|their job)",
    r"from (?:an?\s+)?(?:rich|poor|wealthy|noble|large|small|broken|good)\s+family", r"no (?:text|watermark|logo|blur|background|people|props)|without (?:text|watermark|props|background)|uncropped|centered|centred|symmetrical composition|composition|--?\w+ [\d:.]+"))

_WHEN = re.compile(rf"(?i)\s*(?:,\s*)?\b(?:(?:late |early |deep )?(?:at|by|before|after|around|during|in the middle of the|into the)\s+(?:the\s+)?(?:{_NIGHT})|in the (?:early |late )?(?:morning|evening|afternoon|dark|darkness|shadows|sun|sunlight|sunshine|fog|mist|wind|moonlight|daylight|smoke|heat|night|spotlight|distance|background|foreground)|(?:during|by|in) (?:the )?(?:day|daytime|daylight|broad daylight)|under (?:the |a )?(?:moonlight|moon|stars|full moon|sun|street ?lights?|starry sky|blue sky|night sky|spotlight|lamp|lantern)|on an? (?:\w+ )?(?:day|night|morning|evening|afternoon))\b(?!\s+(?:wear|clothes|outfit|dress|gown|suit|shift|guard|watch|elf|elves|creature|witch))")
_WHERE = re.compile(rf"(?i)\s*\b(?:standing |posing |waiting |resting |leaning |hanging out |lost |alone |working |living |set )*(?:in|on|at|inside|outside|near|under|beside|by|next to|behind|against|through|down|across|along|over|around|towards?|away from|into|off into|from|up)\s+{_THE}(?:(?:dark|busy|crowded|empty|rainy|wet|snowy|foggy|sunny|quiet|narrow|old|small|big|wooden|stone|brick|dirty|dusty|city|park|main|green|cold|neon|lit|night|white|black|open|burning|ruined|abandoned|local|train|bus|snow covered|cobbled|cobblestone|tall|short|long|back|front)[- ]?\s*){{0,3}}(?:{_PLACE})\b{_PLACE_ENDS}")
_MOUNT = re.compile(r"(?i)\s*\b(?:riding(?: on)?|on|astride)\s+(?:an?|his|her|their|the)\s+(?:\w+\s+){0,2}?(horse|pony|donkey|camel|motorcycle|motorbike|scooter|bicycle|dragon|wolf|unicorn|elephant|griffin|horseback)\b(?!\s+(?:shirt|print|tattoo|mask|jacket|outfit))")
_DOING = re.compile(r"(?i)\s*\b(?:and\s+)?(?:is\s+)?(?:smoking(?:\s+(?:an?|his|her)\s+(?:cigarette|cigar|pipe))?|cooking(?:\s+(?:dinner|a meal|food))?|eating(?:\s+(?:an?\s+)?\w+)?|playing (?:cards|chess|football|the piano|piano|violin|drums|video games)|talking(?!\s+on\s+(?:the|his|her|their|a)\s+(?:cell\s*|mobile\s*)?phone)(?:\s+to\s+\w+(?:\s+\w+)?)?|speaking|whispering|working(?=\s*(?:$|[,.;]))|relaxing|resting|waiting(?:\s+for\s+\w+(?:\s+\w+)?)?|posing(?:\s+for\s+\w+(?:\s+\w+){0,2})?|breathing (?:heavily|hard)|minding (?:his|her) own business)(?=\s*(?:$|[,.;]|(?:and|with|in|at|on|while|wearing)\b))")
_FRONT = re.compile(r"(?i)\s*\b(?:in front|in the middle|on top|at the edge|at the entrance|on the edge|in the heart|outside) of (?=(?:an?|the|his|her)\b)")

_LOOK_AT = re.compile(rf"(?i)\s*\b(?:and\s+)?(?:(?:is|are)\s+)?(?:(?:look(?:ing|s)?|star(?:ing|es?)|gaz(?:ing|es?)|glanc(?:ing|es?)|smil(?:ing|es)(?=\s+at)|facing|faces|glar(?:ing|es)(?=\s+at)|grinning(?=\s+at))\s*(?:straight|directly|right|calmly|intensely|softly)?\s*(?:at|into|toward|towards|to)?\s+(?:the\s+)?(?:camera|viewer|lens|player|audience|front|forward|forwards|us|you|me)|(?:making|with|direct|strong)\s+(?:direct\s+)?eye contact)\b(?:\s+with\s+the\s+(?:camera|viewer))?")
_AWAY = re.compile(r"(?i)\s*\b(?:and\s+)?(?:is\s+)?(?:look(?:ing|s)?|gaz(?:ing|es?)|star(?:ing|es?)|glanc(?:ing|es?))\s+(?:away|off(?:\s+(?:to\s+the\s+side|into\s+the\s+distance|camera))?|into\s+the\s+distance|to\s+the\s+side|sideways|aside|out\s+(?:of\s+)?(?:the|a)\s+window|at\s+the\s+(?:horizon|sky|stars))\b")
_FACING = re.compile(r"(?i)\s*\b(?:facing|turned|turning)\s+(?:to\s+the\s+)?(left|right|sideways|away)\b")

_CAN = r"(?:(?:and|is|are|while|who is|who|caught|busy|currently|shown|seen|posing|posed|mid[- ])\s*)*"
_HOLD = r"(?:holding(?: up)?|carrying|gripping|clutching|wielding|with|raising|brandishing|using|aiming|pointing|swinging|drawing|lifting|has|grabbing|playing with)"
_ON_WHAT = rf"(?:\s+(?:at|to|on|onto|down|through|across|along|into|in|near|by|toward|towards|from|around|over|under|against|with|up|for|away from)\s+{_THE}(?:[\w-]+\s+)?(?:{_PLACE}|friend|friends|someone|somebody|you|us|player|enemy|zombie|god|king|queen|music|knees|knee))?"


def _a(pattern, pose, then=_GO_ON):
    return re.compile(rf"(?i)\s*\b{_CAN}(?:{pattern}){then}"), pose


@functools.lru_cache(maxsize=1)
def deeds():
    """What somebody does -> the pose that shows it. The first that fits counts."""
    ids = set(_poses())
    arms = r"(?:(?:his|her|their|the|both)\s+)?"
    T = (
        _a(rf"(?:standing\s+)?(?:with\s+)?{arms}(?:arms|arms are)\s+(?:crossed|folded)(?:\s+(?:over|in front of|across)\s+(?:(?:his|her|their|the)\s+)?chest)?|(?:standing\s+)?(?:with\s+)?(?:crossed|folded)\s+arms|(?:standing\s+)?crossing\s+{arms}arms", "arms_crossed"),
        _a(rf"(?:standing\s+)?(?:with\s+)?{arms}hands?\s+(?:deep\s+)?in\s+{arms}pockets?", "hands_in_pockets"), _a(rf"(?:standing\s+)?(?:with\s+)?{arms}(?:hands|arms)\s+(?:clasped\s+|folded\s+|held\s+)?behind\s+{arms}back", "hands_behind_back"),
        _a(rf"(?:standing\s+)?(?:with\s+)?{arms}hands\s+on\s+{arms}(?:hips|waist)|(?:standing\s+)?(?:with\s+)?(?:arms\s+)?akimbo", "hands_on_hips"), _a(rf"(?:standing\s+)?(?:with\s+)?(?:one|a|his|her|their)\s+hand\s+on\s+(?:(?:his|her|their|the|one)\s+)?(?:hip|waist)", "one_hand_on_hip"),
        _a(rf"(?:standing\s+)?(?:with\s+)?{arms}hands\s+(?:clasped|folded)(?:\s+(?:in front(?: of (?:him|her|them))?|together))?", "hands_clasped"), _a(rf"(?:with\s+)?(?:one\s+|a\s+|his\s+|her\s+)?hand\s+(?:on|over)\s+{arms}heart|hand on (?:his |her )?chest", "heart_hand"),
        _a(rf"(?:with\s+)?(?:his|her|a|one)?\s*hand\s+(?:on|under)\s+(?:his|her|the)\s+chin|resting (?:his|her) chin on (?:his|her) hand|in thought|deep in thought|thinking(?:\s+(?:about|of)\s+(?:\w+\s+)?\w+)?|pondering|contemplating|stroking (?:his|her) (?:chin|beard)", "thinking"), _a(rf"(?:running|with)\s+(?:a\s+|his\s+|her\s+)?(?:hand|fingers)\s+(?:in|through)\s+(?:his|her|their)\s+hair", "hand_in_hair"),
        _a(rf"(?:with\s+)?(?:his|her|a)?\s*(?:head|face)\s+(?:buried\s+)?in\s+(?:his|her|their)\s+hands?|facepalm(?:ing|s)?|covering\s+(?:his|her|their)\s+face", "facepalm"), _a(r"(?:giving\s+(?:a|the|two)\s+)?thumbs?[- ]up", "thumbs_up"), _a(rf"(?:with\s+)?(?:open|outstretched|wide open|spread)\s+arms|(?:with\s+)?{arms}arms\s+(?:wide\s+)?(?:open|outstretched|spread|wide)", "arms_open"),
        _a(r"look(?:ing|s)?\s+(?:back\s+)?over\s+(?:(?:his|her|their|the|one)\s+)?shoulder|looking back", "look_back"), _a(r"(?:standing\s+)?(?:at|to)\s+attention", "attention"), _a(r"salut(?:ing|es)", "salute"), _a(r"(?:in\s+(?:an?\s+)?|striking (?:an?\s+)?|with (?:an?\s+)?)?(?:heroic|hero|superhero|power|victory|epic)\s+(?:pose|stance|landing)", "hero"),
        _a(r"(?:in\s+(?:an?\s+)?|striking (?:an?\s+)?|with (?:an?\s+)?)?(?:action|dynamic|fighting|combat|battle|fight|martial arts|boxing|defensive|ready)\s+(?:pose|stance|position)|ready to fight|with (?:raised|clenched) fists|fists (?:raised|up|clenched)", "fists"), _a(r"(?:in\s+(?:an?\s+)?|with (?:an?\s+)?)?(?:idle|neutral|relaxed|natural|casual|standing|normal|default|simple)\s+(?:pose|stance|position|standing)", "relaxed"),
        _a(r"(?:in\s+(?:an?\s+)?)?(?:fashion|model|modelling|modeling|elegant|sexy|confident|feminine|runway|catwalk)\s+(?:pose|stance)", "contrapposto"), _a(r"(?:in\s+(?:an?\s+)?|the\s+)?t[- ]?pose", "t_pose"), _a(r"(?:in\s+(?:an?\s+)?|the\s+)?a[- ]pose", "a_pose"),
        _a(rf"(?:(?:talking|speaking|calling|chatting)\s+on\s+(?:the|his|her|their|a)|(?<!texting )(?<!typing )(?<!scrolling )(?<!playing )(?<!playing games )\bon\s+the)\s+(?:cell\s*|mobile\s*)?phone|making a (?:phone )?call|phoning", "phone_call"), _a(rf"(?:(?:texting|typing|scrolling|swiping|browsing|playing(?:\s+games)?|being)\s+)?on\s+(?:the|his|her|their|a)\s+(?:cell\s*|mobile\s*|smart\s*)?phone|(?:{_HOLD}|looking at|checking|staring at|typing on|scrolling (?:through|on))\s+{_THE}(?:smart|cell|mobile)?\s*phone|texting", "texting"),
        _a(rf"(?:{_HOLD}|drinking(?: from)?|sipping(?: from)?|having)\s+{_THE}(?:hot\s+|steaming\s+|paper\s+|coffee\s+|tea\s+|beer\s+|wine\s+)?(?:cup|mug|glass|tankard|goblet|drink|bottle|coffee|tea|beer|ale|wine|whisky|whiskey|juice|water|soda|cocktail)(?:\s+of\s+\w+)?|drinking", "drink"),
        _a(rf"(?:{_HOLD}|reading(?: from)?|studying)\s+{_THE}(?:old\s+|big\s+|open\s+|spell\s*|thick\s+)?(?:book|newspaper|letter|scroll|map|tome|novel|magazine|spellbook|bible)|reading", "read"), _a(rf"singing(?:\s+into\s+(?:an?|the)\s+microphone)?|{_HOLD}\s+{_THE}microphone|performing on stage", "microphone"),
        _a(rf"(?:{_HOLD}|lugging)\s+{_THE}(?:heavy\s+|big\s+|wooden\s+|cardboard\s+)?(?:box|crate|barrel|package|parcel|chest full of \w+)", "carry_box"), _a(rf"hammering(?:\s+\w+)?|(?:{_HOLD}|working with)\s+{_THE}(?:big\s+|war\s*|blacksmith'?s?\s+)?hammer|forging(?: a \w+)?|at the anvil", "hammer"), _a(rf"pushing\s+{_THE}[\w -]{{2,20}}?|pushing", "push"),
        _a(rf"(?:aiming|firing|shooting|pointing)\s+{_THE}(?:\w+\s+)?(?:rifle|shotgun|machine gun|assault rifle|sniper(?: rifle)?|musket|crossbow|blaster rifle)", "rifle_aim"), _a(rf"{_HOLD}\s+{_THE}(?:\w+\s+)?(?:rifle|shotgun|machine gun|assault rifle|sniper rifle|musket|crossbow|blaster rifle)(?:\s+(?:in|with) (?:his|her|both|their) hands?)?", "rifle_ready"),
        _a(rf"(?:aiming|firing|shooting|pointing)\s+{_THE}(?:\w+\s+)?(?:pistol|gun|handgun|revolver|blaster|flintlock)", "pistol_aim"), _a(rf"(?:holding|gripping|carrying|clutching|with)\s+{_THE}(?:\w+\s+)?(?:pistol|handgun|gun|revolver|blaster|flintlock)(?:\s+in (?:his|her|their|one) hands?)?", "pistol_ready"),
        _a(rf"(?:drawing|aiming|shooting|firing)\s+{_THE}(?:\w+\s+)?bow|(?:shooting|firing) (?:an )?arrows?", "archery"), _a(rf"(?:casting|conjuring|throwing|summoning)\s+{_THE}(?:\w+\s+)?(?:spells?|magic|fireballs?|lightning|fire)|using magic|doing magic", "magic"),
        _a(rf"(?:raising|swinging|striking with|attacking with|lifting)\s+{_THE}(?:\w+\s+)?(?:sword|axe|mace|katana|blade)|{arms}sword\s+raised", "sword_strike"), _a(rf"(?:reaching for|drawing|pulling)\s+{_THE}(?:\w+\s+)?(?:gun|pistol|revolver|sword|weapon|holster)|hand (?:on|at) (?:his|her|the) (?:holster|gun|weapon|sword)", "draw_weapon"),
        _a(rf"sitting\s+on\s+{_THE}(?:\w+\s+)?throne|on (?:his|her|a|the) throne|enthroned", "throne"), _a(rf"(?:sitting|working|typing|writing|seated)\s+at\s+{_THE}(?:\w+\s+)?(?:desk|computer|table|laptop|keyboard)|typing(?: on [\w ]+)?|working at (?:a|the|his|her) computer|writing", "sit_desk"), _a(rf"driving(?:\s+{_THE}(?:\w+\s+)?(?:car|truck|van|bus|taxi|tractor|ship|spaceship))?|at the wheel|behind the wheel", "drive"),
        _a(r"hugging\s+(?:his|her|their)\s+knees|curled up", "hug_knees"), _a(r"(?:sitting\s+)?(?:cross[- ]legged)(?:\s+on\s+the\s+(?:floor|ground))?|meditating|in (?:the )?lotus position|in meditation|sitting on the (?:floor|ground|grass|carpet|beach)", "sit_ground"), _a(r"sitting\s+with\s+(?:(?:his|her|their)\s+)?(?:legs\s+crossed|crossed\s+legs)", "sit_crossed"),
        _a(r"sitting\s+(?:and\s+)?leaning\s+(?:forward|on (?:his|her) knees)", "sit_lean"), _a(rf"(?:is\s+)?(?:sitting|seated|sits|sat)(?:\s+down)?{_ON_WHAT}", "sit"), _a(rf"kneeling\s+on\s+both\s+knees|on\s+(?:his|her|their)\s+knees|kneeling\s+(?:down\s+)?(?:in|and)\s+pray(?:er|ing)", "kneel_both"), _a(rf"kneeling(?:\s+down)?(?:\s+on\s+one\s+knee)?{_ON_WHAT}|on one knee|taking a knee", "kneel"),
        _a(rf"(?:crouching|squatting|crouched)(?:\s+down)?{_ON_WHAT}|in a (?:deep )?(?:squat|crouch)", "crouch"), _a(rf"(?:sleeping|asleep|taking a nap|napping){_ON_WHAT}", "lie_side"), _a(r"(?:lying|laying)\s+(?:down\s+)?on\s+(?:(?:his|her|their|the|one)\s+)?side", "lie_side"), _a(r"(?:lying|laying)\s+(?:face down|on\s+(?:(?:his|her|their|the)\s+)?(?:front|belly|stomach))|face down", "lie_front"),
        _a(r"(?:lying|laying)\s+(?:dead|lifeless|unconscious)[\w ]{0,20}?|playing dead|unconscious(?: on the (?:floor|ground))?", "dead"), _a(rf"(?:lying|laying)(?:\s+down)?(?:\s+on\s+(?:his|her|their|the)\s+back)?{_ON_WHAT}", "lie_back"),
        _a(rf"waving(?:\s+(?:hello|goodbye|his hand|her hand|a hand))?{_ON_WHAT}", "wave"), _a(rf"pointing(?:\s+(?:ahead|forward|a finger|his finger|her finger|up|at something))?{_ON_WHAT}", "point"), _a(r"(?:shrugging|shrugs)(?:\s+(?:his|her|their) shoulders)?", "shrug"), _a(rf"(?:cheering|celebrating|applauding|clapping(?: (?:his|her|their) hands)?){_ON_WHAT}|with raised arms|arms raised|(?:his|her|their) arms in the air", "cheer"),
        _a(rf"(?:praying|in prayer){_ON_WHAT}", "prayer"), _a(rf"(?:bowing|taking a bow|curtsying){_ON_WHAT}", "bow"), _a(r"(?:presenting|showing(?: off)?)\s+something", "present"), _a(rf"dancing{_ON_WHAT}", "dance"), _a(rf"(?:jumping|leaping)(?:\s+(?:up|for joy|in the air|high))?{_ON_WHAT}", "jump"), _a(rf"(?:sneaking|creeping|tiptoeing|prowling)(?:\s+(?:around|forward|up|past \w+))?{_ON_WHAT}", "sneak"),
        _a(rf"(?:running|sprinting|charging|fleeing|jogging)(?:\s+(?:away|fast|forward|ahead|into battle))?{_ON_WHAT}", "run"), _a(rf"(?:walking|strolling|marching|striding|wandering|strutting|pacing)(?:\s+(?:away|forward|alone|slowly|confidently|home|around|her dog|his dog|a dog|the dog))?{_ON_WHAT}", "walk"),
        _a(r"(?:throwing\s+a\s+)?(?:punching|punch)", "punch"), _a(r"(?:doing\s+a\s+|high\s+)?kicking|(?:doing\s+a\s+|throwing\s+a\s+)?(?:high|roundhouse|flying)\s+kick", "kick"), _a(r"(?:blocking|defending\s+(?:himself|herself|themselves))", "block"), _a(rf"(?:fighting|sparring|in combat|in a fight){_ON_WHAT}", "fists"),
        _a(rf"(?:leaning|leans)(?:\s+(?:back|casually|lazily|up|with (?:his|her) back))*(?=\s+(?:against|on)\s+(?:an?|the)\s){_ON_WHAT}", "lean_wall"),
        _a(rf"leaning(?:\s+(?:back|casually|forward|on (?:his|her) (?:cane|staff|sword)))?{_ON_WHAT}", "contrapposto"), _a(rf"(?:standing|stands|posing|waiting|posed)(?:\s+(?:up|still|tall|straight|proud|proudly|alone|upright|there|around|guard|relaxed|calmly))?{_ON_WHAT}", "relaxed"),
    )
    return tuple((rx, p) for rx, p in T if p in ids)


# a pose for pictures -> the motions of the game that show the same (hm/motion); and what only a motion can show
MOVES = {"archery": "bow_shoot", "arms_crossed": "idle_arms_crossed", "hands_on_hips": "idle_hands_on_hips", "block": "block_high", "carry_box": "carry_walk", "crouch": "crouch_idle, crouch_walk", "dead": "death", "fists": "fight_idle", "jump": "jump_start, jump_air, jump_land",
         "kick": "kick_front, kick_round", "lie_back": "lie", "lie_side": "sleep_side", "magic": "cast_spell", "phone_call": "phone", "punch": "punch_jab, punch_cross", "run": "sprint, jog", "sit": "sit_idle, sit_down", "sit_crossed": "sit_idle", "sit_desk": "type", "sneak": "walk_sneak",
         "sword_guard": "sword_idle", "sword_strike": "sword_slash, sword_combo", "sword_shield": "shield_idle", "thinking": "think", "rifle_ready": "rifle_idle", "rifle_aim": "rifle_aim, rifle_shoot", "pistol_ready": "pistol_idle", "pistol_aim": "pistol_aim, pistol_shoot", "throne": "sit_idle",
         "runway": "walk_confident", "look_back": "idle_look", "dance": "dance, dance_side", "microphone": "dance"} | {k: k for k in "bow cheer drink hammer kneel point push read salute shrug sit_ground texting walk wave".split()}
_MOVED = tuple((re.compile(rf"(?i)\s*\b(?:(?:and|is|are|who is|while|seen|shown)\s+)*(?:{a}){_GO_ON}"), m) for a, m in (
    (r"(?:crawling|creeping on all fours)(?:\s+(?:through|along|across|under|out of|into|on|in)\s+(?:an?\s+|the\s+|all\s+|his\s+|her\s+)?[\w-]+(?:\s+(?:fours|shaft|vent|tunnel|floor|mud))?)?", "crawl"), (r"swimming(?:\s+(?:in|through|across|under)\s+(?:an?\s+|the\s+)?[\w-]+)?", "swim"), (r"treading water|floating in (?:the )?water", "tread_water"),
    (r"climbing\s+(?:up\s+|down\s+)?(?:an?\s+|the\s+)?(?:rope\s+)?ladder", "climb_ladder"), (r"climbing(?:\s+(?:up\s+|down\s+|on\s+|over\s+)?(?:an?\s+|the\s+)?[\w-]+(?:\s+(?:wall|face|cliff|mountain))?)?", "climb_wall"), (r"falling(?:\s+(?:from|off|down|through|into)\s+(?:an?\s+|the\s+)?[\w-]+)?|falling down", "fall"),
    (r"(?:doing|turning)\s+(?:an?\s+)?cartwheels?|cartwheeling", "cartwheel"), (r"(?:doing\s+(?:an?\s+)?)?(?:dodge roll|combat roll|barrel roll)(?:ing|s)?", "roll"), (r"stretching(?:\s+(?:his|her|their)\s+\w+)?", "stretch"), (r"throwing\s+(?:an?\s+|the\s+)?(?:\w+\s+)?(?:grenade|ball|stone|rock|knife|spear|snowball|bomb|something)", "throw"),
    (r"opening\s+(?:an?\s+|the\s+)?(?:\w+\s+)?door", "open_door"), (r"(?:pressing|pushing)\s+(?:an?\s+|the\s+)?(?:\w+\s+)?button", "press_button"), (r"picking\s+(?:something|it|an?\s+\w+|the\s+\w+)\s+up|picking up\s+(?:an?\s+|the\s+)?\w+", "pick_up"), (r"pulling\s+(?:an?\s+|the\s+)?(?:\w+\s+)?(?:rope|cart|lever|sled)", "pull"),
    (r"limping|staggering|stumbling|hobbling", "walk_injured"), (r"nodding(?:\s+(?:his|her)\s+head)?", "nod"), (r"shaking\s+(?:his|her|their)\s+head", "shake_head"), (r"(?:checking|looking at)\s+(?:his|her|the|their)\s+(?:wrist)?watch", "check_watch"), (r"chopping\s+wood", "chop"), (r"skipping(?:\s+(?:along|happily))?", "skip")))
_ING = {"dancing": "dance", "singing": "microphone", "running": "run", "sprinting": "run", "jogging": "run", "jumping": "jump", "leaping": "jump", "waving": "wave", "sitting": "sit", "seated": "sit", "sleeping": "lie_side", "kneeling": "kneel", "crouching": "crouch", "squatting": "crouch", "praying": "prayer",
        "reading": "read", "drinking": "drink", "sneaking": "sneak", "bowing": "bow", "cheering": "cheer", "saluting": "salute", "meditating": "sit_ground", "pointing": "point", "punching": "punch", "kicking": "kick", "fighting": "fists", "walking": "walk", "marching": "walk", "crawling": "=crawl", "swimming": "=swim", "climbing": "=climb_wall", "falling": "=fall"}
_ING_RX = re.compile(rf"(?i)^((?:an?|the|one|two|some|my|this)\s+(?:[a-z-]+,?\s+){{0,3}}?)({'|'.join(_ING)})\s+(?=[a-z])(?!(?:shoes?|boots?|shorts|pants|trousers|bottoms|tights|leggings|clothes|clothing|gear|outfit|suit|stick|canes?|frame|glasses|goggles|gloves|trunks|costume|top|shirt|vest|jacket|coat|kit|dress|gown|robes?|cap|hat|helmet|bag|instructor|teacher|coach|trainer|champion|partner|"
                     r"school|student|club|stance|pose|position|dead|sleeves?|belt|poles?|leathers?|horn|lamp|mantis|star|village|hall|room|voice|lessons?|contest|match|competition|monk|master|style|spirit|chance|with|in|on|at|and|to|for|by|around|through|under|over|near|up|down|away|alone|while|of|his|her|their|the|an?|like|across|into|from|out|off)\b)")
_THINGS = (r"(?:swords?|daggers?|knife|knives|blades?|axes?|hammer|mace|spear|lance|staff|wand|bow|crossbow|shield|guns?|pistols?|revolvers?|rifle|shotgun|katana|scythe|whip|club|torch|lantern|book|scroll|map|potion|cup|mug|goblet|bottle|flowers?|rose|bouquet|umbrella|cane|stick|toolbox|wrench|phone|camera|microphone|guitar|ball|football|basketball|"
           r"mop|broom|bucket|basket|briefcase|suitcase|clipboard|pen|letter|keys?|candle|trident|sceptre|scepter|orb|skull|falcon|hawk|owl|crow|raven|parrot|monkey|cat|rat)")
_IN_HAND = re.compile(rf"(?i)(\b{_THINGS})\s+(?:(?:held|raised|resting|slung|strapped|sitting|perched|tucked)\s+)?(?:in|on|over|across|under|at|by|above)\s+(?:his|her|their|its|one|each|both|the|a|either)\s+(?:(?:left|right|other|free|outstretched)\s+)?(?:hands?|fists?|arms?|shoulders?|back|side|hips?|waist)\b")
_WHO = tuple((re.compile(rf"(?i)(?:,?\s*\b(?:who|that)\s+(?:is\s+|always\s+|often\s+|also\s+)?)(?:{a}){_GO_ON}"), j) for a, j in (
    (r"cycles|rides a (?:bike|bicycle)|bikes to work", "cyclist"), (r"boxes", "boxer"), (r"surfs", "surfer"), (r"skates|skateboards", "skateboarder"), (r"dances", "dancer"), (r"sings", "singer"), (r"fishes|catches fish", "fisherman"), (r"hunts(?: \w+)?", "hunter"), (r"farms(?: the land)?|works on a farm|grows (?:vegetables|crops)", "farmer"),
    (r"teaches(?: \w+)?", "teacher"), (r"cooks(?: \w+)?", "chef"), (r"bakes(?: \w+)?", "baker"), (r"paints(?: \w+)?", "painter"), (r"writes(?: \w+)?", "writer"), (r"swims", "swimmer"), (r"climbs(?: \w+)?", "climber"), (r"runs(?: marathons)?|jogs", "runner"), (r"lifts weights|works out", "bodybuilder"), (r"rides (?:a )?motor(?:cycles?|bikes?)", "motorcyclist"),
    (r"works in an office", "office worker"), (r"works in a hospital", "nurse"), (r"works in a (?:factory|warehouse)", "factory worker"), (r"works in a (?:bar|pub)", "bartender"), (r"works in a (?:shop|store|supermarket)", "shopkeeper"), (r"works in a (?:lab|laboratory)", "scientist"), (r"works in (?:a )?construction|builds houses", "construction worker"), (r"works in a (?:mine)", "miner"),
    (r"drives a (?:taxi|cab)", "taxi driver"), (r"drives a (?:truck|lorry)", "truck driver"), (r"drives a bus", "bus driver"), (r"drives race cars|races cars", "racing driver"), (r"(?:fixes|repairs) cars", "mechanic"), (r"fights fires", "firefighter"), (r"flies (?:planes|a plane|airplanes)", "airline pilot"), (r"sails(?: the seas)?", "sailor"), (r"(?:runs|owns) a (?:shop|store)", "shopkeeper"),
    (r"(?:runs|owns) a bar", "bartender"), (r"(?:runs|owns) (?:a|the) (?:tavern|inn)", "tavern keeper"), (r"(?:runs|owns) a bakery", "baker"), (r"guards (?:the|a) (?:castle|gate|king|queen|city|village|door|palace)", "castle guard"), (r"serves in the (?:army|military)|is in the army", "soldier"), (r"serves in the navy|is in the navy", "naval officer"), (r"sells \w+(?: \w+)?", "shopkeeper"),
    (r"heals (?:people|the sick)", "healer"), (r"forges (?:swords|weapons|armou?r)", "blacksmith"), (r"hacks(?: computers)?", "hacker"), (r"plays (?:the )?(?:guitar|violin|piano|drums|lute|flute|harp)", "musician"), (r"plays (?:football|soccer)", "soccer player"), (r"plays basketball", "basketball player"), (r"plays tennis", "tennis player"), (r"plays golf", "golfer"), (r"plays video ?games", "gamer")))
_BE = {"angelic": "angel", "demonic": "demon", "robotic": "robot", "ghostly": "ghost", "vampiric": "vampire", "draconic": "dragonborn", "fae": "fairy", "feline": "catfolk", "lupine": "wolfkin", "vulpine": "foxfolk", "reptilian": "lizardfolk", "skeletal": "skeleton", "trollish": "troll", "gnomish": "gnome", "zombified": "zombie", "devilish": "demon"}
_LIKE_A = re.compile(rf"(?i)\b({'|'.join(_BE)})\s+(?=[a-z])(?!(?:face|smile|grin|voice|looks?|eyes?|beauty|features?|expression|hair|curls|wings|horns|tail|ears?|claws|armou?r|aura|skin|scales|mask|tattoos?|crown|charm|grace|appearance|physique|build|arms?|hands?|legs?|thin|body|and|or|with|in|but|mood)\b)")
_NPC = tuple((re.compile(rf"(?i)\b{a}\s+(?:npc|character)s?\b"), b) for a, b in ((r"(?:shop|store|market|vendor)", "shopkeeper"), (r"(?:inn|tavern)", "innkeeper"), (r"quest", "quest giver"), (r"(?:village|town|city)", "villager"), (r"(?:enemy|hostile)", "bandit"), (r"(?:guard)", "guard")))


def _poses():
    from . import registry

    p = registry.params().get("pose.name")
    return p.choice_ids if p else ()


def _cut(text, m, joint=" "):
    t = f"{text[:m.start()]}{joint}{text[m.end():]}"
    t = re.sub(r"\s{2,}", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,;:])(?:\s*[,;:.])+", r"\1", t)
    t = re.sub(r"(?i)^\s*(?:,|;|and\b)\s*", "", t)
    return re.sub(r"(?i)(?:\s*,\s*|\s+)(?:and|with|in|on|at|,)?\s*$", "", t)


_KIN = re.compile(r"(?i)\b([a-z]+(?:[ -][a-z]+)?)\s+(?:descent|ancestry|heritage|extraction|blood|parentage|parents|background|ethnicity|nationality|origins?)\b")
_HALF = re.compile(r"(?i)\bhalf[- ]([a-z]+)\b(?!\s*(?:,|and|-)?\s*half\b)")


def take(text):
    """-> (what is about the person, {"pose": ...}, notes)"""
    from . import lexicon as lx

    text, params, left_out, notes = str(text), {}, [], []

    def drop(rx, joint=" ", say=True):
        nonlocal text
        while m := rx.search(text):
            if not m.group(0).strip() or len(left_out) > 40:
                break
            if say:
                left_out.append(m.group(0).strip(" ,.;"))
            text = _cut(text, m, joint)

    m = _OF.match(text)
    if m and len(text) > m.end():
        text = text[m.end():]
    text = _LIKE_A.sub(lambda m: _BE[m.group(1).lower()] + " ", text)
    for rx, w in _NPC:
        text = rx.sub(w, text)
    for rx, w in _WHO:
        text = rx.sub(", " + w, text)
    text = re.sub(r"(?i)\bplaying\s+(?:the\s+|an?\s+|his\s+|her\s+)?(?:electric\s+|acoustic\s+|bass\s+)?guitar\b", "with an electric guitar", text)
    text = re.sub(r"(?i)(?:\bwith\s+)?\b(?:natural|realistic|real|detailed|fine)\s+skin\s+(?:textures?|details?|pores)\b", " ", text)
    text = _IN_HAND.sub(lambda m: m.group(0) if re.search(r"(?i)\b(?:tattoos?|tattooed|inked|print|printed|emblem|scars?|painted|drawing|design|embroider\w*|picture|image|mark|birthmark|logo|patch)\b[^,.;]{0,30}$", text[:m.start()]) else m.group(1), text)
    moves = []
    if (m := _ING_RX.match(text)):
        does = _ING[m.group(2).lower()]
        if does[0] == "=":
            moves.append(does[1:])
        else:
            params["pose"] = does if does != "microphone" or not re.search(r"(?i)\b(?:bard|minstrel|troubadour|elf|elven|fairy|siren|mermaid|medieval|priest|nun|monk)\b", text) else "arms_open"
        text = text[:m.end(1)] + text[m.end():]
    for rx, m_ in _MOVED:
        if (m := rx.search(text)) and m.group(0).strip():
            moves.append(m_)
            text = _cut(text, m)
    drop(_WHEN)
    for rx in _PICTURE:
        drop(rx)
    text = re.sub(r"(?i)\blaughing (?:out )?loud(?:ly)?\b", "laughing", re.sub(r"(?i)\b(kind|warm|cold|soft)[- ]hearted\b", r"\1", re.sub(r"(?i)\b(?:visible|realistic|detailed|natural) (?:skin )?pores\b", "skin pores", text)))
    if (m := _MOUNT.search(text)):
        params["pose"] = "sit"
        notes.append({"level": "info", "param": "pose.name", "message": f"{m.group(1)}: comes from your game. The rider sits in pictures (pose.name=sit), and the exported motions have one for sitting."})
        text = _cut(text, m)
    drop(_DOING)
    text = re.sub(r"(?i)\bweighing (?=\d)", "", text)
    text = re.sub(r"(?i)\babout (\d\d)(?=\s*(?:$|[,.;]))", r"\1 years old", text)
    folk = lambda w: next((x for x in (w.lower(), w.lower().split()[-1]) if x in lx.ANCESTRY), None)
    text = _KIN.sub(lambda m: m.group(1) if folk(m.group(1)) else m.group(0), text)
    text = re.sub(r"(?i)\bof ([a-z]+)(?=\s*(?:$|[,.;]|\bwith\b|\bwho\b))", lambda m: m.group(1) if folk(m.group(1)) else m.group(0), text)
    text = re.sub(r"(?i)\bborn (?:and raised )?in\b", "from", text)
    if (m := _LOOK_AT.search(text)):
        smile = re.search(r"(?i)\b(smiling|smiles|glaring|glares|grinning)\b", m.group(0))
        text = _cut(text, m, f" {smile.group(1)} " if smile else " ")
    if (m := _AWAY.search(text)):
        params |= {"pose.look_x": .7, "pose.head_turn": .25}
        text = _cut(text, m)
    if (m := _FACING.search(text)):
        params["pose.head_turn"] = {"left": .6, "right": -.6, "sideways": .7, "away": .9}[m.group(1).lower()]
        text = _cut(text, m)
    for rx, pose in deeds():
        m = rx.search(text)
        if not m or not m.group(0).strip():
            continue
        said = m.group(0).strip(" ,").lower()
        text = _cut(text, m)  # the weapon itself was read before: hm/hands.py
        if "pose" not in params and not (pose == "relaxed" and any(r.search(text) for r, p in deeds() if p != "relaxed")):
            params["pose"] = pose
        elif pose != "relaxed" and params.get("pose") == "relaxed":
            params["pose"] = pose
    if params.get("pose") == "relaxed":  # that is how everybody stands
        params.pop("pose")
    front = _FRONT.search(text)
    drop(_FRONT, " in ", say=False)
    before = len(left_out)
    drop(_WHERE)
    if front:  # "in front of a white wall" is said back as it was written
        left_out[before:] = [re.sub(r"(?i)^((?:\w+ )??)in\b", lambda m: m.group(1) + front.group(0).strip(), x, count=1) if i == 0 else x for i, x in enumerate(left_out[before:])]
    if left_out:
        notes.append({"level": "info", "param": "description", "message": f"Left out, because it is about the picture or the place and not about the person: {'; '.join(dict.fromkeys(left_out))}."})
    if "pose" in params:
        move = MOVES.get(params["pose"])
        notes.append({"level": "info", "param": "pose.name", "message": f"pose.name={params['pose']}: shown in pictures. Exported files are in the rest pose. Things of the wardrobe (held.item, held_left.item) hang on the hands there too, other props of a pose are only in pictures." + (f" As a motion: {move} (animate_humanoid shows it, \"animations\" in export_humanoid adds it to the file)." if move else "")})
    if {"swim", "tread_water"} & set(moves) or params.get("pose") == "lie_side":
        params["_wear"] = "swimming clothes" if moves else "sleeping clothes"
    if moves:
        notes.append({"level": "info", "param": "description", "message": f"To see this movement use the motion {', '.join(dict.fromkeys(moves))}: animate_humanoid shows it, \"animations\" in export_humanoid adds it to the file."})
    return text.strip(" ,;"), params, notes
