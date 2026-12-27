from dataclasses import dataclass
from typing import Dict, Iterator, List, Set, Tuple

from src.v9_lexicon2k.grammar import CONTENT_SYLS, _is_valid_transition

_VOWELS: Set[str] = {"a", "e", "i", "o", "u"}


@dataclass(frozen=True)
class PrefixClass:
    key: str
    prefix: str
    pos_group: str
    label: str
    description: str


# All 32 content syllables (no 'u' — 'u' remains exclusively for the 23 grammar markers)
PREFIX_CLASSES: List[PrefixClass] = [
    # Function words & spatial/temporal deixis (pure vowels)
    PrefixClass("fn_rel",         "a",  "function",  "Preposition / Conjunction", "relation glue: of, to, in, and, but, if, because"),
    PrefixClass("adv_space_time", "e",  "adverb",    "Space / Time / Sector",     "deixis, compass sectors, time-of-day, positions"),
    PrefixClass("fn_ref",         "i",  "function",  "Pronoun / Det / Num / Wh",  "pronouns, determiners, numbers, who/what/which/where"),
    PrefixClass("fn_aux",         "o",  "function",  "Modal / Auxiliary",         "be, have, do, will, can, would, must, should"),
    # Verbs (r-)
    PrefixClass("verb_motion",    "ra", "verb",      "Motion / Change Verb",      "go, come, move, flow, rise, change, grow, stop"),
    PrefixClass("verb_mind",      "re", "verb",      "Mind / Speech / Sense Verb","think, know, see, hear, say, learn, scan, ask"),
    PrefixClass("verb_action",    "ri", "verb",      "Action Verb (default)",     "repair, cool, unlock, purge, reboot, make, work"),
    PrefixClass("verb_state",     "ro", "verb",      "State / Relation Verb",     "remain, appear, seem, need, own, keep, depend"),
    # Concrete nouns (t-)
    PrefixClass("noun_object",    "ta", "noun",      "Physical Object / Material","book, food, metal, body parts, everyday items"),
    PrefixClass("noun_tech",      "te", "noun",      "Tech / Device / Machine",   "valve, gate, sensor, core, tank, relay, computer"),
    PrefixClass("noun_nature",    "ti", "noun",      "Nature / Weather / Terrain","forest, tree, river, mountain, rain, wind, water"),
    PrefixClass("noun_place",     "to", "noun",      "Place / Building / Area",   "house, city, country, room, road, school, office"),
    # Abstract nouns (k-)
    PrefixClass("noun_abstract",  "ka", "noun",      "Abstract Concept (default)","idea, life, power, peace, art, purpose, state"),
    PrefixClass("noun_system",    "ke", "noun",      "Science / Info / System",   "system, data, logic, intelligence, language, model"),
    PrefixClass("noun_event",     "ki", "noun",      "Event / Process / Time",    "action, war, trip, test, problem, period, year"),
    PrefixClass("noun_unit",      "ko", "noun",      "Unit / Law / Measure",      "number, amount, rate, price, law, policy, type"),
    # Living beings & autonomous agents (n-)
    PrefixClass("agent_person",   "na", "noun",      "Person / Human Role",       "man, woman, child, family, worker, engineer"),
    PrefixClass("agent_bio",      "ne", "noun",      "Animal / Organism",         "animal, dog, cat, bird, fish, insect, cell"),
    PrefixClass("agent_ai",       "ni", "noun",      "AI / Robot / Drone / Agent","drone, robot, ai, bot, autonomous agent, android"),
    PrefixClass("agent_group",    "no", "noun",      "Group / Organization",      "group, team, company, government, society"),
    # Concrete / physical adjectives (s-)
    PrefixClass("adj_color",      "sa", "adjective", "Color / Signal / Light",    "red, blue, green, gold, white, black, bright"),
    PrefixClass("adj_size",       "se", "adjective", "Size / Shape / Dimension",  "tiny, small, large, huge, wide, tall, long"),
    PrefixClass("adj_cond",       "si", "adjective", "Condition / Physical State","broken, jammed, leaking, offline, hot, cold, wet"),
    PrefixClass("adj_sensory",    "so", "adjective", "Sensory / Material",        "soft, hard, smooth, sweet, wild, wooden, metal"),
    # Abstract / evaluative adjectives (l-)
    PrefixClass("adj_value",      "la", "adjective", "Value / Quality (default)", "good, bad, great, important, useful, rich, fair"),
    PrefixClass("adj_mental",     "le", "adjective", "Mental / Synthetic / Modal","artificial, virtual, true, possible, smart, calm"),
    PrefixClass("adj_time",       "li", "adjective", "Age / Novelty / Order",     "new, old, ancient, rare, usual, first, last"),
    PrefixClass("adj_scope",      "lo", "adjective", "Scope / Social / Spatial",  "local, global, social, public, legal, same"),
    # Adverbs & discourse modifiers (m-)
    PrefixClass("adv_manner",     "ma", "adverb",    "Manner Adverb (default)",   "general adverbs of manner (-ly)"),
    PrefixClass("adv_degree",     "me", "adverb",    "Degree / Focus Adverb",     "very, too, more, only, just, even, still, yet"),
    PrefixClass("adv_freq",       "mi", "adverb",    "Frequency / Aspect Adverb", "always, never, often, again, ever, soon, once"),
    PrefixClass("adv_logic",      "mo", "adverb",    "Logical / Discourse",       "therefore, however, thus, perhaps, finally"),
]

BY_KEY: Dict[str, PrefixClass] = {pc.key: pc for pc in PREFIX_CLASSES}
BY_PREFIX: Dict[str, PrefixClass] = {pc.prefix: pc for pc in PREFIX_CLASSES}

# Deterministic semantic word sets (disjoint within each POS)
_WH_WORDS: Set[str] = {"who", "whom", "whose", "what", "which", "where", "why", "how", "when"}
_AUX_WORDS: Set[str] = {
    "be", "have", "having", "do", "will", "would", "can", "could",
    "shall", "should", "may", "might", "must", "need", "ought",
}
_SPACE_TIME_WORDS: Set[str] = {
    "northwest", "northeast", "southwest", "southeast",
    "north", "south", "east", "west", "ahead", "behind", "left", "right",
    "above", "below", "inside", "outside", "here", "there", "near", "far",
    "remote", "front", "back", "side", "top", "bottom", "edge", "center",
    "now", "today", "tomorrow", "yesterday", "morning", "day", "afternoon",
    "evening", "night", "up", "down", "out", "away", "around", "later", "early",
    "then", "soon",
}
_ADV_DEGREE: Set[str] = {
    "very", "too", "more", "most", "less", "least", "only", "just", "even",
    "also", "still", "yet", "already", "almost", "quite", "rather", "so",
    "much", "little", "well", "really", "especially", "nearly", "enough",
}
_ADV_FREQ: Set[str] = {
    "always", "never", "often", "sometimes", "usually", "again", "ever",
    "once", "twice", "seldom", "rarely", "frequently", "normally", "suddenly",
}
_ADV_LOGIC: Set[str] = {
    "therefore", "however", "thus", "instead", "otherwise", "hence",
    "anyway", "actually", "perhaps", "maybe", "probably", "certainly",
    "finally", "indeed", "moreover", "meanwhile", "anyway",
}

_VERB_MOTION: Set[str] = {
    "go", "come", "move", "run", "walk", "fly", "fall", "flow", "rise",
    "turn", "enter", "leave", "return", "travel", "follow", "lead", "bring",
    "carry", "reach", "arrive", "cross", "jump", "swim", "drive", "ride",
    "climb", "change", "grow", "increase", "decrease", "drop", "push", "pull",
    "send", "pass", "stop", "start", "begin", "continue", "end", "become",
    "escape", "approach", "land", "spread", "slide", "roll", "shake",
}
_VERB_MIND: Set[str] = {
    "think", "know", "see", "hear", "feel", "say", "tell", "speak", "talk",
    "ask", "answer", "read", "write", "learn", "study", "teach", "understand",
    "remember", "forget", "believe", "mean", "show", "explain", "decide",
    "plan", "choose", "find", "discover", "imagine", "hope", "want", "wish",
    "love", "hate", "like", "watch", "look", "listen", "call", "name",
    "report", "agree", "scan", "notice", "consider", "expect", "suppose",
    "prefer", "wonder", "doubt", "guess", "recognize", "describe", "discuss",
}
_VERB_STATE: Set[str] = {
    "remain", "appear", "seem", "exist", "live", "die", "stay", "wait",
    "sleep", "stand", "sit", "lie", "hold", "keep", "own", "belong",
    "contain", "include", "cost", "depend", "matter", "last", "fit",
    "support", "require", "allow", "let", "happen", "occur", "win", "lose",
    "survive", "sleep", "rest", "feel", "look", "sound", "taste", "smell",
}

_NOUN_AI: Set[str] = {
    "drone", "robot", "android", "cyborg", "bot", "ai", "agent",
    "assistant", "copilot", "automaton", "avatar",
}
_NOUN_PERSON: Set[str] = {
    "man", "woman", "boy", "girl", "child", "baby", "person", "people",
    "human", "family", "parent", "father", "mother", "brother", "sister",
    "son", "daughter", "husband", "wife", "friend", "neighbor", "doctor",
    "teacher", "student", "worker", "driver", "king", "queen", "president",
    "leader", "member", "author", "artist", "player", "soldier", "police",
    "guard", "owner", "customer", "guest", "user", "expert", "scientist",
    "engineer", "judge", "lawyer", "boss", "manager", "citizen", "adult",
    "crowd", "guy", "lady", "sir", "captain", "pilot", "hero", "enemy",
}
_NOUN_BIO: Set[str] = {
    "animal", "dog", "cat", "bird", "fish", "horse", "cow", "pig", "sheep",
    "wolf", "bear", "lion", "tiger", "snake", "insect", "bug", "mouse",
    "rabbit", "deer", "duck", "chicken", "egg", "seed", "root", "branch",
    "fruit", "vegetable", "virus", "cell", "plant", "monkey", "elephant",
}
_NOUN_GROUP: Set[str] = {
    "group", "team", "company", "committee", "board", "department",
    "government", "party", "army", "class", "club", "society", "community",
    "organization", "institution", "association", "union", "council",
    "staff", "crew", "band", "public", "nation", "firm", "agency", "ministry",
}
_NOUN_TECH: Set[str] = {
    "valve", "gate", "sensor", "beacon", "core", "tank", "relay", "engine",
    "machine", "device", "tool", "computer", "phone", "screen", "camera",
    "radio", "battery", "wire", "pipe", "wheel", "car", "bus", "train",
    "plane", "ship", "boat", "bridge", "lock", "key", "lamp", "clock",
    "table", "chair", "door", "window", "wall", "roof", "floor", "gun",
    "weapon", "chip", "circuit", "motor", "pump", "cable", "switch", "mirror",
    "hammer", "knife", "bike", "truck", "airplane", "boat", "vehicle", "disk",
}
_NOUN_NATURE: Set[str] = {
    "forest", "tree", "flower", "grass", "leaf", "wood", "mountain", "hill",
    "valley", "river", "lake", "sea", "ocean", "desert", "beach", "island",
    "earth", "world", "sky", "sun", "moon", "star", "cloud", "rain", "snow",
    "wind", "storm", "fire", "water", "air", "ice", "rock", "stone", "sand",
    "soil", "mud", "steam", "smoke", "weather", "nature", "field", "land",
    "light", "heat", "cold", "dust", "metal", "oil", "gas", "gold", "silver",
}
_NOUN_PLACE: Set[str] = {
    "house", "home", "city", "town", "village", "country", "county", "room",
    "hall", "kitchen", "office", "school", "university", "hospital", "hotel",
    "shop", "store", "market", "bank", "church", "park", "garden", "street",
    "road", "path", "station", "airport", "port", "border", "area", "region",
    "zone", "place", "site", "building", "tower", "castle", "farm", "camp",
    "court", "prison", "library", "museum", "theater", "bedroom", "bathroom",
    "northwest", "northeast", "southwest", "southeast",
}
_NOUN_OBJECT: Set[str] = {
    "book", "paper", "page", "letter", "card", "box", "bag", "cup", "plate",
    "bottle", "glass", "food", "bread", "meat", "milk", "coffee", "tea",
    "hand", "head", "eye", "ear", "mouth", "arm", "leg", "foot", "body",
    "heart", "blood", "bone", "skin", "hair", "coin", "money", "bill", "gift",
    "ball", "ring", "hat", "coat", "shoe", "dress", "shirt", "bed", "map",
    "picture", "photo", "pen", "pencil", "cup", "bowl", "plate", "dish",
    "bottle", "cake", "sugar", "salt", "wine", "beer", "clothes", "shirt",
}
_NOUN_SYSTEM: Set[str] = {
    "system", "information", "data", "science", "technology", "program",
    "process", "method", "theory", "model", "code", "language", "word",
    "text", "message", "signal", "memory", "mind", "brain", "intelligence",
    "knowledge", "education", "research", "analysis", "math", "logic",
    "network", "internet", "web", "file", "study", "lesson", "question",
    "answer", "fact", "evidence", "idea", "thought", "plan", "design",
    "rule", "formula", "proof", "reason", "truth", "meaning", "software",
    "algorithm", "concept", "topic", "subject", "chapter", "report",
}
_NOUN_EVENT: Set[str] = {
    "action", "event", "incident", "accident", "war", "battle", "fight",
    "game", "sport", "race", "trip", "journey", "visit", "meeting", "talk",
    "speech", "story", "history", "change", "growth", "development",
    "production", "work", "job", "task", "mission", "project", "test",
    "exam", "trial", "case", "problem", "trouble", "danger", "risk",
    "error", "mistake", "death", "birth", "dream", "party", "wedding",
    "holiday", "minute", "hour", "week", "month", "year", "period",
    "moment", "age", "century", "season", "winter", "summer", "spring",
    "autumn", "time", "night", "morning", "afternoon", "evening", "day",
}
_NOUN_UNIT: Set[str] = {
    "number", "amount", "total", "percent", "rate", "level", "size",
    "weight", "length", "width", "height", "depth", "speed", "distance",
    "degree", "score", "price", "cost", "value", "tax", "fee", "salary",
    "budget", "profit", "debt", "law", "policy", "right", "duty", "order",
    "limit", "range", "scale", "unit", "meter", "mile", "kilo", "gram",
    "liter", "second", "half", "quarter", "pair", "dozen", "point", "line",
    "circle", "square", "angle", "form", "type", "kind", "sort", "part",
    "section", "share", "dollar", "euro", "pound", "cent",
}

_ADJ_COLOR: Set[str] = {
    "red", "blue", "green", "gold", "white", "black", "yellow", "gray",
    "grey", "brown", "orange", "pink", "purple", "silver", "amber", "dark",
    "bright", "pale", "colorful", "shiny", "light",
}
_ADJ_SIZE: Set[str] = {
    "tiny", "small", "little", "large", "big", "huge", "giant", "wide",
    "narrow", "tall", "short", "long", "high", "low", "deep", "shallow",
    "thick", "thin", "fat", "slim", "flat", "round", "square", "straight",
    "curved", "broad", "vast", "heavy", "tiny",
}
_ADJ_COND: Set[str] = {
    "broken", "jammed", "leaking", "offline", "online", "locked", "open",
    "closed", "shut", "hot", "warm", "cool", "cold", "dry", "wet", "damp",
    "clean", "dirty", "full", "empty", "ready", "busy", "safe", "dangerous",
    "alive", "dead", "sick", "ill", "healthy", "strong", "weak", "sharp",
    "dull", "fast", "quick", "slow", "quiet", "silent", "still", "loud",
    "raw", "cooked", "fixed", "lost", "tied", "loose", "tight", "tired",
}
_ADJ_SENSORY: Set[str] = {
    "soft", "hard", "rough", "smooth", "sweet", "sour", "bitter", "salty",
    "tasty", "delicious", "spicy", "wooden", "metallic", "plastic", "wild",
    "natural", "electric", "liquid", "solid", "fresh", "warmth",
}
_ADJ_MENTAL: Set[str] = {
    "artificial", "synthetic", "virtual", "digital", "smart", "clever",
    "intelligent", "wise", "stupid", "crazy", "true", "false", "real",
    "fake", "possible", "impossible", "necessary", "certain", "sure",
    "clear", "simple", "easy", "difficult", "complex", "logical", "aware",
    "conscious", "human", "mental", "happy", "sad", "angry", "afraid",
    "calm", "proud", "kind", "cruel", "polite", "rude", "honest", "strange",
    "curious", "careful", "serious", "glad", "sorry", "ready", "willing",
}
_ADJ_TIME: Set[str] = {
    "new", "old", "young", "ancient", "modern", "early", "late", "recent",
    "current", "future", "past", "present", "final", "last", "first",
    "next", "previous", "usual", "familiar", "common", "ordinary", "unusual",
    "rare", "unknown", "famous", "popular", "permanent", "temporary",
    "brief", "annual", "daily", "weekly", "monthly",
}
_ADJ_SCOPE: Set[str] = {
    "local", "global", "national", "international", "social", "public",
    "private", "political", "economic", "cultural", "legal", "medical",
    "military", "official", "general", "special", "specific", "particular",
    "main", "major", "minor", "central", "northern", "southern", "eastern",
    "western", "whole", "entire", "total", "single", "double", "separate",
    "equal", "same", "different", "other", "similar", "various", "available",
    "free", "alone", "foreign", "federal", "financial", "personal",
}

# Keyword hints for smart neologism prefix suggestion
_CONCEPT_HINTS: List[Tuple[Set[str], str, str]] = [
    ({"ai", "bot", "robot", "drone", "android", "agent", "autonomous", "intelligence", "neural", "copilot"}, "agent_ai", "autonomous/intelligent agent"),
    ({"intelligence", "system", "data", "science", "computer", "quantum", "cyber", "info", "software", "algorithm", "code", "network", "logic", "model", "mind", "brain", "memory", "virtual"}, "noun_system", "science / information / computation concept"),
    ({"artificial", "synthetic", "digital", "virtual", "smart", "intelligent", "neural", "quantum", "cyber", "true", "false", "mental"}, "adj_mental", "mental / synthetic / digital adjective"),
    ({"valve", "gate", "sensor", "beacon", "tank", "relay", "engine", "machine", "device", "tool", "chip", "battery", "weapon", "armor", "shield", "turret"}, "noun_tech", "physical tech / device / machine"),
    ({"forest", "river", "mountain", "ocean", "storm", "rain", "wind", "fire", "ice", "plant", "star", "planet", "space", "mineral"}, "noun_nature", "nature / terrain / celestial phenomenon"),
    ({"city", "town", "base", "station", "room", "zone", "sector", "colony", "bunker", "vault", "lab", "tower"}, "noun_place", "place / building / territory"),
    ({"person", "human", "pilot", "doctor", "worker", "soldier", "guard", "hunter", "leader", "citizen"}, "agent_person", "human role / person"),
    ({"animal", "dog", "cat", "bird", "wolf", "beast", "creature", "bio", "virus", "alien", "organism"}, "agent_bio", "living being / organism"),
    ({"team", "corp", "company", "guild", "clan", "faction", "squad", "union", "council"}, "agent_group", "group / organization"),
    ({"broken", "offline", "jammed", "leaking", "hot", "cold", "dead", "infected", "damaged", "frozen", "charged"}, "adj_cond", "physical condition / status"),
    ({"red", "blue", "green", "gold", "purple", "cyan", "orange", "glow", "dark", "bright", "color"}, "adj_color", "color / visual signal"),
    ({"go", "move", "fly", "warp", "teleport", "flow", "rise", "fall", "shift", "transform"}, "verb_motion", "motion / change verb"),
    ({"think", "scan", "learn", "train", "decode", "compute", "predict", "speak", "read", "write", "sense"}, "verb_mind", "mental / perception / communication verb"),
    ({"repair", "hack", "build", "destroy", "fire", "attack", "defend", "purge", "unlock", "craft", "mine"}, "verb_action", "action verb"),
]


def has_triple_vowel_str(word: str) -> bool:
    run = 0
    for ch in word:
        if ch in _VOWELS:
            run += 1
            if run >= 3:
                return True
        else:
            run = 0
    return False


def classify_lexicon_word(english: str, pos: str) -> PrefixClass:
    """Map an English headword + POS to its canonical phonosemantic PrefixClass."""
    hw = english.strip().lower()
    p = pos.strip().lower()

    if hw in _WH_WORDS:
        return BY_KEY["fn_ref"]
    if p in ("preposition", "conjunction"):
        return BY_KEY["fn_rel"]
    if p in ("pronoun", "determiner", "number"):
        return BY_KEY["fn_ref"]
    if p in ("modal auxiliary", "be-verb", "have-verb", "do-verb", "infinitive-to") or hw in _AUX_WORDS:
        return BY_KEY["fn_aux"]
    if p == "adverb":
        if hw in _SPACE_TIME_WORDS:
            return BY_KEY["adv_space_time"]
        if hw in _ADV_DEGREE:
            return BY_KEY["adv_degree"]
        if hw in _ADV_FREQ:
            return BY_KEY["adv_freq"]
        if hw in _ADV_LOGIC:
            return BY_KEY["adv_logic"]
        return BY_KEY["adv_manner"]
    if p == "verb":
        if hw in _VERB_MOTION:
            return BY_KEY["verb_motion"]
        if hw in _VERB_MIND:
            return BY_KEY["verb_mind"]
        if hw in _VERB_STATE:
            return BY_KEY["verb_state"]
        return BY_KEY["verb_action"]
    if p == "adjective":
        if hw in _ADJ_COLOR:
            return BY_KEY["adj_color"]
        if hw in _ADJ_SIZE:
            return BY_KEY["adj_size"]
        if hw in _ADJ_COND:
            return BY_KEY["adj_cond"]
        if hw in _ADJ_SENSORY:
            return BY_KEY["adj_sensory"]
        if hw in _ADJ_MENTAL:
            return BY_KEY["adj_mental"]
        if hw in _ADJ_TIME:
            return BY_KEY["adj_time"]
        if hw in _ADJ_SCOPE:
            return BY_KEY["adj_scope"]
        return BY_KEY["adj_value"]

    # Nouns (and fallback)
    if hw in _NOUN_AI:
        return BY_KEY["agent_ai"]
    if hw in _NOUN_PERSON:
        return BY_KEY["agent_person"]
    if hw in _NOUN_BIO:
        return BY_KEY["agent_bio"]
    if hw in _NOUN_GROUP:
        return BY_KEY["agent_group"]
    if hw in _NOUN_TECH:
        return BY_KEY["noun_tech"]
    if hw in _NOUN_NATURE:
        return BY_KEY["noun_nature"]
    if hw in _NOUN_PLACE:
        return BY_KEY["noun_place"]
    if hw in _NOUN_OBJECT:
        return BY_KEY["noun_object"]
    if hw in _NOUN_SYSTEM:
        return BY_KEY["noun_system"]
    if hw in _NOUN_EVENT:
        return BY_KEY["noun_event"]
    if hw in _NOUN_UNIT:
        return BY_KEY["noun_unit"]
    return BY_KEY["noun_abstract"]


def classify_prefix(word: str) -> PrefixClass | None:
    """Return the PrefixClass matching a content word's leading syllable."""
    clean = word.strip().lower()
    if not clean or clean.startswith("u"):
        return None
    # Content syllables are 2-char CV before 1-char vowels
    if len(clean) >= 2 and clean[:2] in BY_PREFIX:
        return BY_PREFIX[clean[:2]]
    if clean[0] in BY_PREFIX:
        return BY_PREFIX[clean[0]]
    return None


def iter_prefixed_content_words(prefix: str, max_syl: int = 4) -> Iterator[Tuple[str, List[str]]]:
    """Yield phonotactically valid roots starting with `prefix`, shortest-first, zero VVV."""
    if prefix not in BY_PREFIX:
        raise ValueError(f"Unknown phonosemantic content prefix '{prefix}'.")
    yield prefix, [prefix]
    if max_syl < 2:
        return
    for s1 in CONTENT_SYLS:
        if _is_valid_transition(prefix, s1):
            w2 = prefix + s1
            if not has_triple_vowel_str(w2):
                yield w2, [prefix, s1]
    if max_syl < 3:
        return
    for s1 in CONTENT_SYLS:
        if not _is_valid_transition(prefix, s1):
            continue
        for s2 in CONTENT_SYLS:
            if _is_valid_transition(s1, s2):
                w3 = prefix + s1 + s2
                if not has_triple_vowel_str(w3):
                    yield w3, [prefix, s1, s2]
    if max_syl < 4:
        return
    for s1 in CONTENT_SYLS:
        if not _is_valid_transition(prefix, s1):
            continue
        for s2 in CONTENT_SYLS:
            if not _is_valid_transition(s1, s2):
                continue
            w3 = prefix + s1 + s2
            if has_triple_vowel_str(w3):
                continue
            for s3 in CONTENT_SYLS:
                if _is_valid_transition(s2, s3):
                    w4 = w3 + s3
                    if not has_triple_vowel_str(w4):
                        yield w4, [prefix, s1, s2, s3]


def pick_prefix_word(
    prefix: str,
    forbidden: Set[str],
    min_syl: int = 2,
    max_syl: int = 4,
) -> Tuple[str, List[str]]:
    """Select the shortest collision-free word in the given phonosemantic prefix."""
    for w, syls in iter_prefixed_content_words(prefix, max_syl=max_syl):
        if len(syls) >= min_syl and w not in forbidden:
            return w, syls
    raise RuntimeError(f"No free slot remaining for prefix '{prefix}-' (max_syl={max_syl}).")


def suggest_class_for_concept(phrase: str, pos_hint: str = "") -> List[Tuple[PrefixClass, str]]:
    """Return top-3 ranked (PrefixClass, reason) suggestions for a new English concept."""
    tokens = {t.strip(".,!?;:-_()[]'\"").lower() for t in phrase.split() if t.strip()}
    ranked: List[Tuple[PrefixClass, str]] = []
    seen_keys: Set[str] = set()

    def push(key: str, reason: str):
        if key in BY_KEY and key not in seen_keys:
            seen_keys.add(key)
            ranked.append((BY_KEY[key], reason))

    for kw_set, cls_key, reason in _CONCEPT_HINTS:
        hit = tokens & kw_set
        if hit:
            push(cls_key, f"{reason} (matched: {', '.join(sorted(hit))})")

    ph = pos_hint.strip().lower()
    if ph == "verb":
        push("verb_action", "POS hint: verb")
    elif ph == "adjective":
        push("adj_mental", "POS hint: adjective")
        push("adj_value", "POS fallback: evaluative adjective")
    elif ph == "adverb":
        push("adv_manner", "POS hint: adverb")

    # Sensible general fallbacks if few keyword matches
    push("noun_abstract", "default abstract concept")
    push("noun_system", "fallback info / system concept")
    push("agent_ai", "fallback autonomous agent")
    return ranked[:3]


def build_compositional_def(
    phrase: str,
    gloss_hint: str,
    eng_to_al: Dict[str, str],
    coined_word: str,
) -> Tuple[str, str, List[str]]:
    """Build grounded Compact v2 & Simple v1 definitions from existing lexicon_2k roots."""
    src_text = gloss_hint.strip() if gloss_hint.strip() else phrase.strip()
    skip = {"a", "an", "the", "of"}
    al_roots: List[str] = []
    missing: List[str] = []
    for raw in src_text.replace("-", " ").split():
        low = raw.strip(".,!?;:()[]'\"").lower()
        if not low or low in skip:
            continue
        if low in eng_to_al:
            al_roots.append(eng_to_al[low])
        else:
            missing.append(low)

    if not al_roots:
        # Clean generic fallback using verified core words ('new', 'system')
        for fb in ("new", "system"):
            if fb in eng_to_al:
                al_roots.append(eng_to_al[fb])

    be_w = eng_to_al.get("be", "o")
    def_v2 = " ".join([coined_word] + al_roots)
    def_v1 = " ".join([coined_word, be_w] + al_roots)
    return def_v2, def_v1, missing


def render_prefix_table_md() -> List[str]:
    lines = [
        "## Phonosemantic Prefixes (All 32 Content Syllables)",
        "",
        "| Prefix | Key | POS Group | Role | Examples |",
        "|---|---|---|---|---|",
    ]
    for pc in PREFIX_CLASSES:
        lines.append(f"| `{pc.prefix}-` | `{pc.key}` | {pc.pos_group} | {pc.label} | {pc.description} |")
    lines.append("")
    return lines


def print_prefix_table():
    print("\n" + "=" * 78)
    print("PHONOSEMANTIC PREFIX TABLE (32 content syllables; 'u-' reserved for grammar)")
    print("=" * 78)
    last_grp = ""
    for pc in PREFIX_CLASSES:
        if pc.pos_group != last_grp:
            last_grp = pc.pos_group
            print(f"\n[{last_grp.upper()}]")
        print(f"  {pc.prefix + '-':4s} {pc.key:15s} {pc.label:28s} | {pc.description}")