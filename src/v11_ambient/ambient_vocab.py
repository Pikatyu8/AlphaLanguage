import random
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import torch

from src.core.config import AmbientConfig, Lexicon2KConfig
from src.v9_lexicon2k.build_lexicon import Lex2KEntry, load_lexicon_2k
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    TENSE_KEYS,
    encode_phrase_syllables,
)

MOOD_KEYS = ["DECL", "Q", "IMP"]

# Strictly disjoint, verified roots already present in agent_wiki/lexicon_2k.json
# tuple: (axis_name, words, omittable, words_requiring_ADJ_marker_uri)
LEXICAL_AXES: List[Tuple[str, List[str], bool, Set[str]]] = [
    ("time", ["morning", "day", "afternoon", "evening", "night"], False, set()),
    (
        "weather",
        ["clear", "sun", "rain", "snow", "wind", "storm"],
        False,
        {"sun", "rain", "snow", "wind", "storm"},
    ),
    ("humidity", ["dry", "wet", "steam"], True, {"steam"}),
    ("temperature", ["hot", "warm", "cool", "cold"], False, set()),
    ("light", ["bright", "dark", "pale", "soft", "sharp"], False, set()),
    (
        "atmosphere",
        ["quiet", "silent", "still", "fresh", "heavy", "strange", "empty", "wild"],
        True,
        set(),
    ),
    (
        "landmark",
        [
            "forest", "tree", "mountain", "hill", "valley", "river", "lake", "sea",
            "ocean", "desert", "beach", "island", "road", "bridge", "house", "city",
        ],
        False,
        set(),
    ),
    ("size", ["tiny", "small", "large", "huge", "wide", "narrow", "tall", "low"], False, set()),
    (
        "color",
        ["red", "blue", "green", "gold", "white", "black", "yellow", "gray"],
        True,
        set(),
    ),
    (
        "novelty",
        [
            "familiar", "usual", "common", "ordinary", "new",
            "old", "ancient", "unusual", "rare", "unknown",
        ],
        True,
        set(),
    ),
    ("verb", ["grow", "flow", "rise", "move", "appear", "remain"], False, set()),
    (
        "position",
        ["ahead", "behind", "left", "right", "above", "below", "inside", "outside"],
        False,
        set(),
    ),
    ("distance", ["here", "near", "far", "remote"], False, set()),
    ("perspective", ["front", "back", "side", "top", "edge", "center"], True, set()),
]

AXIS_LOOKUP: Dict[str, Tuple[List[str], bool, Set[str]]] = {
    name: (words, omit, adj_set) for name, words, omit, adj_set in LEXICAL_AXES
}

HEAD_SPECS: List[Tuple[str, int]] = (
    [
        ("mood", len(MOOD_KEYS)),
        ("tense", len(TENSE_KEYS)),
        ("temp_nom", 2),
        ("light_adv", 2),
        ("number", len(NUMBER_KEYS)),
        ("arity", len(ARITY_KEYS)),
        ("voice", 2),
        ("polarity", 2),
    ]
    + [(name, len(words) + (1 if omit else 0)) for name, words, omit, _ in LEXICAL_AXES]
)

HEAD_NAMES: List[str] = [name for name, _ in HEAD_SPECS]
HEAD_DIMS: Dict[str, int] = dict(HEAD_SPECS)

@dataclass
class AmbientLexicon:
    by_english: Dict[str, Lex2KEntry]

    def word_for(self, english: str) -> str:
        return self.by_english[english].word

    def entry_for(self, english: str) -> Lex2KEntry:
        return self.by_english[english]

def load_ambient_lexicon(lex_cfg: Lexicon2KConfig | None = None) -> AmbientLexicon:
    cfg = lex_cfg if lex_cfg is not None else Lexicon2KConfig()
    entries = load_lexicon_2k(cfg)
    by_en = {e.english: e for e in entries}
    missing = [
        f"{axis}:{w}"
        for axis, words, _, _ in LEXICAL_AXES
        for w in words
        if w not in by_en
    ]
    if missing:
        raise KeyError(f"Missing ambient root(s) in '{cfg.wiki_json}': {missing}")
    return AmbientLexicon(by_english=by_en)

def axis_value_label(axis: str, idx: int) -> str:
    if axis == "mood":
        return MOOD_KEYS[idx]
    if axis == "tense":
        return TENSE_KEYS[idx]
    if axis == "temp_nom":
        return "NOM" if idx == 1 else "bare"
    if axis == "light_adv":
        return "ADV" if idx == 1 else "bare"
    if axis == "number":
        return NUMBER_KEYS[idx]
    if axis == "arity":
        return ARITY_KEYS[idx]
    if axis == "voice":
        return "PASS" if idx == 1 else "ACT"
    if axis == "polarity":
        return "NEG" if idx == 1 else "AFF"
    words, omit, _ = AXIS_LOOKUP[axis]
    if omit:
        return "<none>" if idx == 0 else words[idx - 1]
    return words[idx]

def _append_lex_word(
    al_words: List[str],
    en_gloss: List[str],
    lex: AmbientLexicon,
    axis: str,
    idx: int,
) -> str | None:
    words, omit, adj_set = AXIS_LOOKUP[axis]
    if omit:
        if idx == 0:
            return None
        en = words[idx - 1]
    else:
        en = words[idx]

    al_words.append(lex.word_for(en))
    en_gloss.append(en)
    if en in adj_set:
        al_words.append(GRAMMAR_MARKERS["ADJ"][0])
        en_gloss.append("ADJ")
        return f"{en}(ADJ)"
    return en

def env_prefix_len(scene: Dict[str, int]) -> int:
    # Exact word count of Clause 1 (shared across ambient_vocab and world_gen ellipsis slicer)
    n = 5  # tense + time + weather + temperature + light
    if scene["mood"] != 0:
        n += 1
    w_word = AXIS_LOOKUP["weather"][0][scene["weather"]]
    if w_word in AXIS_LOOKUP["weather"][2]:
        n += 1
    if scene["humidity"] != 0:
        n += 1
        h_word = AXIS_LOOKUP["humidity"][0][scene["humidity"] - 1]
        if h_word in AXIS_LOOKUP["humidity"][2]:
            n += 1
    if scene["temp_nom"] == 1:
        n += 1
    if scene["light_adv"] == 1:
        n += 1
    if scene["atmosphere"] != 0:
        n += 1
    return n

def compose_ambient_sentence(
    lex: AmbientLexicon, scene: Dict[str, int]
) -> Tuple[List[str], List[str], str]:
    al_words: List[str] = []
    en_gloss: List[str] = []

    # Clause 1 (env context): [MOOD?] [TENSE] [time] [weather(+uri)] [humidity?(+uri)] [temp(+ure?)] [light(+uro?)] [atmo?]
    mk = MOOD_KEYS[scene["mood"]]
    if mk != "DECL":
        al_words.append(GRAMMAR_MARKERS[mk][0])
        en_gloss.append(mk)

    tk = TENSE_KEYS[scene["tense"]]
    al_words.append(GRAMMAR_MARKERS[tk][0])
    en_gloss.append(tk)

    time_s = _append_lex_word(al_words, en_gloss, lex, "time", scene["time"])
    w_s = _append_lex_word(al_words, en_gloss, lex, "weather", scene["weather"])
    hum_s = _append_lex_word(al_words, en_gloss, lex, "humidity", scene["humidity"])
    temp_s = _append_lex_word(al_words, en_gloss, lex, "temperature", scene["temperature"])
    if scene["temp_nom"] == 1:
        al_words.append(GRAMMAR_MARKERS["NOM"][0])
        en_gloss.append("NOM")
        temp_s = f"{temp_s}(NOM)"

    light_s = _append_lex_word(al_words, en_gloss, lex, "light", scene["light"])
    if scene["light_adv"] == 1:
        al_words.append(GRAMMAR_MARKERS["ADV"][0])
        en_gloss.append("ADV")
        light_s = f"{light_s}(ADV)"

    atmo_s = _append_lex_word(al_words, en_gloss, lex, "atmosphere", scene["atmosphere"])

    # Clause 2 (landmark): [landmark] [num] [size] [color?] [novelty?] [ARITY] [PASS?] [NEG?] [verb] [pos] [dist] [persp?]
    land_s = _append_lex_word(al_words, en_gloss, lex, "landmark", scene["landmark"])
    nk = NUMBER_KEYS[scene["number"]]
    al_words.append(GRAMMAR_MARKERS[nk][0])
    en_gloss.append(nk)

    size_s = _append_lex_word(al_words, en_gloss, lex, "size", scene["size"])
    col_s = _append_lex_word(al_words, en_gloss, lex, "color", scene["color"])
    nov_s = _append_lex_word(al_words, en_gloss, lex, "novelty", scene["novelty"])

    ak = ARITY_KEYS[scene["arity"]]
    al_words.append(GRAMMAR_MARKERS[ak][0])
    en_gloss.append(ak)

    voice_tag = "PASS " if scene["voice"] == 1 else ""
    if scene["voice"] == 1:
        al_words.append(GRAMMAR_MARKERS["PASS"][0])
        en_gloss.append("PASS")

    pol_prefix = ""
    if scene["polarity"] == 1:
        al_words.append(GRAMMAR_MARKERS["NEG"][0])
        en_gloss.append("NOT")
        pol_prefix = "NOT "

    verb_s = _append_lex_word(al_words, en_gloss, lex, "verb", scene["verb"])
    pos_s = _append_lex_word(al_words, en_gloss, lex, "position", scene["position"])
    dist_s = _append_lex_word(al_words, en_gloss, lex, "distance", scene["distance"])
    persp_s = _append_lex_word(al_words, en_gloss, lex, "perspective", scene["perspective"])

    mood_tag = f"[{mk}] " if mk != "DECL" else ""
    env_parts = [p for p in (time_s, w_s, hum_s, temp_s, light_s, atmo_s) if p]
    obj_parts = [p for p in (nk, size_s, col_s, nov_s, land_s) if p]
    loc_parts = [p for p in (pos_s, dist_s, f"view:{persp_s}" if persp_s else None) if p]
    summary = (
        f"{mood_tag}[{tk}] {', '.join(env_parts)} | "
        f"{' '.join(obj_parts)} [{ak}] -> {voice_tag}{pol_prefix}{verb_s} | {', '.join(loc_parts)}"
    )
    return al_words, en_gloss, summary

def sample_random_scene(omit_prob: float) -> Dict[str, int]:
    scene: Dict[str, int] = {
        "mood": random.randrange(len(MOOD_KEYS)),
        "tense": random.randrange(len(TENSE_KEYS)),
        "temp_nom": random.randrange(2),
        "light_adv": random.randrange(2),
        "number": random.randrange(len(NUMBER_KEYS)),
        "arity": random.randrange(len(ARITY_KEYS)),
        "voice": random.randrange(2),
        "polarity": random.randrange(2),
    }
    for name, words, omit, _ in LEXICAL_AXES:
        if omit:
            scene[name] = 0 if random.random() < omit_prob else random.randint(1, len(words))
        else:
            scene[name] = random.randrange(len(words))
    return scene

def generate_ambient_dataset(
    lex: AmbientLexicon, n: int, cfg: AmbientConfig
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    seq_list: List[List[int]] = []
    labels: Dict[str, List[int]] = {name: [] for name in HEAD_NAMES}

    for _ in range(n):
        sc = sample_random_scene(cfg.omit_prob)
        al_words, _, _ = compose_ambient_sentence(lex, sc)
        seq_list.append(encode_phrase_syllables(al_words, cfg.max_seq_len))
        for name in HEAD_NAMES:
            labels[name].append(sc[name])

    x = torch.tensor(seq_list, dtype=torch.long)
    y = {name: torch.tensor(vals, dtype=torch.long) for name, vals in labels.items()}
    return x, y