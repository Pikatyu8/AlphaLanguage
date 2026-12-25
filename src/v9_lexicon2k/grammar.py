from typing import Dict, Iterator, List, Tuple

# Exactly 33 pronounceable syllables:
# - 32 content syllables (no 'u') used for lexical roots
# - 'u' reserved exclusively for grammatical marker prefixes
CONTENT_VOWELS: List[str] = ["a", "e", "i", "o"]
CONSONANTS: List[str] = ["k", "m", "n", "r", "s", "t", "l"]
CONTENT_CV: List[str] = [c + v for c in CONSONANTS for v in CONTENT_VOWELS]
CONTENT_SYLS: List[str] = CONTENT_VOWELS + CONTENT_CV
ALL_SYLLABLES: List[str] = CONTENT_SYLS + ["u"]  # Length == 33

# Special syllable-sequence tokens for MorphemeTransformer
PAD_TOK = 0
SPACE_TOK = 1
SYL_TO_ID: Dict[str, int] = {s: i + 2 for i, s in enumerate(ALL_SYLLABLES)}
ID_TO_SYL: List[str] = ["<PAD>", " "] + ALL_SYLLABLES
SYL_VOCAB_SIZE = len(ID_TO_SYL)  # 35

# Productive grammar markers (ALL start with 'u' -> zero collision with roots!)
GRAMMAR_MARKERS: Dict[str, Tuple[str, str, str]] = {
    # Polarity
    "NEG":     ("u",   "Polarity", "not / negation"),
    # Relation arity / cardinality
    "REL_1_1": ("una", "Arity",    "one-to-one (1:1)"),
    "REL_1_N": ("ura", "Arity",    "one-to-many (1:N)"),
    "REL_N_1": ("usa", "Arity",    "many-to-one (N:1)"),
    "REL_N_M": ("uta", "Arity",    "many-to-many (N:M)"),
    # Tense / Aspect
    "PAST":    ("uka", "Tense",    "past tense"),
    "PRES":    ("uke", "Tense",    "present tense"),
    "FUT":     ("uki", "Tense",    "future tense"),
    "PROG":    ("uko", "Tense",    "ongoing / progressive"),
    "PERF":    ("uma", "Tense",    "completed / perfect"),
    "COND":    ("ume", "Tense",    "conditional / would"),
    # Number / Quantifier
    "SG":      ("ula", "Number",   "singular (1)"),
    "DU":      ("ule", "Number",   "dual (2)"),
    "PL":      ("uli", "Number",   "plural (many)"),
    "ALL":     ("ulo", "Number",   "all / every"),
    "SOME":    ("umi", "Number",   "some"),
    "NONE":    ("umo", "Number",   "none / zero"),
    # Mood / Voice / Regular Derivation
    "Q":       ("une", "Mood",     "question marker"),
    "IMP":     ("uni", "Mood",     "command / imperative"),
    "PASS":    ("uno", "Voice",    "passive voice (obj -> subj)"),
    "NOM":     ("ure", "Derive",   "nominalizer (make noun)"),
    "ADJ":     ("uri", "Derive",   "adjectivizer (make adj)"),
    "ADV":     ("uro", "Derive",   "adverbializer (make adv)"),
}

TENSE_KEYS = ["PAST", "PRES", "FUT", "PROG", "PERF", "COND"]
NUMBER_KEYS = ["SG", "DU", "PL", "ALL", "SOME", "NONE"]
ARITY_KEYS = ["REL_1_1", "REL_1_N", "REL_N_1", "REL_N_M"]


def _is_valid_transition(prev_syl: str, next_syl: str) -> bool:
    if prev_syl == next_syl:
        return False
    # Prevent CV -> V ending vowel clash (e.g., ka+a, ri+i, lo+o)
    if len(next_syl) == 1 and prev_syl[-1] == next_syl:
        return False
    return True


def iter_content_words(max_syl: int = 3) -> Iterator[Tuple[str, List[str]]]:
    # Yield valid phonotactic roots strictly shortest-first (Zipf-optimal ordering)
    for s0 in CONTENT_SYLS:
        yield s0, [s0]
    if max_syl < 2:
        return
    for s0 in CONTENT_SYLS:
        for s1 in CONTENT_SYLS:
            if _is_valid_transition(s0, s1):
                yield s0 + s1, [s0, s1]
    if max_syl < 3:
        return
    for s0 in CONTENT_SYLS:
        for s1 in CONTENT_SYLS:
            if not _is_valid_transition(s0, s1):
                continue
            for s2 in CONTENT_SYLS:
                if _is_valid_transition(s1, s2):
                    yield s0 + s1 + s2, [s0, s1, s2]


def parse_syllables(word: str) -> List[str]:
    clean = word.strip().lower()
    # Greedy longest-match: 2-char CV before 1-char vowels
    cv_set = set(CONTENT_CV)
    v_set = set(ALL_SYLLABLES) - cv_set
    out: List[str] = []
    pos = 0
    while pos < len(clean):
        if pos + 2 <= len(clean) and clean[pos : pos + 2] in cv_set:
            out.append(clean[pos : pos + 2])
            pos += 2
        elif clean[pos] in v_set:
            out.append(clean[pos])
            pos += 1
        else:
            raise ValueError(f"Cannot parse syllable at '{clean[pos:]}' in '{word}'.")
    return out


def encode_phrase_syllables(words: List[str], max_len: int) -> List[int]:
    ids: List[int] = []
    for wi, w in enumerate(words):
        if wi > 0:
            ids.append(SPACE_TOK)
        for syl in parse_syllables(w):
            ids.append(SYL_TO_ID[syl])
    if len(ids) > max_len:
        ids = ids[:max_len]
    else:
        ids.extend([PAD_TOK] * (max_len - len(ids)))
    return ids