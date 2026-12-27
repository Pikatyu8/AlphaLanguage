from typing import Dict, Iterator, List, Tuple

# Exactly 33 pronounceable syllables:
# - 32 content syllables (no 'u') used for lexical roots
# - 'u' reserved exclusively for grammatical morphemes & radio control tokens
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

# Iconic 7-consonant grammar matrix (ALL 28 u+CV slots assigned, zero overlap) + 'u' (NEG):
#   uk- : core tense (PAST, PRES, FUT, PROG)
#   um- : aspect / quantifier tier 2 (PERF, COND, SOME, NONE)
#   ul- : core number (SG, DU, PL, ALL)
#   ut- : relation arity 2x2 matrix (1:1, 1:N, N:1, N:M)
#   us- : sentence stance: mood + voice (DECL, Q, IMP, PASS)
#   ur- : regular POS derivation (VERB, NOM, ADJ, ADV)
#   un- : syntactic role / case prefixes (AGT, PAT, CAUS, TGT)
GRAMMAR_MARKERS: Dict[str, Tuple[str, str, str]] = {
    # Polarity
    "NEG":     ("u",   "Polarity", "not / negation"),
    # Core Tense (uk-)
    "PAST":    ("uka", "Tense",    "past tense"),
    "PRES":    ("uke", "Tense",    "present tense"),
    "FUT":     ("uki", "Tense",    "future tense"),
    "PROG":    ("uko", "Tense",    "ongoing / progressive"),
    # Aspect / Quantifier tier 2 (um-)
    "PERF":    ("uma", "Tense",    "completed / perfect"),
    "COND":    ("ume", "Tense",    "conditional / would"),
    "SOME":    ("umi", "Number",   "some"),
    "NONE":    ("umo", "Number",   "none / zero"),
    # Core Number (ul-)
    "SG":      ("ula", "Number",   "singular (1)"),
    "DU":      ("ule", "Number",   "dual (2)"),
    "PL":      ("uli", "Number",   "plural (many)"),
    "ALL":     ("ulo", "Number",   "all / every"),
    # Relation Topology / Arity 2x2 (ut-)
    "REL_1_1": ("uta", "Arity",    "one-to-one (1:1)"),
    "REL_1_N": ("ute", "Arity",    "one-to-many (1:N)"),
    "REL_N_1": ("uti", "Arity",    "many-to-one (N:1)"),
    "REL_N_M": ("uto", "Arity",    "many-to-many (N:M)"),
    # Stance: Mood + Voice (us-)
    "DECL":    ("usa", "Mood",     "declarative statement"),
    "Q":       ("use", "Mood",     "question marker"),
    "IMP":     ("usi", "Mood",     "command / imperative"),
    "PASS":    ("uso", "Voice",    "passive voice (obj -> subj)"),
    # Word-Class Derivation (ur-)
    "VERB":    ("ura", "Derive",   "verbalizer (make verb)"),
    "NOM":     ("ure", "Derive",   "nominalizer (make noun)"),
    "ADJ":     ("uri", "Derive",   "adjectivizer (make adj)"),
    "ADV":     ("uro", "Derive",   "adverbializer (make adv)"),
    # Syntactic Role / Case Prefixes (un-)
    "AGT":     ("una", "Role",     "agent / subject role"),
    "PAT":     ("une", "Role",     "patient / object role"),
    "CAUS":    ("uni", "Role",     "cause / condition role"),
    "TGT":     ("uno", "Role",     "target / destination role"),
}

# Unused u+V slots reserved strictly as prefix / concord / explicit-default markers
# (never collide with content roots or u+CV markers)
PREFIX_MARKERS: Dict[str, str] = {
    "AFF":   "ua",   # explicit affirmative polarity (suffix/prefix)
    "EFF":   "ue",   # effect / outcome role prefix (pairs with CAUS 'uni')
    "CLASS": "ui",   # phonosemantic class concord prefix: ui + <leading content syl>
    "ACT":   "uo",   # explicit active voice (contrasts with PASS 'uso')
}

ROLE_PREFIX_VALUES = {
    GRAMMAR_MARKERS["AGT"][0],
    GRAMMAR_MARKERS["PAT"][0],
    GRAMMAR_MARKERS["CAUS"][0],
    GRAMMAR_MARKERS["TGT"][0],
    PREFIX_MARKERS["EFF"],
}
ALL_PREFIX_VALUES = ROLE_PREFIX_VALUES | {
    PREFIX_MARKERS["AFF"],
    PREFIX_MARKERS["CLASS"],
    PREFIX_MARKERS["ACT"],
}

# High-contrast, medial-'u' radio control tokens:
# - Zero collision with lexicon_2k roots (which never contain 'u')
# - Zero collision with u-initial GRAMMAR_MARKERS
# - Zero shared CV syllables between AFF/NEG or ACT/PASS; no 3+ vowel clusters
RADIO_AFF = "lauloso"   # la-u-lo-so  ({l, s} / {a, o})
RADIO_NEG = "keumiki"   # ke-u-mi-ki  ({k, m} / {e, i})
RADIO_ACT = "taura"     # ta-u-ra     ({t, r} / {a})
RADIO_PASS = "neuso"    # ne-u-so     ({n, s} / {e, o})
RADIO_RB = "sauti"      # sa-u-ti     (explicit readback delimiter)
RADIO_CONTROL_TOKENS = {RADIO_AFF, RADIO_NEG, RADIO_ACT, RADIO_PASS, RADIO_RB}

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