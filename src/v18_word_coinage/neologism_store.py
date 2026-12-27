import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Set, Tuple

from src.core.config import Lexicon2KConfig
from src.v9_lexicon2k.build_lexicon import load_lexicon_2k
from src.v9_lexicon2k.grammar import (
    CONTENT_SYLS,
    GRAMMAR_MARKERS,
    _is_valid_transition,
    iter_content_words,
    parse_syllables,
)


@dataclass
class NeologismEntry:
    word: str
    syls: List[str]
    gloss: str
    definition_v2: str
    definition_v1: str
    source: str = "agent"        # "agent" | "human"
    status: str = "candidate"    # "candidate" | "locked"
    notes: str = ""
    tags: List[str] = field(default_factory=list)


def load_reserved_words(lex_cfg: Lexicon2KConfig | None = None) -> Set[str]:
    cfg = lex_cfg if lex_cfg is not None else Lexicon2KConfig()
    reserved = {e.word for e in load_lexicon_2k(cfg)}
    reserved.update(v[0] for v in GRAMMAR_MARKERS.values())
    return reserved


def validate_neologism_word(
    word: str,
    forbidden: Set[str],
    min_syl: int = 2,
    max_syl: int = 4,
) -> Tuple[bool, str, List[str]]:
    clean = word.strip().lower()
    if not clean:
        return False, "Word cannot be empty.", []
    try:
        syls = parse_syllables(clean)
    except ValueError as exc:
        return False, str(exc), []
    if "u" in syls:
        return False, "Grammar vowel 'u' is reserved and forbidden inside content roots.", []
    if len(syls) < min_syl or len(syls) > max_syl:
        return False, f"Neologism must contain {min_syl}..{max_syl} syllables (got {len(syls)}).", []
    for i in range(1, len(syls)):
        if not _is_valid_transition(syls[i - 1], syls[i]):
            return False, f"Invalid phonotactic transition '{syls[i - 1]}+{syls[i]}'.", []
    if clean in forbidden:
        return False, f"Collision: '{clean}' already exists in lexicon_2k, grammar markers, or neologisms.", []
    return True, "ok", syls


def build_free_3syl_pools(
    seed: int,
    train_pool_size: int = 22000,
    lex_cfg: Lexicon2KConfig | None = None,
) -> Tuple[List[str], List[str], Set[str]]:
    """Return disjoint (train_words, unseen_test_words, reserved_words) over free 3-syl slots."""
    reserved = load_reserved_words(lex_cfg)
    free_3syl = [
        w for w, s in iter_content_words(3)
        if len(s) == 3 and w not in reserved
    ]
    rng = random.Random(seed)
    rng.shuffle(free_3syl)
    split = min(train_pool_size, int(len(free_3syl) * 0.80))
    return free_3syl[:split], free_3syl[split:], reserved


def make_minimal_pair_triple(pool: List[str], pool_set: Set[str]) -> List[str]:
    """Generate 3 distinct 3-syl words sharing 2/3 syllables (1-syllable minimal pairs!)."""
    for _ in range(25):
        base = random.choice(pool)
        s0, s1, s2 = parse_syllables(base)
        cands_s2 = [
            s0 + s1 + nx
            for nx in CONTENT_SYLS
            if nx != s2 and _is_valid_transition(s1, nx) and (s0 + s1 + nx) in pool_set
        ]
        cands_s0 = [
            nx + s1 + s2
            for nx in CONTENT_SYLS
            if nx != s0 and _is_valid_transition(nx, s1) and (nx + s1 + s2) in pool_set
        ]
        if cands_s2 and cands_s0:
            w1 = random.choice(cands_s2)
            w2 = random.choice(cands_s0)
            if len({base, w1, w2}) == 3:
                return [base, w1, w2]
    return random.sample(pool, 3)


def coin_fresh_word(pool: List[str], existing_neo: List[NeologismEntry], reserved: Set[str]) -> Tuple[str, List[str]]:
    taken = reserved | {e.word for e in existing_neo}
    for _ in range(200):
        cand = random.choice(pool)
        if cand not in taken:
            return cand, parse_syllables(cand)
    raise RuntimeError("No free neologism slot found in candidate pool.")


def load_neologisms(path: str) -> List[NeologismEntry]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [NeologismEntry(**item) for item in raw.get("entries", [])]


def save_neologisms(entries: List[NeologismEntry], path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload: Dict[str, object] = {
        "version": 1,
        "count": len(entries),
        "rule": "Content neologisms never contain 'u'; verified collision-free against lexicon_2k.json.",
        "entries": [asdict(e) for e in entries],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)