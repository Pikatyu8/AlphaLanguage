import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from src.core.config import Lexicon2KConfig
from src.v9_lexicon2k.build_lexicon import load_lexicon_2k
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    encode_phrase_syllables,
)

# All roots verified against DOMAIN_CONCEPTS, ambient_vocab, and DICTIONARY_2K top-300
TACTICAL_ENTITIES = ["valve", "sensor", "beacon", "core", "tank", "relay"]
TACTICAL_SIGNALS = ["red", "blue", "green", "gold", "white", "black"]
TACTICAL_CONDS = ["broken", "jammed", "leaking", "offline", "hot", "cold"]
TACTICAL_ACTIONS = ["repair", "cool", "unlock", "purge", "scan", "reboot"]
TACTICAL_ROOMS = ["northwest", "center", "northeast", "southwest", "south", "southeast"]

GATE_NUM_WORDS = ["one", "two", "three"]

TAC_HEAD_SPECS: List[Tuple[str, int]] = [
    ("arity", len(ARITY_KEYS)),
    ("hazard_bank", 3),
    ("o1_ent", len(TACTICAL_ENTITIES)),
    ("o1_sig", len(TACTICAL_SIGNALS)),
    ("o1_cond", len(TACTICAL_CONDS)),
    ("o1_act", len(TACTICAL_ACTIONS)),
    ("o1_room", len(TACTICAL_ROOMS)),
    ("o2_ent", len(TACTICAL_ENTITIES)),
    ("o2_sig", len(TACTICAL_SIGNALS)),
    ("o2_cond", len(TACTICAL_CONDS)),
    ("o2_act", len(TACTICAL_ACTIONS)),
    ("o2_room", len(TACTICAL_ROOMS)),
    ("o3_ent", len(TACTICAL_ENTITIES)),
    ("o3_sig", len(TACTICAL_SIGNALS)),
    ("o3_cond", len(TACTICAL_CONDS)),
    ("o3_act", len(TACTICAL_ACTIONS)),
    ("o3_room", len(TACTICAL_ROOMS)),
]
TAC_HEAD_NAMES = [n for n, _ in TAC_HEAD_SPECS]
TAC_HEAD_DIMS = dict(TAC_HEAD_SPECS)

REQUIRED_EXTRA_WORDS = [
    "first", "second", "last", "then", "therefore", "but",
    "gate", "one", "two", "three", "if", "go", "problem",
]

@dataclass
class TacticalVocab:
    by_en: Dict[str, str]

    def w(self, english: str) -> str:
        return self.by_en[english]

def load_tactical_vocab(lex_cfg: Lexicon2KConfig | None = None) -> TacticalVocab:
    cfg = lex_cfg if lex_cfg is not None else Lexicon2KConfig()
    by_en = {e.english: e.word for e in load_lexicon_2k(cfg)}
    needed = (
        TACTICAL_ENTITIES + TACTICAL_SIGNALS + TACTICAL_CONDS
        + TACTICAL_ACTIONS + TACTICAL_ROOMS + REQUIRED_EXTRA_WORDS
    )
    missing = [w for w in needed if w not in by_en]
    if missing:
        raise KeyError(f"Missing tactical root(s) in '{cfg.wiki_json}': {missing}")
    return TacticalVocab(by_en=by_en)

def sample_tactical_missions(n: int, device: torch.device) -> Dict[str, torch.Tensor]:
    arity = torch.randint(0, len(ARITY_KEYS), (n,), device=device)
    hazard = torch.randint(0, 3, (n,), device=device)

    # Distinct rooms for O1, O2, O3 (and decoy uses a 4th room inside env_tac)
    room_perm = torch.rand((n, len(TACTICAL_ROOMS)), device=device).argsort(dim=-1)
    # Distinct (entity, signal) pairs guaranteed across objectives
    ent_perm = torch.rand((n, len(TACTICAL_ENTITIES)), device=device).argsort(dim=-1)
    sig_perm = torch.rand((n, len(TACTICAL_SIGNALS)), device=device).argsort(dim=-1)

    out: Dict[str, torch.Tensor] = {"arity": arity, "hazard_bank": hazard}
    for k in range(1, 4):
        out[f"o{k}_ent"] = ent_perm[:, k - 1]
        out[f"o{k}_sig"] = sig_perm[:, k - 1]
        out[f"o{k}_cond"] = torch.randint(0, len(TACTICAL_CONDS), (n,), device=device)
        out[f"o{k}_act"] = torch.randint(0, len(TACTICAL_ACTIONS), (n,), device=device)
        out[f"o{k}_room"] = room_perm[:, k - 1]
    return out

def format_briefing_row(
    vocab: TacticalVocab, row: Dict[str, int]
) -> Tuple[List[str], List[str], str]:
    al: List[str] = [
        GRAMMAR_MARKERS["IMP"][0],
        GRAMMAR_MARKERS["PRES"][0],
        GRAMMAR_MARKERS[ARITY_KEYS[row["arity"]]][0],
    ]
    en: List[str] = ["IMP", "PRES", ARITY_KEYS[row["arity"]]]

    # Use English keys for vocab.w(); they resolve to ema (then), koni (therefore), se (but)
    ord_words = [("first", "then"), ("second", "therefore"), ("last", "but")]
    summary_parts: List[str] = []

    for k in (1, 2, 3):
        ord_en, conn_en = ord_words[k - 1]
        sig = TACTICAL_SIGNALS[row[f"o{k}_sig"]]
        ent = TACTICAL_ENTITIES[row[f"o{k}_ent"]]
        cnd = TACTICAL_CONDS[row[f"o{k}_cond"]]
        act = TACTICAL_ACTIONS[row[f"o{k}_act"]]
        rm = TACTICAL_ROOMS[row[f"o{k}_room"]]

        al.extend([vocab.w(ord_en), vocab.w(sig), vocab.w(ent), vocab.w(cnd), vocab.w(act), vocab.w(rm)])
        en.extend([ord_en, sig, ent, cnd, act, rm])
        al.append(vocab.w(conn_en))
        en.append(conn_en)
        summary_parts.append(f"O{k}:{sig} {ent}({cnd})->{act}@{rm}")

    gw = GATE_NUM_WORDS[row["hazard_bank"]]
    al.extend([
        GRAMMAR_MARKERS["NEG"][0],
        vocab.w("gate"),
        vocab.w(gw),
        vocab.w("if"),
        vocab.w("problem"),
        GRAMMAR_MARKERS["NEG"][0],
        vocab.w("go"),
    ])
    en.extend(["NOT", "gate", gw, "if", "problem", "NOT", "go"])

    summary = (
        f"[{ARITY_KEYS[row['arity']]}] "
        + " | ".join(summary_parts)
        + f" | AVOID gate-{gw}"
    )
    return al, en, summary

def render_tactical_briefings(
    vocab: TacticalVocab,
    missions: Dict[str, torch.Tensor],
    max_seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[str]]:
    cpu_m = {k: v.cpu().tolist() for k, v in missions.items()}
    n = len(cpu_m["arity"])
    seqs: List[List[int]] = []
    summaries: List[str] = []

    for i in range(n):
        row = {k: cpu_m[k][i] for k in TAC_HEAD_NAMES}
        al, _, sm = format_briefing_row(vocab, row)
        ids = encode_phrase_syllables(al, max_seq_len)
        # Guard against silent truncation
        if len(al) > 0 and ids[-1] != 0:
            raise ValueError(
                f"Tactical briefing filled max_seq_len={max_seq_len} (increase TacticalConfig.max_seq_len)."
            )
        seqs.append(ids)
        summaries.append(sm)

    return torch.tensor(seqs, dtype=torch.long, device=device), summaries

def sample_single_briefing(
    vocab: TacticalVocab,
) -> Tuple[Dict[str, int], List[str], List[str], str]:
    m = sample_tactical_missions(1, torch.device("cpu"))
    row = {k: int(v[0].item()) for k, v in m.items()}
    al, en, sm = format_briefing_row(vocab, row)
    return row, al, en, sm