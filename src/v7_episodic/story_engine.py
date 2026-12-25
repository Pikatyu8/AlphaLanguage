from typing import Dict, List, Tuple

import torch

from src.core.config import ReadableConfig
from src.v6_wiki.cli_wiki import init_wiki_from_readable
from src.v6_wiki.train_wiki import train_with_wiki_anchors
from src.v6_wiki.wiki_store import (
    DEFAULT_WIKI_DIR,
    WikiData,
    WikiEntry,
    load_wiki,
    save_wiki,
    wiki_exists,
)

NEW_NARRATIVE_CONCEPTS: List[Tuple[str, str]] = [
    ("Connector", "then"),
    ("Connector", "because"),
    ("Connector", "but"),
    ("Connector", "therefore"),
    ("Outcome", "succeeded"),
    ("Outcome", "failed"),
    ("Outcome", "blocked"),
    ("Outcome", "not"),
    ("EventVerb", "overheated"),
    ("EventVerb", "triggered"),
    ("EventVerb", "approached"),
    ("EventVerb", "attempted"),
    ("EventVerb", "stopped"),
    ("EventVerb", "needs"),
]

ENTITIES = ["drone", "valve", "gate", "sensor", "beacon", "core", "tank", "relay"]
SIGNALS = ["green", "red", "amber", "blue", "white", "gold"]
CONDITIONS = ["broken", "hot", "locked", "jammed", "leaking", "offline"]
ACTIONS = ["scan", "repair", "cool", "unlock", "purge", "reboot"]
SECTORS = ["northwest", "northeast", "southwest", "southeast"]

CHAIN_VERBS = ["triggered", "stopped"]
OBS_OUTCOMES = ["failed", "blocked", "not succeeded"]

PAD_ID = 0
SEP_ID = 1  # Clause period '.'


def ensure_narrative_wiki(
    base_cfg: ReadableConfig, device: torch.device, wiki_dir: str = DEFAULT_WIKI_DIR
) -> Tuple[WikiData, Dict[str, int], List[str]]:
    if not wiki_exists(wiki_dir):
        wiki = init_wiki_from_readable(base_cfg, device)
    else:
        wiki = load_wiki(wiki_dir)

    # Ensure all existing core words are strictly locked so none get reinvented
    changed_lock = False
    for e in wiki.entries:
        if e.word and e.status != "locked" and e.category in (
            "Entity",
            "Signal",
            "Condition",
            "Action",
            "Sector",
        ):
            e.status = "locked"
            changed_lock = True

    existing = {(e.category, e.meaning) for e in wiki.entries}
    added = 0
    for cat, name in NEW_NARRATIVE_CONCEPTS:
        if (cat, name) not in existing:
            wiki.entries.append(
                WikiEntry(
                    category=cat,
                    meaning=name,
                    word="",
                    syls=[],
                    status="unassigned",
                    source="episodic",
                )
            )
            if cat not in wiki.syntax_order:
                wiki.syntax_order.append(cat)
            added += 1

    if added > 0 or any(e.status == "unassigned" for e in wiki.entries):
        if changed_lock:
            save_wiki(wiki, wiki_dir)
        print(f"Expanding agent_wiki with {added} new narrative/causal concept(s)...")
        _, _, wiki = train_with_wiki_anchors(
            wiki, base_cfg, device, steps=2600, wiki_dir=wiki_dir
        )
    elif changed_lock:
        save_wiki(wiki, wiki_dir)

    # Token IDs: 0=<PAD>, 1='.', 2..N+1=wiki words
    word_to_id: Dict[str, int] = {}
    id_to_alpha: List[str] = ["<PAD>", "."]
    for i, e in enumerate(wiki.entries):
        word_to_id[e.meaning] = 2 + i
        id_to_alpha.append(e.word)

    return wiki, word_to_id, id_to_alpha


def sample_incidents(n: int, device: torch.device) -> Dict[str, torch.Tensor]:
    e1_ent = torch.randint(0, len(ENTITIES), (n,), device=device)
    e1_sig = torch.randint(0, len(SIGNALS), (n,), device=device)
    e1_cond = torch.randint(0, len(CONDITIONS), (n,), device=device)
    e1_sec = torch.randint(0, len(SECTORS), (n,), device=device)

    has_chain = (torch.rand((n,), device=device) < 0.75).long()
    chain_rel = torch.randint(0, 2, (n,), device=device)   # 0=triggered, 1=stopped
    chain_dir = torch.randint(0, 2, (n,), device=device)   # 0: E1->E2, 1: E2->E1 (order test!)
    e2_ent = (e1_ent + torch.randint(1, len(ENTITIES), (n,), device=device)) % len(ENTITIES)
    e2_sig = torch.randint(0, len(SIGNALS), (n,), device=device)
    e2_cond = torch.randint(0, len(CONDITIONS), (n,), device=device)
    e2_sec = (e1_sec + torch.randint(1, len(SECTORS), (n,), device=device)) % len(SECTORS)

    has_obs = (torch.rand((n,), device=device) < 0.75).long()
    obs_act = torch.randint(0, len(ACTIONS), (n,), device=device)
    obs_outcome = torch.randint(0, 3, (n,), device=device)  # 0=failed, 1=blocked, 2=not succeeded

    # Final rescue target: either E1 or (when chain exists) E2
    use_e2 = (has_chain == 1) & (torch.rand((n,), device=device) < 0.5)
    tgt_ent = torch.where(use_e2, e2_ent, e1_ent)
    tgt_sig = torch.where(use_e2, e2_sig, e1_sig)
    tgt_cond = torch.where(use_e2, e2_cond, e1_cond)
    tgt_sec = torch.where(use_e2, e2_sec, e1_sec)
    tgt_act = torch.randint(0, len(ACTIONS), (n,), device=device)

    return {
        "e1_ent": e1_ent,
        "e1_sig": e1_sig,
        "e1_cond": e1_cond,
        "e1_sec": e1_sec,
        "has_chain": has_chain,
        "chain_rel": chain_rel,
        "chain_dir": chain_dir,
        "e2_ent": e2_ent,
        "e2_sig": e2_sig,
        "e2_cond": e2_cond,
        "e2_sec": e2_sec,
        "has_obs": has_obs,
        "obs_act": obs_act,
        "obs_outcome": obs_outcome,
        "tgt_ent": tgt_ent,
        "tgt_sig": tgt_sig,
        "tgt_cond": tgt_cond,
        "tgt_sec": tgt_sec,
        "tgt_act": tgt_act,
    }


def _incident_row_to_meanings(inc_cpu: Dict[str, List[int]], i: int) -> List[str]:
    seq: List[str] = []
    # Event 1: root failure
    seq.extend(
        [
            SIGNALS[inc_cpu["e1_sig"][i]],
            ENTITIES[inc_cpu["e1_ent"][i]],
            CONDITIONS[inc_cpu["e1_cond"][i]],
            SECTORS[inc_cpu["e1_sec"][i]],
            ".",
        ]
    )

    # Event 2: causal cascade (role order distinguishes E1->E2 vs E2->E1)
    if inc_cpu["has_chain"][i]:
        verb = CHAIN_VERBS[inc_cpu["chain_rel"][i]]
        e1_w = ENTITIES[inc_cpu["e1_ent"][i]]
        e2_sig = SIGNALS[inc_cpu["e2_sig"][i]]
        e2_ent = ENTITIES[inc_cpu["e2_ent"][i]]
        e2_cond = CONDITIONS[inc_cpu["e2_cond"][i]]
        e2_sec = SECTORS[inc_cpu["e2_sec"][i]]
        if inc_cpu["chain_dir"][i] == 0:
            seq.extend(["then", e1_w, verb, e2_sig, e2_ent, e2_cond, e2_sec, "."])
        else:
            seq.extend(["because", e2_sig, e2_ent, e2_cond, e2_sec, verb, e1_w, "."])

    # Event 3: failed intervention / obstacle
    if inc_cpu["has_obs"][i]:
        act_w = ACTIONS[inc_cpu["obs_act"][i]]
        tgt_w = ENTITIES[inc_cpu["e1_ent"][i]]
        out_id = inc_cpu["obs_outcome"][i]
        seq.extend(["then", "drone", "attempted", act_w, tgt_w, "but", "gate"])
        if out_id == 0:
            seq.extend(["failed", "."])
        elif out_id == 1:
            seq.extend(["blocked", "."])
        else:
            seq.extend(["not", "succeeded", "."])

    # Event 4: final rescue order for 16x16 Executor
    seq.extend(
        [
            "therefore",
            SIGNALS[inc_cpu["tgt_sig"][i]],
            ENTITIES[inc_cpu["tgt_ent"][i]],
            CONDITIONS[inc_cpu["tgt_cond"][i]],
            "needs",
            ACTIONS[inc_cpu["tgt_act"][i]],
            SECTORS[inc_cpu["tgt_sec"][i]],
            ".",
        ]
    )
    return seq


def render_stories_to_ids(
    incidents: Dict[str, torch.Tensor],
    word_to_id: Dict[str, int],
    max_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[str]]:
    inc_cpu = {k: v.cpu().tolist() for k, v in incidents.items()}
    n = len(inc_cpu["e1_ent"])
    out = torch.zeros((n, max_len), dtype=torch.long)
    eng_texts: List[str] = []

    for i in range(n):
        words = _incident_row_to_meanings(inc_cpu, i)
        eng_texts.append(" ".join(words).replace(" .", "."))
        for pos, w in enumerate(words[:max_len]):
            out[i, pos] = SEP_ID if w == "." else word_to_id[w]

    return out.to(device), eng_texts


def story_ids_to_alpha(ids_row: List[int], id_to_alpha: List[str]) -> str:
    tokens = []
    for tid in ids_row:
        if tid == PAD_ID:
            break
        tokens.append(id_to_alpha[tid])
    return " ".join(tokens).replace(" .", ".")