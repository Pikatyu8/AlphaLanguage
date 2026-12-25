import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from src.core.config import ReadableConfig
from src.v5_readable.lexicon_env import ConceptMeta, word_idx_to_text

DEFAULT_WIKI_DIR = "agent_wiki"
LEXICON_JSON = "lexicon.json"
DICTIONARY_MD = "DICTIONARY.md"


@dataclass
class WikiEntry:
    category: str
    meaning: str
    word: str = ""
    syls: List[int] = field(default_factory=list)
    status: str = "candidate"   # "locked" | "candidate" | "unassigned"
    source: str = "emergent"    # "emergent" | "human"
    notes: str = ""


@dataclass
class WikiData:
    version: int
    phonemes: List[str]
    max_syl: int
    syntax_order: List[str]
    entries: List[WikiEntry]


def wiki_paths(wiki_dir: str = DEFAULT_WIKI_DIR) -> Tuple[str, str]:
    return (
        os.path.join(wiki_dir, LEXICON_JSON),
        os.path.join(wiki_dir, DICTIONARY_MD),
    )


def validate_phonotactics(syls: List[int], phonemes: List[str], max_syl: int) -> Tuple[bool, str]:
    if len(syls) == 0 or len(syls) > max_syl:
        return False, f"Word must contain 1..{max_syl} syllables."
    if syls[0] == 0:
        return False, "First syllable cannot be silent."

    seen_silent = False
    prev_i = -1
    for s in syls:
        if s < 0 or s >= len(phonemes):
            return False, f"Invalid syllable index: {s}."
        if s == 0:
            seen_silent = True
            continue
        if seen_silent:
            return False, "Non-silent syllable cannot follow a silent slot."
        if prev_i != -1:
            if s == prev_i:
                return False, f"Repeated consecutive syllable '{phonemes[s]}' is forbidden."
            if len(phonemes[s]) == 1 and phonemes[prev_i][-1] == phonemes[s]:
                return False, f"Vowel clash '{phonemes[prev_i]}+{phonemes[s]}' is forbidden."
        prev_i = s
    return True, "ok"


def parse_word_to_syls(
    word_str: str, phonemes: List[str], max_syl: int
) -> Tuple[Optional[List[int]], str]:
    # Greedy longest-match parser (CV syllables matched before single vowels)
    clean = word_str.strip().lower()
    if not clean:
        return None, "Empty word."

    indexed = [(i, p) for i, p in enumerate(phonemes) if i > 0 and p]
    indexed.sort(key=lambda item: -len(item[1]))

    result: List[int] = []
    pos = 0
    while pos < len(clean):
        matched = False
        for idx, ph in indexed:
            if clean.startswith(ph, pos):
                result.append(idx)
                pos += len(ph)
                matched = True
                break
        if not matched:
            return None, f"Cannot parse phonemes at '{clean[pos:]}' using {phonemes[1:]}."

    ok, msg = validate_phonotactics(result, phonemes, max_syl)
    if not ok:
        return None, msg

    padded = result + [0] * (max_syl - len(result))
    return padded, "ok"


def render_dictionary_md(wiki: WikiData) -> str:
    locked_cnt = sum(1 for e in wiki.entries if e.status == "locked")
    cand_cnt = sum(1 for e in wiki.entries if e.status == "candidate")
    unassigned_cnt = sum(1 for e in wiki.entries if e.status == "unassigned")

    lines = [
        "# AlphaLanguage Dictionary",
        "",
        f"- **Version:** {wiki.version}",
        f"- **Total concepts:** {len(wiki.entries)} "
        f"(locked: {locked_cnt}, candidate: {cand_cnt}, unassigned: {unassigned_cnt})",
        f"- **Phonemes:** `{', '.join(p for p in wiki.phonemes if p)}`",
        f"- **Max syllables per word:** {wiki.max_syl}",
        f"- **Default syntax order:** `{' '.join(wiki.syntax_order)}`",
        "",
        "> Edit statuses or add new concepts via `python main.py --mode wiki`.",
        "",
    ]

    cat_order: List[str] = []
    by_cat: Dict[str, List[WikiEntry]] = {}
    for e in wiki.entries:
        if e.category not in by_cat:
            cat_order.append(e.category)
            by_cat[e.category] = []
        by_cat[e.category].append(e)

    for cat in cat_order:
        lines.append(f"## {cat}")
        lines.append("")
        lines.append("| Meaning | Word | Syllables | Status | Source | Notes |")
        lines.append("|---|---|---|---|---|---|")
        for e in by_cat[cat]:
            syl_txt = (
                "-".join(wiki.phonemes[s] for s in e.syls if s != 0)
                if e.syls
                else "-"
            )
            word_txt = f"`{e.word}`" if e.word else "*(unassigned)*"
            badge = "locked" if e.status == "locked" else e.status
            notes_txt = e.notes.replace("|", "/")
            lines.append(
                f"| {e.meaning} | {word_txt} | {syl_txt} | {badge} | {e.source} | {notes_txt} |"
            )
        lines.append("")

    return "\n".join(lines)


def save_wiki(wiki: WikiData, wiki_dir: str = DEFAULT_WIKI_DIR):
    os.makedirs(wiki_dir, exist_ok=True)
    json_path, md_path = wiki_paths(wiki_dir)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(asdict(wiki), f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_dictionary_md(wiki))


def load_wiki(wiki_dir: str = DEFAULT_WIKI_DIR) -> WikiData:
    json_path, _ = wiki_paths(wiki_dir)
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    entries = [WikiEntry(**item) for item in raw["entries"]]
    return WikiData(
        version=raw["version"],
        phonemes=raw["phonemes"],
        max_syl=raw["max_syl"],
        syntax_order=raw["syntax_order"],
        entries=entries,
    )


def wiki_exists(wiki_dir: str = DEFAULT_WIKI_DIR) -> bool:
    json_path, _ = wiki_paths(wiki_dir)
    return os.path.exists(json_path)


def wiki_to_config_and_metas(
    wiki: WikiData, base_cfg: ReadableConfig
) -> Tuple[ReadableConfig, List[ConceptMeta], List[str]]:
    cat_order: List[str] = []
    by_cat: Dict[str, List[WikiEntry]] = {}
    for e in wiki.entries:
        if e.category not in by_cat:
            cat_order.append(e.category)
            by_cat[e.category] = []
        by_cat[e.category].append(e)

    attr_values = [[e.meaning for e in by_cat[cat]] for cat in cat_order]
    syntax_idx = [cat_order.index(c) for c in wiki.syntax_order if c in cat_order]
    for i in range(len(cat_order)):
        if i not in syntax_idx:
            syntax_idx.append(i)

    cfg = ReadableConfig(
        seed=base_cfg.seed,
        phonemes=list(wiki.phonemes),
        max_syl=wiki.max_syl,
        hidden_dim=base_cfg.hidden_dim,
        batch_size=base_cfg.batch_size,
        zipf_s=base_cfg.zipf_s,
        omit_prob=base_cfg.omit_prob,
        prefix_coef=base_cfg.prefix_coef,
        zipf_len_coef=base_cfg.zipf_len_coef,
        collision_coef=base_cfg.collision_coef,
        ckpt_path="bin/alpha_wiki.bin",
        attr_names=cat_order,
        attr_values=attr_values,
        syntax_order=syntax_idx,
    )

    # Build ConceptMeta aligned 1-to-1 with wiki.entries order
    cat_rank: Dict[str, int] = {c: 0 for c in cat_order}
    raw_items: List[Tuple[int, int, str, str, float]] = []
    for e in wiki.entries:
        c_idx = cat_order.index(e.category)
        v_idx = cat_rank[e.category]
        wt = 1.0 / ((v_idx + 1) ** cfg.zipf_s)
        raw_items.append((c_idx, v_idx, e.meaning, e.category, wt))
        cat_rank[e.category] += 1

    total_w = sum(item[4] for item in raw_items)
    metas = [
        ConceptMeta(
            cid=i,
            cat=cat,
            val=val,
            name=name,
            cat_name=cat_name,
            zipf_prob=wt / total_w,
        )
        for i, (cat, val, name, cat_name, wt) in enumerate(raw_items)
    ]
    return cfg, metas, cat_order


def export_wiki_from_sender(
    sender,
    metas: List[ConceptMeta],
    cfg: ReadableConfig,
    device,
    wiki_dir: str = DEFAULT_WIKI_DIR,
) -> WikiData:
    import torch

    sender.eval()
    cids = torch.arange(len(metas), device=device)
    with torch.no_grad():
        _, _, w_idx = sender.forward_concepts(cids, eval_mode=True)
    w_cpu = w_idx.cpu().tolist()

    entries = []
    for m, syls in zip(metas, w_cpu):
        entries.append(
            WikiEntry(
                category=m.cat_name,
                meaning=m.name,
                word=word_idx_to_text(syls, cfg),
                syls=syls,
                status="candidate",
                source="emergent",
                notes="",
            )
        )

    syntax_names = [cfg.attr_names[k] for k in cfg.syntax_order]
    wiki = WikiData(
        version=1,
        phonemes=list(cfg.phonemes),
        max_syl=cfg.max_syl,
        syntax_order=syntax_names,
        entries=entries,
    )
    save_wiki(wiki, wiki_dir)
    return wiki