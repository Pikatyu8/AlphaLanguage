import csv
import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

from src.core.config import Lexicon2KConfig
from src.v9_lexicon2k.grammar import ALL_SYLLABLES, GRAMMAR_MARKERS, iter_content_words

# Preferred canonical POS when a headword appears multiple times in CEFR-J
POS_PRIORITY: Dict[str, int] = {
    "verb": 0,
    "noun": 1,
    "adjective": 2,
    "adverb": 3,
    "conjunction": 4,
    "preposition": 5,
    "pronoun": 6,
    "determiner": 7,
    "number": 8,
    "modal auxiliary": 9,
}

LEVEL_ORDER: Dict[str, int] = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
SKIP_WORDS = {
    "a", "an", "the", "ok", "okay", "tv", "cd", "dvd", "mr", "mrs", "ms", "dr",
    # Strip English irregular inflections and duplicates of reserved 'u' grammar markers
    "am", "is", "are", "was", "were", "been", "being",
    "has", "had", "does", "did", "done", "not",
}

# Keep station concepts in the 2k lexicon at their REAL English frequency rank
DOMAIN_CONCEPTS: List[Tuple[str, str]] = [
    ("drone", "noun"), ("valve", "noun"), ("gate", "noun"), ("sensor", "noun"),
    ("beacon", "noun"), ("core", "noun"), ("tank", "noun"), ("relay", "noun"),
    ("repair", "verb"), ("cool", "verb"), ("unlock", "verb"), ("purge", "verb"),
    ("scan", "verb"), ("reboot", "verb"), ("broken", "adjective"), ("jammed", "adjective"),
    ("leaking", "adjective"), ("offline", "adjective"),
    ("northwest", "noun"), ("northeast", "noun"), ("southwest", "noun"), ("southeast", "noun"),
]


@dataclass
class Lex2KEntry:
    rank: int
    english: str
    pos: str
    cefr: str
    freq: int
    word: str
    syls: List[str]
    other_pos: str = ""


def _load_frequencies(freq_csv: str) -> Dict[str, int]:
    if not os.path.exists(freq_csv):
        raise FileNotFoundError(
            f"Frequency CSV not found at '{freq_csv}'. Check data/words_cefr/datasets/."
        )
    freqs: Dict[str, int] = {}
    with open(freq_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            w = (row.get("Word") or "").strip().lower()
            raw_f = (row.get("Frequency count") or "0").strip()
            if not w:
                continue
            try:
                val = int(float(raw_f))
            except ValueError:
                val = 0
            if val > freqs.get(w, -1):
                freqs[w] = val
    return freqs


def _load_cefr_lemmas(
    cefr_csv: str, allowed_levels: List[str]
) -> Dict[str, Tuple[str, str, List[str]]]:
    if not os.path.exists(cefr_csv):
        raise FileNotFoundError(
            f"CEFR CSV not found at '{cefr_csv}'. Check data/words_cefr/datasets/."
        )
    allowed = set(allowed_levels)
    # word -> (canonical_pos, best_cefr, all_seen_pos)
    best: Dict[str, Tuple[str, str, List[str]]] = {}
    with open(cefr_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            hw = (row.get("headword") or "").strip().lower()
            pos = (row.get("pos") or "other").strip().lower()
            lvl = (row.get("CEFR") or "").strip().upper()
            if lvl not in allowed:
                continue
            if hw in SKIP_WORDS or not re.fullmatch(r"[a-z]+", hw):
                continue
            if len(hw) == 1 and hw != "i":
                continue

            if hw not in best:
                best[hw] = (pos, lvl, [pos])
            else:
                cur_pos, cur_lvl, all_p = best[hw]
                if pos not in all_p:
                    all_p.append(pos)
                cur_key = (LEVEL_ORDER.get(cur_lvl, 9), POS_PRIORITY.get(cur_pos, 99))
                new_key = (LEVEL_ORDER.get(lvl, 9), POS_PRIORITY.get(pos, 99))
                if new_key < cur_key:
                    best[hw] = (pos, lvl, all_p)
                else:
                    best[hw] = (cur_pos, cur_lvl, all_p)
    return best


def _render_md_2k(entries: List[Lex2KEntry], cfg: Lexicon2KConfig) -> str:
    lines = [
        "# AlphaLanguage 2K Lexicon (CEFR A1-B1 + Google Books Zipf)",
        "",
        f"- **Total lexical roots:** {len(entries)}",
        f"- **Grammar markers (u-prefix):** {len(GRAMMAR_MARKERS)}",
        f"- **Syllable inventory ({len(ALL_SYLLABLES)}):** `{', '.join(ALL_SYLLABLES)}`",
        "- **Rule:** Content roots NEVER contain `u`. All grammar markers start with `u`.",
        "",
        "## Productive Grammar Markers",
        "",
        "| Key | Marker | Group | Meaning |",
        "|---|---|---|---|",
    ]
    for key, (marker, grp, meaning) in GRAMMAR_MARKERS.items():
        lines.append(f"| `{key}` | `{marker}` | {grp} | {meaning} |")

    lines.extend(
        [
            "",
            "## Lexical Roots (Sorted by Real Frequency)",
            "",
            "| Rank | AlphaLang | English | POS | CEFR | Google Freq | Other POS (derive) |",
            "|---:|---|---|---|---|---:|---|",
        ]
    )
    for e in entries[:300]:
        lines.append(
            f"| {e.rank} | `{e.word}` | {e.english} | {e.pos} | {e.cefr} | {e.freq:,} | {e.other_pos} |"
        )
    if len(entries) > 300:
        lines.append("")
        lines.append(f"> Showing top 300 of {len(entries)} entries. Full dictionary is in `{cfg.wiki_json}`.")
    lines.append("")
    return "\n".join(lines)


def build_and_save_lexicon_2k(cfg: Lexicon2KConfig) -> List[Lex2KEntry]:
    freqs = _load_frequencies(cfg.freq_csv)
    lemmas = _load_cefr_lemmas(cfg.cefr_csv, cfg.allowed_levels)

    # Ensure domain concepts are present at their true real-world frequency
    for dw, dpos in DOMAIN_CONCEPTS:
        if dw not in lemmas:
            lemmas[dw] = (dpos, "DOM", [dpos])

    candidates = []
    for hw, (pos, lvl, all_p) in lemmas.items():
        others = ", ".join(p for p in all_p if p != pos)
        candidates.append((freqs.get(hw, 0), LEVEL_ORDER.get(lvl, 9), hw, pos, lvl, others))

    # Strict real-world Zipf order: highest Google Books frequency first!
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    # Keep top target_vocab_size plus any domain words that ranked lower
    selected = candidates[: cfg.target_vocab_size]
    selected_words = {item[2] for item in selected}
    domain_set = {dw for dw, _ in DOMAIN_CONCEPTS}
    for item in candidates[cfg.target_vocab_size :]:
        if item[2] in domain_set and item[2] not in selected_words:
            selected.append(item)

    selected.sort(key=lambda item: (-item[0], item[1], item[2]))

    gen = iter_content_words(cfg.max_syl)
    entries: List[Lex2KEntry] = []
    for rank, (freq, _, hw, pos, lvl, others) in enumerate(selected, 1):
        word, syls = next(gen)
        entries.append(
            Lex2KEntry(
                rank=rank,
                english=hw,
                pos=pos,
                cefr=lvl,
                freq=freq,
                word=word,
                syls=syls,
                other_pos=others,
            )
        )

    os.makedirs(os.path.dirname(cfg.wiki_json), exist_ok=True)
    payload = {
        "version": 1,
        "syllables": ALL_SYLLABLES,
        "grammar_markers": {
            k: {"marker": v[0], "group": v[1], "meaning": v[2]}
            for k, v in GRAMMAR_MARKERS.items()
        },
        "entries": [asdict(e) for e in entries],
    }
    with open(cfg.wiki_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(cfg.wiki_md, "w", encoding="utf-8") as f:
        f.write(_render_md_2k(entries, cfg))

    len1 = sum(1 for e in entries if len(e.syls) == 1)
    len2 = sum(1 for e in entries if len(e.syls) == 2)
    len3 = sum(1 for e in entries if len(e.syls) == 3)
    core_entry = next((e for e in entries if e.english == "core"), None)
    print(
        f"Built {len(entries)} unambiguous roots "
        f"(1-syl: {len1}, 2-syl: {len2}, 3-syl: {len3}) -> '{cfg.wiki_json}' & '{cfg.wiki_md}'"
    )
    if core_entry:
        print(
            f"Sanity check: 'core' is rank #{core_entry.rank} = '{core_entry.word}' "
            f"({len(core_entry.syls)} syl, freq={core_entry.freq:,})!"
        )
    return entries


def load_lexicon_2k(cfg: Lexicon2KConfig) -> List[Lex2KEntry]:
    with open(cfg.wiki_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [Lex2KEntry(**item) for item in raw["entries"]]