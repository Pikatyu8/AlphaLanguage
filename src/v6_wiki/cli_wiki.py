import os
from collections import Counter

import torch

from src.core.config import ReadableConfig
from src.v5_readable.lexicon_env import build_concepts
from src.v5_readable.replay_readable import load_readable_checkpoint
from src.v6_wiki.train_wiki import train_with_wiki_anchors
from src.v6_wiki.wiki_store import (
    DEFAULT_WIKI_DIR,
    WikiData,
    WikiEntry,
    export_wiki_from_sender,
    load_wiki,
    parse_word_to_syls,
    save_wiki,
    wiki_exists,
)


def print_wiki(wiki: WikiData):
    counts = Counter(e.word for e in wiki.entries if e.word)
    homonyms = [w for w, c in counts.items() if c > 1]
    print("\n" + "=" * 78)
    print(
        f"AGENT WIKI v{wiki.version} | Concepts: {len(wiki.entries)} | "
        f"Locked: {sum(1 for e in wiki.entries if e.status == 'locked')} | "
        f"Homonyms: {len(homonyms)}"
    )
    print("=" * 78)

    cur_cat = ""
    for e in wiki.entries:
        if e.category != cur_cat:
            cur_cat = e.category
            print(f"\n[{cur_cat}]")
        w_str = e.word if e.word else "<unassigned>"
        dup = " [COLLISION]" if (e.word and counts[e.word] > 1) else ""
        tag = "LOCKED" if e.status == "locked" else e.status.upper()
        print(f"   {e.meaning:12s} = {w_str:10s}  [{tag:10s}] ({e.source}){dup}")


def init_wiki_from_readable(base_cfg: ReadableConfig, device: torch.device) -> WikiData:
    if not os.path.exists(base_cfg.ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint '{base_cfg.ckpt_path}' not found. "
            "Run 'python main.py --mode readable' first to generate the initial 30-word dictionary."
        )
    metas, _ = build_concepts(base_cfg)
    sender, _, _ = load_readable_checkpoint(base_cfg, len(metas), device, base_cfg.ckpt_path)
    wiki = export_wiki_from_sender(sender, metas, base_cfg, device, DEFAULT_WIKI_DIR)
    print(
        f"Exported {len(wiki.entries)} words from '{base_cfg.ckpt_path}' "
        f"to '{DEFAULT_WIKI_DIR}/lexicon.json' and '{DEFAULT_WIKI_DIR}/DICTIONARY.md'."
    )
    return wiki


def _find_entry(wiki: WikiData, query: str) -> WikiEntry | None:
    q = query.strip().lower()
    for e in wiki.entries:
        if e.meaning.lower() == q or f"{e.category}:{e.meaning}".lower() == q:
            return e
    return None


def wiki_interactive(wiki: WikiData, base_cfg: ReadableConfig, device: torch.device):
    print_wiki(wiki)
    print("\n" + "=" * 78)
    print("AGENT WIKI MANAGER")
    print("1 - Print current wiki dictionary")
    print("2 - Lock all words (or one word by name)")
    print("3 - Unlock a word (let AI rename it on next train)")
    print("4 - Add new concept(s) (e.g. Entity:turret, Signal:purple)")
    print("5 - Manually rename & lock a word (phonotactics + collision checked)")
    print("6 - Train with locked anchors (invents words for unassigned/candidate entries)")
    print("7 - Translate an English concept sequence using wiki")
    print("q - Quit")
    print("=" * 78)

    while True:
        cmd = input("\nSelect command [1-7 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            print_wiki(wiki)
        elif cmd == "2":
            target = input("Enter meaning to lock (or 'all'): ").strip().lower()
            if target == "all":
                for e in wiki.entries:
                    if e.word:
                        e.status = "locked"
                save_wiki(wiki, DEFAULT_WIKI_DIR)
                print("All assigned words locked.")
            else:
                e = _find_entry(wiki, target)
                if e and e.word:
                    e.status = "locked"
                    save_wiki(wiki, DEFAULT_WIKI_DIR)
                    print(f"Locked '{e.category}:{e.meaning}' = '{e.word}'.")
                else:
                    print("Entry not found or unassigned.")
        elif cmd == "3":
            target = input("Enter meaning to unlock: ").strip()
            e = _find_entry(wiki, target)
            if e:
                e.status = "candidate"
                save_wiki(wiki, DEFAULT_WIKI_DIR)
                print(f"Unlocked '{e.category}:{e.meaning}'.")
            else:
                print("Entry not found.")
        elif cmd == "4":
            raw = input("Enter new concepts as Category:meaning (comma-separated): ").strip()
            added = 0
            for item in raw.split(","):
                if ":" not in item:
                    continue
                cat, name = item.split(":", 1)
                cat, name = cat.strip(), name.strip().lower()
                if not cat or not name:
                    continue
                if any(e.category.lower() == cat.lower() and e.meaning.lower() == name for e in wiki.entries):
                    print(f"  Skipped duplicate '{cat}:{name}'.")
                    continue
                # Match existing category casing if present
                canonical_cat = next(
                    (e.category for e in wiki.entries if e.category.lower() == cat.lower()),
                    cat,
                )
                wiki.entries.append(
                    WikiEntry(
                        category=canonical_cat,
                        meaning=name,
                        word="",
                        syls=[],
                        status="unassigned",
                        source="human",
                    )
                )
                if canonical_cat not in wiki.syntax_order:
                    wiki.syntax_order.append(canonical_cat)
                added += 1
            if added > 0:
                save_wiki(wiki, DEFAULT_WIKI_DIR)
                print(f"Added {added} new concept(s). Run command [6] to invent words while keeping locked anchors!")
            else:
                print("No new concepts added.")
        elif cmd == "5":
            target = input("Enter meaning to rename: ").strip()
            e = _find_entry(wiki, target)
            if not e:
                print("Entry not found.")
                continue
            new_w = input(f"Enter new word for '{e.meaning}' using {wiki.phonemes[1:]}: ").strip().lower()
            syls, msg = parse_word_to_syls(new_w, wiki.phonemes, wiki.max_syl)
            if syls is None:
                print(f"Rejected: {msg}")
                continue
            clash = next((o for o in wiki.entries if o is not e and o.word == new_w), None)
            if clash is not None:
                print(f"Rejected: word '{new_w}' already assigned to '{clash.category}:{clash.meaning}'.")
                continue
            e.word = new_w
            e.syls = syls
            e.status = "locked"
            e.source = "human"
            save_wiki(wiki, DEFAULT_WIKI_DIR)
            print(f"Renamed & locked '{e.category}:{e.meaning}' = '{new_w}'.")
        elif cmd == "6":
            _, _, wiki = train_with_wiki_anchors(wiki, base_cfg, device, wiki_dir=DEFAULT_WIKI_DIR)
            print_wiki(wiki)
        elif cmd == "7":
            raw = input("Enter English meanings separated by space (e.g. red drone broken repair): ").strip().split()
            lookup = {e.meaning.lower(): e.word for e in wiki.entries if e.word}
            out = [lookup.get(tok.lower(), f"?({tok})") for tok in raw]
            print(f"  AlphaLang: >>> {' '.join(out)} <<<")


def run_wiki_mode(device: torch.device, action: str):
    base_cfg = ReadableConfig()
    if action == "init":
        wiki = init_wiki_from_readable(base_cfg, device)
        print_wiki(wiki)
    elif action == "train":
        if not wiki_exists(DEFAULT_WIKI_DIR):
            wiki = init_wiki_from_readable(base_cfg, device)
        else:
            wiki = load_wiki(DEFAULT_WIKI_DIR)
        train_with_wiki_anchors(wiki, base_cfg, device, wiki_dir=DEFAULT_WIKI_DIR)
        print_wiki(wiki)
    else:
        if not wiki_exists(DEFAULT_WIKI_DIR):
            wiki = init_wiki_from_readable(base_cfg, device)
        else:
            wiki = load_wiki(DEFAULT_WIKI_DIR)
        wiki_interactive(wiki, base_cfg, device)