import os
import random
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import Lexicon2KConfig
from src.v9_lexicon2k.build_lexicon import (
    Lex2KEntry,
    build_and_save_lexicon_2k,
    load_lexicon_2k,
)
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    TENSE_KEYS,
    encode_phrase_syllables,
)
from src.v9_lexicon2k.morpheme_net import (
    MorphemeTransformer,
    compose_sentence_words,
    load_lex2k_ckpt,
    train_morpheme_transformer,
)


def _print_grammar_table():
    print("\n" + "=" * 72)
    print("PRODUCTIVE GRAMMAR MARKERS (all start with reserved vowel 'u')")
    print("=" * 72)
    for key, (marker, grp, desc) in GRAMMAR_MARKERS.items():
        print(f"  {key:8s} = {marker:4s}  [{grp:8s}]  {desc}")


def _print_top_words(entries: List[Lex2KEntry], limit: int = 25):
    print(f"\nTop {limit} most frequent words (real Google Books Zipf):")
    for e in entries[:limit]:
        print(f"  #{e.rank:<3d} {e.word:8s} = {e.english:12s} ({e.pos}, {e.cefr}, freq={e.freq:,})")


@torch.no_grad()
def _test_live_sentence(
    model: MorphemeTransformer,
    entries: List[Lex2KEntry],
    cfg: Lexicon2KConfig,
    device: torch.device,
):
    nouns = [i for i, e in enumerate(entries) if e.pos == "noun"]
    verbs = [i for i, e in enumerate(entries) if e.pos == "verb"]
    subj_i = random.choice(nouns)
    obj_i = random.choice(nouns)
    verb_i = random.choice(verbs)
    pol = random.randrange(2)
    tense_i = random.randrange(len(TENSE_KEYS))
    snum_i = random.randrange(len(NUMBER_KEYS))
    onum_i = random.randrange(len(NUMBER_KEYS))
    arity_i = random.randrange(len(ARITY_KEYS))
    voice = random.randrange(2)

    words = compose_sentence_words(
        entries, subj_i, verb_i, obj_i, pol, tense_i, snum_i, onum_i, arity_i, voice
    )
    ids = torch.tensor([encode_phrase_syllables(words, cfg.max_seq_len)], dtype=torch.long, device=device)
    out = model(ids)
    preds = {k: int(v[0].argmax(dim=-1).item()) for k, v in out.items()}

    neg_s = "NOT " if pol == 1 else ""
    print("\n" + "-" * 72)
    print(f"AlphaLang: >>> {' '.join(words)} <<<")
    print(
        f"Expected:  {neg_s}[{TENSE_KEYS[tense_i]}] "
        f"{entries[subj_i].english}({NUMBER_KEYS[snum_i]}) "
        f"--[{ARITY_KEYS[arity_i]} {entries[verb_i].english}]--> "
        f"{entries[obj_i].english}({NUMBER_KEYS[onum_i]}) "
        f"({'PASSIVE' if voice else 'ACTIVE'})"
    )
    print(
        f"Decoded:   {'NOT ' if preds['polarity'] else ''}[{TENSE_KEYS[preds['tense']]}] "
        f"{entries[preds['subj_root']].english}({NUMBER_KEYS[preds['subj_num']]}) "
        f"--[{ARITY_KEYS[preds['arity']]} {entries[preds['verb_root']].english}]--> "
        f"{entries[preds['obj_root']].english}({NUMBER_KEYS[preds['obj_num']]}) "
        f"({'PASSIVE' if preds['voice'] else 'ACTIVE'})"
    )


def run_lex2k_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = Lexicon2KConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage 2K Lexicon + MorphemeTransformer on {device} ({gpu_name})")

    if eval_only and os.path.exists(cfg.wiki_json):
        entries = load_lexicon_2k(cfg)
    else:
        entries = build_and_save_lexicon_2k(cfg)

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        model = load_lex2k_ckpt(cfg, len(entries), device, cfg.ckpt_path)
    else:
        model = train_morpheme_transformer(entries, cfg, device)

    _print_top_words(entries, limit=20)
    _print_grammar_table()

    eng_map: Dict[str, Lex2KEntry] = {e.english: e for e in entries}
    al_map: Dict[str, Lex2KEntry] = {e.word: e for e in entries}
    marker_inv: Dict[str, str] = {v[0]: f"{k} ({v[2]})" for k, v in GRAMMAR_MARKERS.items()}

    print("\n" + "=" * 72)
    print("2K LEXICON & MORPHEME INSPECTOR")
    print("1 - Lookup word (English or AlphaLanguage)")
    print("2 - Test MorphemeTransformer on a random sentence (tense/number/arity/voice)")
    print("3 - Translate English words / marker keys (e.g. NEG PAST drone PL REL_1_N repair valve SG)")
    print("4 - Reprint grammar marker table")
    print("q - Quit")
    print("=" * 72)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Lexicon 2K Ready",
            "2K Lexicon ready for command input.",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / 4 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            q = input("Enter English or AlphaLang word: ").strip().lower()
            if q in eng_map:
                e = eng_map[q]
                print(
                    f"  '{e.english}' -> '{e.word}' ({'-'.join(e.syls)}) | "
                    f"rank #{e.rank} | {e.pos} | {e.cefr} | freq={e.freq:,} | also: {e.other_pos or '-'}"
                )
            elif q in al_map:
                e = al_map[q]
                print(
                    f"  '{e.word}' ({'-'.join(e.syls)}) -> '{e.english}' | "
                    f"rank #{e.rank} | {e.pos} | {e.cefr}"
                )
            elif q in marker_inv:
                print(f"  Grammar marker '{q}' -> {marker_inv[q]}")
            elif q.upper() in GRAMMAR_MARKERS:
                m, g, d = GRAMMAR_MARKERS[q.upper()]
                print(f"  Marker '{q.upper()}' -> '{m}' [{g}] ({d})")
            else:
                print("  Not found.")
        elif cmd == "2":
            _test_live_sentence(model, entries, cfg, device)
        elif cmd == "3":
            raw = input("Tokens: ").strip().split()
            out = []
            for tok in raw:
                if tok.upper() in GRAMMAR_MARKERS:
                    out.append(GRAMMAR_MARKERS[tok.upper()][0])
                elif tok.lower() in eng_map:
                    out.append(eng_map[tok.lower()].word)
                else:
                    out.append(f"?({tok})")
            print(f"  AlphaLang: >>> {' '.join(out)} <<<")
        elif cmd == "4":
            _print_grammar_table()