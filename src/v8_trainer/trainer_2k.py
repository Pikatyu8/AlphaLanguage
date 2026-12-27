import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.core.config import Lexicon2KConfig
from src.v6_wiki.wiki_store import DEFAULT_WIKI_DIR, WikiEntry
from src.v8_trainer.progress import MAX_BOX, TrainerProgress, load_progress, save_progress
from src.v9_lexicon2k.build_lexicon import Lex2KEntry, load_lexicon_2k
from src.v9_lexicon2k.grammar import (
    ALL_SYLLABLES,
    ARITY_KEYS,
    CONTENT_SYLS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    TENSE_KEYS,
    parse_syllables,
)
from src.v9_lexicon2k.morpheme_net import compose_sentence_words
from src.v14_ma_tactical.ppo_tac import run_tactical_briefing_lab

PROGRESS_2K_FILE = "progress_2k.json"

ARITY_SHORT = {"REL_1_1": "1:1", "REL_1_N": "1:N", "REL_N_1": "N:1", "REL_N_M": "N:M"}


@dataclass
class Trainer2KItem:
    wiki_entry: WikiEntry
    rank: int          # 0 for grammar markers, 1..N for lexical roots
    cefr: str
    freq: int
    syls: List[str]
    group: str         # Grammar group or POS
    other_pos: str
    is_grammar: bool

    @property
    def key(self) -> str:
        return f"{self.wiki_entry.category}:{self.wiki_entry.meaning}"

    @property
    def syl_str(self) -> str:
        return "-".join(self.syls)


def _build_items(entries: List[Lex2KEntry]) -> Tuple[List[Trainer2KItem], Dict[str, Trainer2KItem]]:
    items: List[Trainer2KItem] = []
    for k, (marker, grp, desc) in GRAMMAR_MARKERS.items():
        we = WikiEntry(category="grammar", meaning=f"{k} ({desc})", word=marker)
        items.append(
            Trainer2KItem(
                wiki_entry=we,
                rank=0,
                cefr="GRAM",
                freq=0,
                syls=parse_syllables(marker),
                group=grp,
                other_pos="",
                is_grammar=True,
            )
        )

    for e in entries:
        we = WikiEntry(category=e.pos, meaning=e.english, word=e.word)
        items.append(
            Trainer2KItem(
                wiki_entry=we,
                rank=e.rank,
                cefr=e.cefr,
                freq=e.freq,
                syls=list(e.syls),
                group=e.pos,
                other_pos=e.other_pos,
                is_grammar=False,
            )
        )

    by_key = {it.key: it for it in items}
    return items, by_key


def _show_cheatsheet(entries: List[Lex2KEntry]):
    print("\n" + "=" * 78)
    print(f"33-SYLLABLE INVENTORY (32 root syllables + reserved grammar vowel 'u')")
    print("=" * 78)
    print(f"  Root vowels (4):     {'  '.join(CONTENT_SYLS[:4])}")
    for start in range(4, len(CONTENT_SYLS), 4):
        print(f"  Root CV row:         {'  '.join(CONTENT_SYLS[start : start + 4])}")
    print(f"  Grammar vowel (1):   u  (ALL grammar markers start with 'u')")
    print(f"  Total syllables:     {len(ALL_SYLLABLES)}")

    print("\n" + "-" * 78)
    print(f"GRAMMAR MARKERS ({len(GRAMMAR_MARKERS)})")
    print("-" * 78)
    for k, (m, g, desc) in GRAMMAR_MARKERS.items():
        print(f"  {m:4s} = {k:8s} [{g:8s}]  {desc}")

    print("\n" + "-" * 78)
    print("ALL 32 ONE-SYLLABLE ROOTS (Highest Google Books Frequency)")
    print("-" * 78)
    row_items = [f"{e.word}={e.english}" for e in entries[:32]]
    for i in range(0, len(row_items), 4):
        print("  " + " | ".join(f"{s:<16s}" for s in row_items[i : i + 4]))


def _choose_scope(items: List[Trainer2KItem]) -> List[Trainer2KItem]:
    grammar = [it for it in items if it.is_grammar]
    lex = [it for it in items if not it.is_grammar]
    print("\nChoose frequency tier / pool:")
    print(f"  [1] Grammar markers only ({len(grammar)} u-markers)")
    print("  [2] Top 50 roots (32 1-syl + 18 core 2-syl)")
    print("  [3] Top 150 roots")
    print("  [4] Top 500 roots")
    print("  [5] Top 1000 roots (all 1- & 2-syl)")
    print(f"  [6] All {len(lex)} lexical roots")
    print("  [7] Filter by POS (noun, verb, adjective, ...)")
    print(f"  [8] Everything (grammar + all {len(lex)} roots)")

    raw = input("Choice [1-8, Enter=1]: ").strip()
    if raw == "" or raw == "1":
        return grammar
    if raw == "2":
        return lex[:50]
    if raw == "3":
        return lex[:150]
    if raw == "4":
        return lex[:500]
    if raw == "5":
        return lex[:1000]
    if raw == "6":
        return lex
    if raw == "7":
        pos_list = sorted({it.group for it in lex})
        for i, p in enumerate(pos_list, 1):
            cnt = sum(1 for it in lex if it.group == p)
            print(f"    [{i}] {p} ({cnt})")
        pr = input("  POS index: ").strip()
        if pr.isdigit() and 1 <= int(pr) <= len(pos_list):
            chosen = pos_list[int(pr) - 1]
            return [it for it in lex if it.group == chosen]
        return lex[:150]
    return items


def _choose_tier_limit(max_n: int) -> int:
    print("\nVocabulary limit for sentences:")
    print("  [1] Top 150 (recommended for start)")
    print("  [2] Top 500")
    print("  [3] Top 1000")
    print(f"  [4] All {max_n}")
    raw = input("Choice [1-4, Enter=1]: ").strip()
    if raw == "2":
        return min(500, max_n)
    if raw == "3":
        return min(1000, max_n)
    if raw == "4":
        return max_n
    return min(150, max_n)


def _pick_sentence_indices(entries: List[Lex2KEntry], limit: int) -> Tuple[int, int, int]:
    sub = entries[:limit]
    nouns = [i for i, e in enumerate(sub) if e.pos == "noun"]
    verbs = [i for i, e in enumerate(sub) if e.pos == "verb"]
    if len(nouns) < 4:
        nouns = [i for i, e in enumerate(entries) if e.pos == "noun"]
    if len(verbs) < 4:
        verbs = [i for i, e in enumerate(entries) if e.pos == "verb"]
    return random.choice(nouns), random.choice(verbs), random.choice(nouns)


def _build_gloss_words(
    entries: List[Lex2KEntry],
    subj_i: int,
    verb_i: int,
    obj_i: int,
    pol: int,
    tense_i: int,
    snum_i: int,
    onum_i: int,
    arity_i: int,
    voice: int,
) -> Tuple[List[str], List[str], List[str]]:
    al_words = compose_sentence_words(
        entries, subj_i, verb_i, obj_i, pol, tense_i, snum_i, onum_i, arity_i, voice
    )
    en_gloss: List[str] = []
    keys: List[str] = []
    if pol == 1:
        en_gloss.append("NOT")
        keys.append("grammar:" + f"NEG ({GRAMMAR_MARKERS['NEG'][2]})")
    tk = TENSE_KEYS[tense_i]
    en_gloss.append(tk)
    keys.append(f"grammar:{tk} ({GRAMMAR_MARKERS[tk][2]})")

    sk = NUMBER_KEYS[snum_i]
    ok = NUMBER_KEYS[onum_i]
    ak = ARITY_KEYS[arity_i]
    s_e, v_e, o_e = entries[subj_i], entries[verb_i], entries[obj_i]

    if voice == 0:
        en_gloss.extend([s_e.english, sk, ARITY_SHORT[ak], v_e.english, o_e.english, ok])
        keys.extend(
            [
                f"{s_e.pos}:{s_e.english}",
                f"grammar:{sk} ({GRAMMAR_MARKERS[sk][2]})",
                f"grammar:{ak} ({GRAMMAR_MARKERS[ak][2]})",
                f"{v_e.pos}:{v_e.english}",
                f"{o_e.pos}:{o_e.english}",
                f"grammar:{ok} ({GRAMMAR_MARKERS[ok][2]})",
            ]
        )
    else:
        en_gloss.extend([o_e.english, ok, "PASS", ARITY_SHORT[ak], v_e.english, s_e.english, sk])
        keys.extend(
            [
                f"{o_e.pos}:{o_e.english}",
                f"grammar:{ok} ({GRAMMAR_MARKERS[ok][2]})",
                f"grammar:PASS ({GRAMMAR_MARKERS['PASS'][2]})",
                f"grammar:{ak} ({GRAMMAR_MARKERS[ak][2]})",
                f"{v_e.pos}:{v_e.english}",
                f"{s_e.pos}:{s_e.english}",
                f"grammar:{sk} ({GRAMMAR_MARKERS[sk][2]})",
            ]
        )
    return al_words, en_gloss, keys


def _print_interlinear(al_words: List[str], en_gloss: List[str]):
    cols = [max(len(a), len(e)) + 2 for a, e in zip(al_words, en_gloss)]
    print("  AL: " + "".join(a.ljust(w) for a, w in zip(al_words, cols)))
    print("  EN: " + "".join(e.ljust(w) for e, w in zip(en_gloss, cols)))


def _show_stats(items: List[Trainer2KItem], prog: TrainerProgress):
    grammar = [it for it in items if it.is_grammar]
    lex = [it for it in items if not it.is_grammar]
    total_c = sum(prog.ensure_entry(it.wiki_entry).correct for it in items)
    total_w = sum(prog.ensure_entry(it.wiki_entry).wrong for it in items)
    acc = 100.0 * total_c / max(1, total_c + total_w)

    print("\n" + "=" * 78)
    print(
        f"2K PROGRESS | Reviews: {prog.total_reviews} | Acc: {acc:.1f}% | "
        f"Streak: {prog.streak} (best {prog.best_streak})"
    )
    print("=" * 78)

    tiers: List[Tuple[str, List[Trainer2KItem]]] = [
        (f"Grammar ({len(grammar)})", grammar),
        ("Top 50", lex[:50]),
        ("Top 150", lex[:150]),
        ("Top 500", lex[:500]),
        ("Top 1000", lex[:1000]),
        (f"All {len(lex)}", lex),
    ]
    for label, group in tiers:
        if not group:
            continue
        mastered = sum(1 for it in group if prog.ensure_entry(it.wiki_entry).box >= 3)
        avg_box = sum(prog.ensure_entry(it.wiki_entry).box for it in group) / len(group)
        bar_len = int(round((avg_box / MAX_BOX) * 16))
        bar = "#" * bar_len + "." * (16 - bar_len)
        print(
            f"  {label:13s} [{bar}] {mastered:4d}/{len(group):<4d} mastered "
            f"(avg Box {avg_box:.1f}/{MAX_BOX})"
        )

    hard = sorted(
        [it for it in items if prog.ensure_entry(it.wiki_entry).wrong > 0],
        key=lambda it: (
            prog.ensure_entry(it.wiki_entry).box,
            -prog.ensure_entry(it.wiki_entry).wrong,
        ),
    )[:6]
    if hard:
        print("\nHardest items to review:")
        for it in hard:
            st = prog.ensure_entry(it.wiki_entry)
            print(
                f"  '{it.wiki_entry.word:8s}' = {it.wiki_entry.meaning:28s} "
                f"(Box {st.box}, {st.correct}/{st.correct + st.wrong})"
            )


def _drill_recognition(
    pool: List[Trainer2KItem],
    all_items: List[Trainer2KItem],
    by_key: Dict[str, Trainer2KItem],
    prog: TrainerProgress,
):
    if not pool:
        print("Empty pool.")
        return
    wiki_pool = [it.wiki_entry for it in pool]
    print("\n[Level 1: Recognition] 1-4 answer, 'h' hint, 'b' back.")

    while True:
        target_we = prog.pick_weighted(wiki_pool)
        target = by_key[prog.key_for(target_we)]
        same = [it for it in pool if it.group == target.group and it is not target]
        rest = [it for it in pool if it.group != target.group and it is not target]
        fallback = [it for it in all_items if it is not target and it not in same and it not in rest]
        random.shuffle(same)
        random.shuffle(rest)
        random.shuffle(fallback)
        distractors = (same + rest + fallback)[:3]
        options = [target] + distractors
        random.shuffle(options)

        st = prog.ensure_entry(target.wiki_entry)
        tag = f"#{target.rank}, {target.cefr}" if not target.is_grammar else f"GRAMMAR:{target.group}"
        print(f"\nWord: >>> {target.wiki_entry.word} <<<   ({tag}, Box {st.box}/{MAX_BOX})")
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt.wiki_entry.meaning} [{opt.group}]")

        while True:
            ans = input("Choice [1-4 / h / b]: ").strip().lower()
            if ans == "b":
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
                return
            if ans == "h":
                print(f"  Hint: syllables={target.syl_str}, group={target.group}")
                continue
            if ans.isdigit() and 1 <= int(ans) <= 4:
                ok = options[int(ans) - 1] is target
                prog.record(target.wiki_entry, ok)
                new_box = prog.ensure_entry(target.wiki_entry).box
                if ok:
                    print(f"  [OK] {target.wiki_entry.word} = {target.wiki_entry.meaning} (Box {new_box}, streak {prog.streak})")
                else:
                    print(
                        f"  [MISS] {target.wiki_entry.word} ({target.syl_str}) = "
                        f"{target.wiki_entry.meaning}. Dropped to Box 0."
                    )
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
                break


def _drill_recall(
    pool: List[Trainer2KItem],
    by_key: Dict[str, Trainer2KItem],
    prog: TrainerProgress,
):
    if not pool:
        print("Empty pool.")
        return
    wiki_pool = [it.wiki_entry for it in pool]
    print("\n[Level 2: Active Recall] Type AlphaLang word! ('h' hint, 's' reveal, 'b' back)")

    while True:
        target_we = prog.pick_weighted(wiki_pool)
        target = by_key[prog.key_for(target_we)]
        st = prog.ensure_entry(target.wiki_entry)
        print(f"\nMeaning: '{target.wiki_entry.meaning}' [{target.group}]  (Box {st.box}/{MAX_BOX})")

        while True:
            ans = input("AlphaLang [type / h / s / b]: ").strip().lower()
            if ans == "b":
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
                return
            if ans == "h":
                print(f"  Hint: starts with '{target.syls[0]}...', {len(target.syls)} syllable(s).")
                continue
            if ans == "s":
                prog.record(target.wiki_entry, False)
                print(f"  Answer: '{target.wiki_entry.word}' ({target.syl_str}). Dropped to Box 0.")
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
                break

            ok = ans == target.wiki_entry.word.lower()
            prog.record(target.wiki_entry, ok)
            if ok:
                print(
                    f"  [OK] '{target.wiki_entry.word}' = {target.wiki_entry.meaning} "
                    f"(Box {prog.ensure_entry(target.wiki_entry).box}, streak {prog.streak})"
                )
            else:
                print(
                    f"  [MISS] You wrote '{ans}', correct is '{target.wiki_entry.word}' "
                    f"({target.syl_str}). Dropped to Box 0."
                )
            save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
            break


def _drill_grammar_lab(entries: List[Lex2KEntry]):
    limit = _choose_tier_limit(len(entries))
    print("\n[Level 3: Grammar & Arity Lab] Drill Tense, Arity (1:1/1:N/N:1/N:M), and Passive Voice!")

    while True:
        subj_i, verb_i, obj_i = _pick_sentence_indices(entries, limit)
        pol = random.randrange(2)
        tense_i = random.randrange(len(TENSE_KEYS))
        snum_i = random.randrange(len(NUMBER_KEYS))
        onum_i = random.randrange(len(NUMBER_KEYS))
        arity_i = random.randrange(len(ARITY_KEYS))
        voice = random.randrange(2)

        al_words, en_gloss, _ = _build_gloss_words(
            entries, subj_i, verb_i, obj_i, pol, tense_i, snum_i, onum_i, arity_i, voice
        )
        print("\n" + "-" * 78)
        print(f"SENTENCE:  >>> {' '.join(al_words)} <<<")
        print("-" * 78)

        cmd = input("Enter to quiz, 'g' for gloss immediately, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            _print_interlinear(al_words, en_gloss)
            continue

        # Q1: Polarity + Tense
        print("\nQ1 (Tense): Which tense marker is used?")
        for i, tk in enumerate(TENSE_KEYS, 1):
            print(f"  [{i}] {tk}", end="")
        print()
        a1 = input("Choice [1-6]: ").strip()
        if a1.isdigit() and 1 <= int(a1) <= len(TENSE_KEYS):
            ok = int(a1) - 1 == tense_i
            print("  [OK]" if ok else f"  [MISS] Correct: {TENSE_KEYS[tense_i]} ('{GRAMMAR_MARKERS[TENSE_KEYS[tense_i]][0]}')")

        # Q2: Arity
        print("\nQ2 (Relation Arity): What cardinality is specified?")
        for i, ak in enumerate(ARITY_KEYS, 1):
            print(f"  [{i}] {ARITY_SHORT[ak]}", end="   ")
        print()
        a2 = input("Choice [1-4]: ").strip()
        if a2.isdigit() and 1 <= int(a2) <= len(ARITY_KEYS):
            ok = int(a2) - 1 == arity_i
            print("  [OK]" if ok else f"  [MISS] Correct: {ARITY_SHORT[ARITY_KEYS[arity_i]]} ('{GRAMMAR_MARKERS[ARITY_KEYS[arity_i]][0]}')")

        # Q3: Voice
        print(f"\nQ3 (Voice): Is the sentence ACTIVE or PASSIVE ('{GRAMMAR_MARKERS['PASS'][0]}')?")
        a3 = input("Choice [1=ACTIVE / 2=PASSIVE]: ").strip()
        if a3 in ("1", "2"):
            ok = (int(a3) - 1) == voice
            print("  [OK]" if ok else f"  [MISS] It was {'PASSIVE' if voice else 'ACTIVE'}.")

        print("\nInterlinear gloss:")
        _print_interlinear(al_words, en_gloss)
        if input("Another sentence? [Enter=yes / b=back]: ").strip().lower() == "b":
            return


def _drill_construct(
    entries: List[Lex2KEntry],
    by_key: Dict[str, Trainer2KItem],
    prog: TrainerProgress,
):
    limit = _choose_tier_limit(len(entries))
    print("\n[Level 4: Sentence Builder] Type the AlphaLang sentence separated by spaces ('s' reveal, 'b' back).")

    while True:
        subj_i, verb_i, obj_i = _pick_sentence_indices(entries, limit)
        pol = random.randrange(2)
        tense_i = random.randrange(len(TENSE_KEYS))
        snum_i = random.randrange(len(NUMBER_KEYS))
        onum_i = random.randrange(len(NUMBER_KEYS))
        arity_i = random.randrange(len(ARITY_KEYS))
        voice = random.randrange(2)

        al_words, en_gloss, keys = _build_gloss_words(
            entries, subj_i, verb_i, obj_i, pol, tense_i, snum_i, onum_i, arity_i, voice
        )
        neg_txt = "NOT " if pol else ""
        print(
            f"\nTarget: {neg_txt}[{TENSE_KEYS[tense_i]}] "
            f"{entries[subj_i].english}({NUMBER_KEYS[snum_i]}) "
            f"--[{ARITY_SHORT[ARITY_KEYS[arity_i]]} {entries[verb_i].english}]--> "
            f"{entries[obj_i].english}({NUMBER_KEYS[onum_i]}) "
            f"[{'PASSIVE' if voice else 'ACTIVE'}]  ({len(al_words)} words)"
        )
        raw = input("AlphaLang: ").strip().lower()
        if raw == "b":
            save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
            return
        if raw == "s":
            _print_interlinear(al_words, en_gloss)
            continue

        guess = raw.split()
        hits = 0
        for i, (exp_w, gl, item_key) in enumerate(zip(al_words, en_gloss, keys)):
            got = guess[i] if i < len(guess) else "<missing>"
            ok = got == exp_w
            hits += int(ok)
            if item_key in by_key:
                prog.record(by_key[item_key].wiki_entry, ok)
            tag = "OK  " if ok else "MISS"
            print(f"  [{tag}] {gl:10s} -> {exp_w:8s} (you: {got})")
        print(f"Score: {hits}/{len(al_words)}")
        save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)


def _lookup_word(entries: List[Lex2KEntry]):
    eng_map = {e.english: e for e in entries}
    al_map = {e.word: e for e in entries}
    m_inv = {v[0]: f"{k} [{v[1]}] {v[2]}" for k, v in GRAMMAR_MARKERS.items()}

    q = input("\nSearch English, AlphaLang, or marker key: ").strip().lower()
    if q in eng_map:
        e = eng_map[q]
        print(
            f"  '{e.english}' = '{e.word}' ({'-'.join(e.syls)}) | "
            f"rank #{e.rank} | {e.pos} | {e.cefr} | freq={e.freq:,} | derive other POS: {e.other_pos or '-'}"
        )
    elif q in al_map:
        e = al_map[q]
        print(
            f"  '{e.word}' ({'-'.join(e.syls)}) = '{e.english}' | "
            f"rank #{e.rank} | {e.pos} | {e.cefr}"
        )
    elif q in m_inv:
        print(f"  Grammar '{q}' = {m_inv[q]}")
    elif q.upper() in GRAMMAR_MARKERS:
        m, g, d = GRAMMAR_MARKERS[q.upper()]
        print(f"  Marker '{q.upper()}' = '{m}' [{g}] ({d})")
    else:
        print("  Not found.")


def run_trainer2k_mode():
    cfg = Lexicon2KConfig()
    if not os.path.exists(cfg.wiki_json):
        raise FileNotFoundError(
            f"'{cfg.wiki_json}' not found. Run 'python main.py --mode lex2k' first."
        )

    entries = load_lexicon_2k(cfg)
    items, by_key = _build_items(entries)
    prog = load_progress(DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)

    print(
        f"AlphaLanguage 2K Trainer loaded ({len(entries)} roots + {len(GRAMMAR_MARKERS)} u-markers)"
    )
    _show_stats(items, prog)

    while True:
        print("\n" + "=" * 78)
        print("2K TRAINER MENU")
        print(f"0 - Cheat sheet (33 syllables, {len(GRAMMAR_MARKERS)} u-markers, 32 one-syllable roots)")
        print("1 - Level 1: Recognition (AlphaLang -> Meaning, tiered Leitner boxes)")
        print("2 - Level 2: Active Recall (Meaning -> type AlphaLang word)")
        print("3 - Level 3: Grammar & Arity Lab (Tense, 1:1/1:N/N:1/N:M, Passive)")
        print("4 - Level 4: Sentence Builder (Target -> type full AlphaLang phrase)")
        print("5 - Dictionary lookup (English / AlphaLang / u-marker)")
        print("6 - Progress stats by frequency tier")
        print("7 - Hardcore: Tactical Briefing Lab (31-word orders + quiz)")
        print("r - Reset 2K learning progress")
        print("q - Quit")
        print("=" * 78)

        cmd = input("\nSelect mode [0-7 / r / q]: ").strip().lower()
        if cmd == "q":
            save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
            print(f"Progress saved to '{DEFAULT_WIKI_DIR}/{PROGRESS_2K_FILE}'.")
            break
        elif cmd == "0":
            _show_cheatsheet(entries)
        elif cmd == "1":
            pool = _choose_scope(items)
            _drill_recognition(pool, items, by_key, prog)
        elif cmd == "2":
            pool = _choose_scope(items)
            _drill_recall(pool, by_key, prog)
        elif cmd == "3":
            _drill_grammar_lab(entries)
        elif cmd == "4":
            _drill_construct(entries, by_key, prog)
        elif cmd == "5":
            _lookup_word(entries)
        elif cmd == "6":
            _show_stats(items, prog)
        elif cmd == "7":
            run_tactical_briefing_lab()
        elif cmd == "r":
            if input("Type 'yes' to reset 2K progress: ").strip().lower() == "yes":
                prog = TrainerProgress()
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
                print("2K progress reset.")