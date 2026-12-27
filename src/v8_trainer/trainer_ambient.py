import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.v6_wiki.wiki_store import DEFAULT_WIKI_DIR, WikiEntry
from src.v8_trainer.progress import MAX_BOX, TrainerProgress, load_progress, save_progress
from src.v9_lexicon2k.grammar import (
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    TENSE_KEYS,
    parse_syllables,
)
from src.v11_ambient.ambient_vocab import (
    AXIS_LOOKUP,
    LEXICAL_AXES,
    AmbientLexicon,
    axis_value_label,
    compose_ambient_sentence,
    load_ambient_lexicon,
)
from src.v12_ambient_world.cli_world import render_world_ascii
from src.v12_ambient_world.world_gen import (
    build_scene_dict,
    compute_landmark_geometry,
    generate_world,
    narrate_world,
)

PROGRESS_AMB_FILE = "progress_ambient.json"
AMB_MARKER_KEYS = list(GRAMMAR_MARKERS.keys())

@dataclass
class AmbientTrainerItem:
    wiki_entry: WikiEntry
    group: str
    syls: List[str]
    is_grammar: bool
    needs_adj: bool
    lookup_token: str  # Marker key (e.g. "NEG", "PAST") or English root

    @property
    def syl_str(self) -> str:
        return "-".join(self.syls)

def _build_items(
    lex: AmbientLexicon,
) -> Tuple[List[AmbientTrainerItem], Dict[str, AmbientTrainerItem], Dict[str, AmbientTrainerItem]]:
    items: List[AmbientTrainerItem] = []
    for key in AMB_MARKER_KEYS:
        marker, grp, desc = GRAMMAR_MARKERS[key]
        we = WikiEntry(category="grammar", meaning=f"{key} ({desc})", word=marker)
        items.append(
            AmbientTrainerItem(
                wiki_entry=we,
                group=f"grammar:{grp}",
                syls=parse_syllables(marker),
                is_grammar=True,
                needs_adj=False,
                lookup_token=key,
            )
        )

    for axis, words, _, adj_set in LEXICAL_AXES:
        for w in words:
            al = lex.word_for(w)
            we = WikiEntry(category=axis, meaning=w, word=al)
            items.append(
                AmbientTrainerItem(
                    wiki_entry=we,
                    group=axis,
                    syls=parse_syllables(al),
                    is_grammar=False,
                    needs_adj=(w in adj_set),
                    lookup_token=w,
                )
            )

    by_key = {f"{it.wiki_entry.category}:{it.wiki_entry.meaning}": it for it in items}
    by_tok = {it.lookup_token: it for it in items}
    return items, by_key, by_tok

def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 8):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("  AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("  EN: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))

def _show_cheatsheet(lex: AmbientLexicon):
    print("\n" + "=" * 78)
    print(
        f"AMBIENT CHEAT SHEET ({sum(len(w) for _, w, _, _ in LEXICAL_AXES)} disjoint roots "
        f"+ all {len(GRAMMAR_MARKERS)} u-markers)"
    )
    print("=" * 78)
    print("\n[Grammar u-markers]")
    for k in AMB_MARKER_KEYS:
        m, grp, desc = GRAMMAR_MARKERS[k]
        print(f"  {m:4s} = {k:5s} [{grp:8s}] {desc}")

    for axis, words, omit, adj_set in LEXICAL_AXES:
        tag = " (optional)" if omit else ""
        print(f"\n[{axis}{tag}]")
        adj_m = GRAMMAR_MARKERS["ADJ"][0]
        pairs = [
            f"{lex.word_for(w)}{' ' + adj_m if w in adj_set else ''}={w}"
            for w in words
        ]
        for i in range(0, len(pairs), 4):
            print("  " + " | ".join(f"{p:<18s}" for p in pairs[i : i + 4]))

def _show_stats(items: List[AmbientTrainerItem], prog: TrainerProgress):
    total_c = sum(prog.ensure_entry(it.wiki_entry).correct for it in items)
    total_w = sum(prog.ensure_entry(it.wiki_entry).wrong for it in items)
    acc = 100.0 * total_c / max(1, total_c + total_w)

    print("\n" + "=" * 78)
    print(
        f"AMBIENT PROGRESS | Reviews: {prog.total_reviews} | Acc: {acc:.1f}% | "
        f"Streak: {prog.streak} (best {prog.best_streak})"
    )
    print("=" * 78)

    groups = ["grammar"] + [axis for axis, _, _, _ in LEXICAL_AXES]
    for grp in groups:
        sub = [it for it in items if it.wiki_entry.category == grp]
        if not sub:
            continue
        mastered = sum(1 for it in sub if prog.ensure_entry(it.wiki_entry).box >= 3)
        avg_box = sum(prog.ensure_entry(it.wiki_entry).box for it in sub) / len(sub)
        bar_len = int(round((avg_box / MAX_BOX) * 16))
        bar = "#" * bar_len + "." * (16 - bar_len)
        print(
            f"  {grp:12s} [{bar}] {mastered:2d}/{len(sub):<2d} mastered "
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
                f"  '{it.wiki_entry.word:8s}' = {it.wiki_entry.meaning:26s} "
                f"(Box {st.box}, {st.correct}/{st.correct + st.wrong})"
            )

def _choose_scope(items: List[AmbientTrainerItem]) -> List[AmbientTrainerItem]:
    cats = ["grammar"] + [axis for axis, _, _, _ in LEXICAL_AXES]
    print("\nChoose pool:")
    print(f"  [0] Everything ({len(items)} items)")
    for i, c in enumerate(cats, 1):
        cnt = sum(1 for it in items if it.wiki_entry.category == c)
        print(f"  [{i:2d}] {c} ({cnt})")
    raw = input("Choice [Enter=0]: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(cats):
        chosen = cats[int(raw) - 1]
        return [it for it in items if it.wiki_entry.category == chosen]
    return items

def _drill_recognition(
    pool: List[AmbientTrainerItem],
    all_items: List[AmbientTrainerItem],
    by_key: Dict[str, AmbientTrainerItem],
    prog: TrainerProgress,
):
    wiki_pool = [it.wiki_entry for it in pool]
    print("\n[Level 1: Recognition] 1-4 answer, 'h' hint, 'b' back.")
    while True:
        target = by_key[prog.key_for(prog.pick_weighted(wiki_pool))]
        same = [
            it for it in all_items
            if it.wiki_entry.category == target.wiki_entry.category and it is not target
        ]
        other = [
            it for it in all_items
            if it.wiki_entry.category != target.wiki_entry.category
        ]
        random.shuffle(same)
        random.shuffle(other)
        options = [target] + (same + other)[:3]
        random.shuffle(options)

        st = prog.ensure_entry(target.wiki_entry)
        tag = f"{target.group} (+uri)" if target.needs_adj else target.group
        print(f"\nWord: >>> {target.wiki_entry.word} <<<   ({tag}, Box {st.box}/{MAX_BOX})")
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt.wiki_entry.meaning} [{opt.wiki_entry.category}]")

        while True:
            ans = input("Choice [1-4 / h / b]: ").strip().lower()
            if ans == "b":
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
                return
            if ans == "h":
                print(f"  Hint: syllables={target.syl_str}, group={tag}")
                continue
            if ans.isdigit() and 1 <= int(ans) <= 4:
                ok = options[int(ans) - 1] is target
                prog.record(target.wiki_entry, ok)
                nb = prog.ensure_entry(target.wiki_entry).box
                if ok:
                    print(f"  [OK] {target.wiki_entry.word} = {target.wiki_entry.meaning} (Box {nb}, streak {prog.streak})")
                else:
                    print(
                        f"  [MISS] {target.wiki_entry.word} ({target.syl_str}) = "
                        f"{target.wiki_entry.meaning}. Dropped to Box 0."
                    )
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
                break

def _drill_recall(
    pool: List[AmbientTrainerItem],
    by_key: Dict[str, AmbientTrainerItem],
    prog: TrainerProgress,
):
    wiki_pool = [it.wiki_entry for it in pool]
    print("\n[Level 2: Active Recall] Type the AlphaLang root/marker! ('h' hint, 's' reveal, 'b' back)")
    while True:
        target = by_key[prog.key_for(prog.pick_weighted(wiki_pool))]
        st = prog.ensure_entry(target.wiki_entry)
        adj_note = " (root only; takes 'uri' in clause)" if target.needs_adj else ""
        print(
            f"\nMeaning: '{target.wiki_entry.meaning}' [{target.group}]{adj_note}  "
            f"(Box {st.box}/{MAX_BOX})"
        )
        while True:
            ans = input("AlphaLang [type / h / s / b]: ").strip().lower()
            if ans == "b":
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
                return
            if ans == "h":
                print(f"  Hint: starts with '{target.syls[0]}...', {len(target.syls)} syllable(s).")
                continue
            if ans == "s":
                prog.record(target.wiki_entry, False)
                print(f"  Answer: '{target.wiki_entry.word}' ({target.syl_str}). Dropped to Box 0.")
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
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
            save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
            break

def _drill_chronicle(lex: AmbientLexicon):
    print("\n[Level 3: Grounded Chronicle Reading] Read S1 + Ellipsis + ko pronoun, then answer 3 checks!")
    while True:
        n_lm = random.choice([2, 3])
        world = generate_world(n_lm)
        clauses = narrate_world(lex, world)

        print("\n" + "-" * 78)
        for tag, al_w, _, _, _ in clauses:
            print(f"  [{tag:13s}] {' '.join(al_w)}")
        print("-" * 78)

        cmd = input("Enter to quiz, 'g' to reveal gloss + map immediately, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            for tag, al_w, en_g, summary, _ in clauses:
                print(f"\n  [{tag}] {summary}")
                _print_interlinear(al_w, en_g)
            render_world_ascii(world)
            continue

        # Q1: Weather from S1
        true_weather = world.weather_word
        w_opts = AXIS_LOOKUP["weather"][0]
        print("\nQ1 (S1 Environment): What is the weather?")
        for i, opt in enumerate(w_opts, 1):
            print(f"  [{i}] {opt}", end="  ")
        print()
        a1 = input(f"Choice [1-{len(w_opts)}]: ").strip()
        if a1.isdigit() and 1 <= int(a1) <= len(w_opts):
            ok = w_opts[int(a1) - 1] == true_weather
            print("  [OK]" if ok else f"  [MISS] Weather was '{true_weather}'.")

        # Q2: Relative position in S2 (Ellipsis)
        sc2 = clauses[1][4]
        true_pos = axis_value_label("position", sc2["position"])
        p_opts = AXIS_LOOKUP["position"][0]
        print("\nQ2 (S2 Ellipsis): Where is landmark #2 relative to the observer?")
        for i, opt in enumerate(p_opts, 1):
            print(f"  [{i}] {opt}", end="  ")
        print()
        a2 = input(f"Choice [1-{len(p_opts)}]: ").strip()
        if a2.isdigit() and 1 <= int(a2) <= len(p_opts):
            ok = p_opts[int(a2) - 1] == true_pos
            print("  [OK]" if ok else f"  [MISS] Position was '{true_pos}'.")

        # Q3: Pronoun 'ko' coreference resolution
        true_ref = axis_value_label("landmark", clauses[-1][4]["landmark"])
        lm_opts = [lm.kind for lm in world.landmarks]
        random.shuffle(lm_opts)
        print(f"\nQ3 (Pronoun 'ko' in S{len(clauses)}): Which landmark does 'ko' (it) refer to?")
        for i, opt in enumerate(lm_opts, 1):
            print(f"  [{i}] {opt}", end="  ")
        print()
        a3 = input(f"Choice [1-{len(lm_opts)}]: ").strip()
        if a3.isdigit() and 1 <= int(a3) <= len(lm_opts):
            ok = lm_opts[int(a3) - 1] == true_ref
            print("  [OK]" if ok else f"  [MISS] 'ko' referred to '{true_ref}'.")

        print("\nInterlinear gloss & physical map:")
        for tag, al_w, en_g, summary, _ in clauses:
            print(f"\n  [{tag}] {summary}")
            _print_interlinear(al_w, en_g)
        render_world_ascii(world)

        if input("\nAnother chronicle? [Enter=yes / b=back]: ").strip().lower() == "b":
            return

def _drill_builder(
    lex: AmbientLexicon,
    by_tok: Dict[str, AmbientTrainerItem],
    prog: TrainerProgress,
):
    print("\n[Level 4: Ambient Phrase Builder]")
    print("  [1] Landmark clause only (ellipsis, 8-9 words — recommended)")
    print("  [2] Full scene sentence (env + landmark, 14-18 words)")
    mode = input("Choice [1/2, Enter=1]: ").strip()
    full_mode = mode == "2"

    print("Type the AlphaLang words separated by spaces ('s' reveal, 'b' back).")
    while True:
        world = generate_world(2)
        lm = world.landmarks[0]
        sc = build_scene_dict(world, lm)
        al_words, en_gloss, summary = compose_ambient_sentence(lex, sc)

        if not full_mode:
            # Slice directly to Clause 2 (landmark phrase)
            clauses = narrate_world(lex, world)
            _, al_words, en_gloss, summary, _ = clauses[1]
            # Show explicit English specs for the landmark clause
            pos_w, dist_w, persp_w, _ = compute_landmark_geometry(world, lm)
            print(f"\nTarget ({len(al_words)} words): {summary}")
            print(
                f"  Specs: [{NUMBER_KEYS[lm.number_idx]}] size={lm.size_word} "
                f"color={lm.color_word or '<none>'} novelty={lm.novelty_word or '<none>'} "
                f"arity={lm.arity_idx} voice={'PASS' if lm.voice else 'ACT'} "
                f"{'NOT ' if lm.polarity else ''}verb={lm.verb_word} "
                f"pos={pos_w} dist={dist_w} persp={persp_w}"
            )
        else:
            print(f"\nTarget ({len(al_words)} words): {summary}")

        raw = input("AlphaLang: ").strip().lower()
        if raw == "b":
            save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
            return
        if raw == "s":
            _print_interlinear(al_words, en_gloss)
            continue

        guess = raw.split()
        hits = 0
        for i, (exp_w, gl) in enumerate(zip(al_words, en_gloss)):
            got = guess[i] if i < len(guess) else "<missing>"
            ok = got == exp_w
            hits += int(ok)
            tok_key = "NEG" if gl == "NOT" else gl
            if tok_key in by_tok:
                prog.record(by_tok[tok_key].wiki_entry, ok)
            tag = "OK  " if ok else "MISS"
            print(f"  [{tag}] {gl:10s} -> {exp_w:8s} (you: {got})")
        print(f"Score: {hits}/{len(al_words)}")
        save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)

def _lookup(items: List[AmbientTrainerItem]):
    q = input("\nSearch English, AlphaLang, or marker key: ").strip().lower()
    hits = [
        it for it in items
        if q == it.lookup_token.lower()
        or q == it.wiki_entry.word.lower()
        or q == it.wiki_entry.meaning.lower()
    ]
    if not hits:
        print("  Not found.")
        return
    for it in hits:
        adj = " (+uri)" if it.needs_adj else ""
        print(
            f"  '{it.wiki_entry.meaning}' = '{it.wiki_entry.word}' "
            f"({it.syl_str}) [{it.group}]{adj}"
        )

def run_trainer_ambient_mode():
    lex = load_ambient_lexicon()
    items, by_key, by_tok = _build_items(lex)
    prog = load_progress(DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)

    print(
        f"AlphaLanguage Ambient Trainer loaded ({len(items)} items: "
        f"{sum(not it.is_grammar for it in items)} roots + "
        f"{sum(it.is_grammar for it in items)} u-markers)"
    )
    _show_stats(items, prog)

    while True:
        print("\n" + "=" * 78)
        print("AMBIENT TRAINER MENU")
        print(f"0 - Cheat sheet ({len(LEXICAL_AXES)} ambient axes, uri modifiers, {len(GRAMMAR_MARKERS)} u-markers)")
        print("1 - Level 1: Recognition (AlphaLang -> Meaning, Leitner boxes)")
        print("2 - Level 2: Active Recall (Meaning -> type AlphaLang root/marker)")
        print("3 - Level 3: Grounded Chronicle Reading (Ellipsis + ko quiz + map)")
        print("4 - Level 4: Ambient Phrase Builder (type landmark / full sentence)")
        print("5 - Dictionary lookup (English / AlphaLang / u-marker)")
        print("6 - Progress stats by axis")
        print("r - Reset ambient learning progress")
        print("q - Quit")
        print("=" * 78)

        cmd = input("\nSelect mode [0-6 / r / q]: ").strip().lower()
        if cmd == "q":
            save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
            print(f"Progress saved to '{DEFAULT_WIKI_DIR}/{PROGRESS_AMB_FILE}'.")
            break
        elif cmd == "0":
            _show_cheatsheet(lex)
        elif cmd == "1":
            pool = _choose_scope(items)
            _drill_recognition(pool, items, by_key, prog)
        elif cmd == "2":
            pool = _choose_scope(items)
            _drill_recall(pool, by_key, prog)
        elif cmd == "3":
            _drill_chronicle(lex)
        elif cmd == "4":
            _drill_builder(lex, by_tok, prog)
        elif cmd == "5":
            _lookup(items)
        elif cmd == "6":
            _show_stats(items, prog)
        elif cmd == "r":
            if input("Type 'yes' to reset ambient progress: ").strip().lower() == "yes":
                prog = TrainerProgress()
                save_progress(prog, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
                print("Ambient progress reset.")