import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch

from src.core.config import EpisodicConfig
from src.v6_wiki.wiki_store import DEFAULT_WIKI_DIR, WikiData, WikiEntry, load_wiki, wiki_exists
from src.v7_episodic.story_engine import (
    CHAIN_VERBS,
    ENTITIES,
    NEW_NARRATIVE_CONCEPTS,
    OBS_OUTCOMES,
    PAD_ID,
    SECTORS,
    SEP_ID,
    render_stories_to_ids,
    sample_incidents,
    story_ids_to_alpha,
)
from src.v8_trainer.progress import MAX_BOX, TrainerProgress, load_progress, save_progress


def _build_story_maps(wiki: WikiData) -> Tuple[Dict[str, int], List[str], List[str], bool]:
    word_to_id: Dict[str, int] = {}
    id_to_alpha: List[str] = ["<PAD>", "."]
    id_to_eng: List[str] = ["<PAD>", "."]
    for i, e in enumerate(wiki.entries):
        if e.word:
            word_to_id[e.meaning] = 2 + i
        id_to_alpha.append(e.word if e.word else "?")
        id_to_eng.append(e.meaning)

    required = {name for _, name in NEW_NARRATIVE_CONCEPTS} | {
        "drone", "valve", "gate", "sensor", "beacon", "core", "tank", "relay",
        "green", "red", "amber", "blue", "white", "gold",
        "broken", "hot", "locked", "jammed", "leaking", "offline",
        "scan", "repair", "cool", "unlock", "purge", "reboot",
        "northwest", "northeast", "southwest", "southeast",
    }
    has_story_words = required.issubset(word_to_id.keys())
    return word_to_id, id_to_alpha, id_to_eng, has_story_words


def _split_syllables(entry: WikiEntry, phonemes: List[str]) -> str:
    if not entry.syls:
        return entry.word
    return "-".join(phonemes[s] for s in entry.syls if s != 0)


def show_prefix_cheatsheet(wiki: WikiData):
    print("\n" + "=" * 78)
    print("PREFIX & CATEGORY CHEAT SHEET")
    print("=" * 78)
    by_cat: Dict[str, List[WikiEntry]] = defaultdict(list)
    for e in wiki.entries:
        if e.word:
            by_cat[e.category].append(e)

    for cat, items in by_cat.items():
        first_syls = [
            wiki.phonemes[e.syls[0]] for e in items if e.syls and e.syls[0] != 0
        ]
        top_prefs = ", ".join(
            f"'{p}-' ({c})" for p, c in Counter(first_syls).most_common(3)
        )
        print(f"\n[{cat}]  prefixes: {top_prefs}")
        pairs = [f"{e.word}={e.meaning}" for e in items]
        for i in range(0, len(pairs), 4):
            print("   " + " | ".join(f"{p:<18s}" for p in pairs[i : i + 4]))


def show_stats(wiki: WikiData, prog: TrainerProgress):
    assigned = [e for e in wiki.entries if e.word]
    mastered = sum(1 for e in assigned if prog.ensure_entry(e).box >= 3)
    total_c = sum(prog.ensure_entry(e).correct for e in assigned)
    total_w = sum(prog.ensure_entry(e).wrong for e in assigned)
    acc = 100.0 * total_c / max(1, total_c + total_w)

    print("\n" + "=" * 78)
    print(
        f"PROGRESS: {mastered}/{len(assigned)} mastered (Box>=3) | "
        f"Reviews: {prog.total_reviews} | Acc: {acc:.1f}% | "
        f"Streak: {prog.streak} (best {prog.best_streak})"
    )
    print("=" * 78)

    by_cat: Dict[str, List[WikiEntry]] = defaultdict(list)
    for e in assigned:
        by_cat[e.category].append(e)

    for cat, items in by_cat.items():
        avg_box = sum(prog.ensure_entry(e).box for e in items) / len(items)
        m_cnt = sum(1 for e in items if prog.ensure_entry(e).box >= 3)
        bar_len = int(round((avg_box / MAX_BOX) * 16))
        bar = "#" * bar_len + "." * (16 - bar_len)
        print(f"  {cat:11s} [{bar}] avg Box {avg_box:.1f}/{MAX_BOX} ({m_cnt}/{len(items)} mastered)")

    hard = sorted(
        [e for e in assigned if prog.ensure_entry(e).wrong > 0],
        key=lambda e: (prog.ensure_entry(e).box, -prog.ensure_entry(e).wrong),
    )[:6]
    if hard:
        print("\nHardest words to review:")
        for e in hard:
            st = prog.ensure_entry(e)
            print(f"  '{e.word:8s}' = {e.meaning:10s} [{e.category}] (Box {st.box}, {st.correct}/{st.correct+st.wrong})")


def drill_recognition(wiki: WikiData, prog: TrainerProgress, entries: List[WikiEntry]):
    print("\n[Level 1: Recognition] Commands: 1-4 to answer, 'h' hint, 'b' back.")
    while True:
        target = prog.pick_weighted(entries)
        same_cat = [e for e in entries if e.category == target.category and e is not target]
        other_cat = [e for e in entries if e.category != target.category]
        random.shuffle(same_cat)
        random.shuffle(other_cat)
        distractors = (same_cat[:3] + other_cat)[:3]
        options = [target] + distractors
        random.shuffle(options)

        st = prog.ensure_entry(target)
        print(f"\nWord: >>> {target.word} <<<   (Box {st.box}/{MAX_BOX})")
        for i, opt in enumerate(options, 1):
            print(f"  [{i}] {opt.meaning} ({opt.category})")

        while True:
            ans = input("Your choice [1-4 / h / b]: ").strip().lower()
            if ans == "b":
                save_progress(prog, DEFAULT_WIKI_DIR)
                return
            if ans == "h":
                print(
                    f"  Hint: category={target.category}, "
                    f"syllables={_split_syllables(target, wiki.phonemes)}"
                )
                continue
            if ans.isdigit() and 1 <= int(ans) <= 4:
                picked = options[int(ans) - 1]
                ok = picked is target
                prog.record(target, ok)
                if ok:
                    print(
                        f"  [OK] {target.word} = {target.meaning} "
                        f"(Box {prog.ensure_entry(target).box}, streak {prog.streak})"
                    )
                else:
                    print(
                        f"  [MISS] Correct: {target.word} ({_split_syllables(target, wiki.phonemes)}) "
                        f"= {target.meaning}. Dropped to Box 0."
                    )
                save_progress(prog, DEFAULT_WIKI_DIR)
                break


def drill_recall(wiki: WikiData, prog: TrainerProgress, entries: List[WikiEntry]):
    print("\n[Level 2: Active Recall] Type the AlphaLang word! ('h' hint, 's' reveal, 'b' back)")
    while True:
        target = prog.pick_weighted(entries)
        st = prog.ensure_entry(target)
        print(f"\nMeaning: '{target.meaning}' [{target.category}]   (Box {st.box}/{MAX_BOX})")

        while True:
            ans = input("AlphaLang word [type / h / s / b]: ").strip().lower()
            if ans == "b":
                save_progress(prog, DEFAULT_WIKI_DIR)
                return
            if ans == "h":
                first_s = wiki.phonemes[target.syls[0]] if target.syls else target.word[0]
                n_syl = sum(1 for s in target.syls if s != 0) if target.syls else 1
                print(f"  Hint: starts with '{first_s}...', {n_syl} syllable(s).")
                continue
            if ans == "s":
                prog.record(target, False)
                print(
                    f"  Answer: '{target.word}' ({_split_syllables(target, wiki.phonemes)}). Dropped to Box 0."
                )
                save_progress(prog, DEFAULT_WIKI_DIR)
                break

            ok = ans == target.word.lower()
            prog.record(target, ok)
            if ok:
                print(
                    f"  [OK] '{target.word}' = {target.meaning} "
                    f"(Box {prog.ensure_entry(target).box}, streak {prog.streak})"
                )
            else:
                print(
                    f"  [MISS] You wrote '{ans}', correct is '{target.word}' "
                    f"({_split_syllables(target, wiki.phonemes)}). Dropped to Box 0."
                )
            save_progress(prog, DEFAULT_WIKI_DIR)
            break


def _print_interlinear(ids_row: List[int], id_to_alpha: List[str], id_to_eng: List[str], width: int = 7):
    pairs: List[Tuple[str, str]] = []
    for tid in ids_row:
        if tid == PAD_ID:
            break
        if tid == SEP_ID:
            if pairs:
                pairs[-1] = (pairs[-1][0] + ".", pairs[-1][1] + ".")
        else:
            pairs.append((id_to_alpha[tid], id_to_eng[tid]))

    for i in range(0, len(pairs), width):
        chunk = pairs[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in chunk]
        al_line = "".join(a.ljust(w) for (a, _), w in zip(chunk, cols))
        en_line = "".join(e.ljust(w) for (_, e), w in zip(chunk, cols))
        print(f"  AL: {al_line}")
        print(f"  EN: {en_line}\n")


def _split_clauses(ids_row: List[int]) -> List[List[int]]:
    clauses: List[List[int]] = []
    cur: List[int] = []
    for tid in ids_row:
        if tid == PAD_ID:
            break
        if tid == SEP_ID:
            if cur:
                clauses.append(cur)
                cur = []
        else:
            cur.append(tid)
    if cur:
        clauses.append(cur)
    return clauses


def drill_clauses(
    wiki: WikiData,
    prog: TrainerProgress,
    word_to_id: Dict[str, int],
    id_to_alpha: List[str],
    id_to_eng: List[str],
):
    cfg = EpisodicConfig()
    cpu = torch.device("cpu")
    print("\n[Level 3: Clause Translation] Type English glosses separated by spaces ('s' reveal, 'b' back).")

    while True:
        inc = sample_incidents(1, cpu)
        ids, _ = render_stories_to_ids(inc, word_to_id, cfg.max_story_len, cpu)
        clauses = _split_clauses(ids[0].tolist())
        clause = random.choice(clauses)
        al_str = " ".join(id_to_alpha[t] for t in clause)
        en_words = [id_to_eng[t] for t in clause]

        print(f"\nPhrase: >>> {al_str}. <<<  ({len(clause)} words)")
        raw = input("Translate: ").strip().lower()
        if raw == "b":
            save_progress(prog, DEFAULT_WIKI_DIR)
            return
        if raw == "s":
            _print_interlinear(clause + [SEP_ID], id_to_alpha, id_to_eng)
            continue

        guess = [w.strip(".,!?;:") for w in raw.split()]
        hits = 0
        for i, (tid, exp_w) in enumerate(zip(clause, en_words)):
            got_w = guess[i] if i < len(guess) else "<missing>"
            ok = got_w == exp_w.lower()
            hits += int(ok)
            # Update Leitner box for each word (tid - 2 maps back to wiki.entries index)
            if tid >= 2 and (tid - 2) < len(wiki.entries):
                prog.record(wiki.entries[tid - 2], ok)
            tag = "OK  " if ok else "MISS"
            print(f"  [{tag}] {id_to_alpha[tid]:8s} -> {exp_w:10s} (you: {got_w})")

        print(f"Score: {hits}/{len(clause)} words correct.")
        save_progress(prog, DEFAULT_WIKI_DIR)


def drill_stories(
    prog: TrainerProgress,
    word_to_id: Dict[str, int],
    id_to_alpha: List[str],
    id_to_eng: List[str],
):
    cfg = EpisodicConfig()
    cpu = torch.device("cpu")
    print("\n[Level 4: Full Story Reading] Read the AlphaLanguage chronicle and answer comprehension checks.")

    while True:
        inc = sample_incidents(1, cpu)
        ids, _ = render_stories_to_ids(inc, word_to_id, cfg.max_story_len, cpu)
        row = ids[0].tolist()
        print("\n" + "-" * 78)
        print(f"STORY:\n  {story_ids_to_alpha(row, id_to_alpha)}")
        print("-" * 78)

        cmd = input("Press Enter to start questions, 'g' for interlinear gloss immediately, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            print()
            _print_interlinear(row, id_to_alpha, id_to_eng)
            continue

        # Q1: Role-order syntax test when causal chain exists
        if int(inc["has_chain"][0].item()) == 1:
            e1 = ENTITIES[int(inc["e1_ent"][0].item())]
            e2 = ENTITIES[int(inc["e2_ent"][0].item())]
            verb = CHAIN_VERBS[int(inc["chain_rel"][0].item())]
            subj = e1 if int(inc["chain_dir"][0].item()) == 0 else e2
            pair = [e1, e2]
            random.shuffle(pair)
            print(f"\nQ1 (Role Syntax): Who PERFORMED '{verb}' in sentence 2?")
            print(f"  [1] {pair[0]}   [2] {pair[1]}")
            ans = input("Choice [1/2]: ").strip()
            if ans in ("1", "2"):
                ok = pair[int(ans) - 1] == subj
                print("  [OK] Exact role order!" if ok else f"  [MISS] Subject was '{subj}'.")

        # Q2: Obstacle outcome when Event 3 exists
        if int(inc["has_obs"][0].item()) == 1:
            true_out = OBS_OUTCOMES[int(inc["obs_outcome"][0].item())]
            print("\nQ2 (Obstacle): What happened to the gate?")
            for i, opt in enumerate(OBS_OUTCOMES, 1):
                print(f"  [{i}] {opt}")
            ans = input("Choice [1-3]: ").strip()
            if ans in ("1", "2", "3"):
                ok = OBS_OUTCOMES[int(ans) - 1] == true_out
                print("  [OK]" if ok else f"  [MISS] It was '{true_out}'.")

        # Q3: Rescue target sector
        true_sec = SECTORS[int(inc["tgt_sec"][0].item())]
        print("\nQ3 (Rescue Target): Which sector needs rescue?")
        for i, sname in enumerate(SECTORS, 1):
            print(f"  [{i}] {sname}")
        ans = input("Choice [1-4]: ").strip()
        if ans in ("1", "2", "3", "4"):
            ok = SECTORS[int(ans) - 1] == true_sec
            print("  [OK]" if ok else f"  [MISS] Target sector was '{true_sec}'.")

        print("\nInterlinear gloss:")
        _print_interlinear(row, id_to_alpha, id_to_eng)
        nxt = input("Another story? [Enter=yes / b=back]: ").strip().lower()
        if nxt == "b":
            return


def _choose_category_filter(entries: List[WikiEntry]) -> List[WikiEntry]:
    cats = list(dict.fromkeys(e.category for e in entries))
    print("\nFilter by category (Enter = all):")
    for i, c in enumerate(cats, 1):
        print(f"  [{i}] {c}")
    raw = input("Choice: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(cats):
        chosen = cats[int(raw) - 1]
        return [e for e in entries if e.category == chosen]
    return entries


def run_trainer_mode():
    if not wiki_exists(DEFAULT_WIKI_DIR):
        raise FileNotFoundError(
            f"'{DEFAULT_WIKI_DIR}/lexicon.json' not found. "
            "Run 'python main.py --mode episodic' first to populate the 44-word dictionary."
        )

    wiki = load_wiki(DEFAULT_WIKI_DIR)
    prog = load_progress(DEFAULT_WIKI_DIR)
    assigned = [e for e in wiki.entries if e.word]
    word_to_id, id_to_alpha, id_to_eng, has_story_words = _build_story_maps(wiki)

    print(
        f"AlphaLanguage Human Trainer loaded ({len(assigned)} words from '{DEFAULT_WIKI_DIR}/lexicon.json')"
    )
    show_stats(wiki, prog)

    while True:
        print("\n" + "=" * 78)
        print("TRAINER MENU")
        print("0 - Prefix & category cheat sheet")
        print("1 - Level 1: Recognition (AlphaLang -> Meaning, spaced repetition)")
        print("2 - Level 2: Active Recall (Meaning -> type AlphaLang word)")
        print("3 - Level 3: Clause translation (phrase -> word-by-word check)")
        print("4 - Level 4: Full story reading + role syntax quiz + interlinear gloss")
        print("5 - Show progress stats & hardest words")
        print("r - Reset learning progress")
        print("q - Quit")
        print("=" * 78)

        cmd = input("\nSelect mode [0-5 / r / q]: ").strip().lower()
        if cmd == "q":
            save_progress(prog, DEFAULT_WIKI_DIR)
            print("Progress saved to 'agent_wiki/progress.json'. See you next session!")
            break
        elif cmd == "0":
            show_prefix_cheatsheet(wiki)
        elif cmd == "1":
            pool = _choose_category_filter(assigned)
            drill_recognition(wiki, prog, pool)
        elif cmd == "2":
            pool = _choose_category_filter(assigned)
            drill_recall(wiki, prog, pool)
        elif cmd == "3":
            if not has_story_words:
                print("Missing narrative words in agent_wiki. Run 'python main.py --mode episodic' first.")
            else:
                drill_clauses(wiki, prog, word_to_id, id_to_alpha, id_to_eng)
        elif cmd == "4":
            if not has_story_words:
                print("Missing narrative words in agent_wiki. Run 'python main.py --mode episodic' first.")
            else:
                drill_stories(prog, word_to_id, id_to_alpha, id_to_eng)
        elif cmd == "5":
            show_stats(wiki, prog)
        elif cmd == "r":
            confirm = input("Type 'yes' to reset all Leitner box progress: ").strip().lower()
            if confirm == "yes":
                prog = TrainerProgress()
                save_progress(prog, DEFAULT_WIKI_DIR)
                print("Progress reset.")