import random
from typing import Dict, List, Set, Tuple

from src.core.alarm import notify_ready
from src.core.config import CoinageConfig, Lexicon2KConfig
from src.v6_wiki.wiki_store import DEFAULT_WIKI_DIR, load_wiki, wiki_exists
from src.v8_trainer.progress import (
    MAX_BOX,
    TrainerProgress,
    load_progress,
    save_progress,
)
from src.v8_trainer.trainer import show_stats as show_stats_44
from src.v8_trainer.trainer_2k import (
    PROGRESS_2K_FILE,
    Trainer2KItem,
    _build_items as build_items_2k,
    _choose_scope as choose_scope_2k,
    _drill_recall as drill_recall_2k,
    _drill_recognition as drill_recognition_2k,
    _show_cheatsheet as show_cheatsheet_2k,
    _show_stats as show_stats_2k,
)
from src.v8_trainer.trainer_ambient import (
    PROGRESS_AMB_FILE,
    AmbientTrainerItem,
    _build_items as build_items_amb,
    _choose_scope as choose_scope_amb,
    _drill_recall as drill_recall_amb,
    _drill_recognition as drill_recognition_amb,
    _show_cheatsheet as show_cheatsheet_amb,
    _show_stats as show_stats_amb,
)
from src.v9_lexicon2k.build_lexicon import Lex2KEntry, load_lexicon_2k
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    PREFIX_MARKERS,
    RADIO_ACT,
    RADIO_AFF,
    RADIO_NEG,
    RADIO_PASS,
    RADIO_RB,
    TENSE_KEYS,
    parse_syllables,
)
from src.v9_lexicon2k.morpheme_net import compose_sentence_words
from src.v9_lexicon2k.phonosemantics import classify_prefix, print_prefix_table
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP, AmbientLexicon, load_ambient_lexicon
from src.v12_ambient_world.alley_world import (
    generate_alley_world,
    move_alley_observer,
    narrate_alley,
    render_alley_ascii,
    turn_alley_observer,
)
from src.v14_ma_tactical.ppo_tac import run_tactical_briefing_lab
from src.v15_recursive_syntax.syntax_gen import (
    CAUSAL_CONNS,
    COND_ADJS,
    Q_TYPES,
    RecDoc,
    SyntaxVocab,
    format_syntax_tree,
    load_syntax_vocab,
    render_rec_doc,
    sample_rec_doc,
)
from src.v16_compact_lang.compact_codec import (
    _glue,
    compress_doc,
    split_word_parts,
    translate_compact_to_simplified,
)
from src.v17_alley_ppo.alley_listener import (
    NUM_AR,
    NUM_COL,
    NUM_DST,
    NUM_LM,
    NUM_NUM,
    NUM_POS,
    NUM_SZ,
    NUM_VB,
    format_scout_report_3tier,
)
from src.v18_word_coinage.coinage_net import (
    CMD_TYPES,
    DEF_POS_WORDS,
    format_def_3tier,
    format_ref_3tier,
    sample_coinage_doc,
)
from src.v18_word_coinage.neologism_store import (
    NeologismEntry,
    build_free_3syl_pools,
    coin_concept_smart_interactive,
    load_neologisms,
    save_neologisms,
    validate_neologism_word,
)
from src.v19_radio_dialect.radio_codec import (
    frame_compact_word_radio,
    render_radio_doc,
    render_simple_radio_doc,
    strip_radio_to_compact,
    strip_simple_radio_to_v1,
)

_CLAUSE_LABELS = ["S1", "S2", "S3", "Q", "A"]
_ROLE_PREFIX_KEYS: Set[str] = {"AGT", "PAT", "CAUS", "TGT", "EFF"}
_POSTFIX_KEYS: Set[str] = set(NUMBER_KEYS) | {"VERB", "NOM", "ADJ", "ADV"}
_ZERO_MARKED_KEYS: Set[str] = {"SG", "PRES", "REL_1_1", "DECL", "AFF", "ACT"}
_MOOD_ORDER: List[str] = ["DECL", "Q", "IMP"]

def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 8):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("    AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("    EN: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))

def _build_classic_words(sv: SyntaxVocab) -> List[str]:
    m = lambda k: GRAMMAR_MARKERS[k][0]
    return [
        _glue(sv.w("grow"), [m("REL_N_1"), m("PASS"), m("NEG")]),
        _glue(sv.w("grow"), [m("REL_1_N"), m("PASS"), m("NEG")]),
        _glue(sv.w("core"), [], [m("CAUS")]),
        _glue(sv.w("core"), [], [PREFIX_MARKERS["EFF"]]),
        _glue(sv.w("forest"), [m("PL")], [m("TGT")]),
        _glue(sv.w("go"), [m("FUT"), m("Q")]),
        _glue(sv.w("go"), [m("IMP"), m("NEG")]),
        _glue(sv.w("see"), [m("PAST"), m("NEG")]),
    ]

def _describe_word_breakdown(
    word: str,
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
) -> bool:
    try:
        pfxs, root, sfxs = split_word_parts(word)
    except ValueError as exc:
        print(f"  [Invalid syllable structure] {exc}")
        return False

    pfx_inv = {v: k for k, v in PREFIX_MARKERS.items()}
    e = al_to_entry.get(root)
    root_gloss = f"'{e.english}' ({e.pos}, #{e.rank})" if e is not None else "<unknown root>"

    def fmt_m(m_str: str) -> str:
        if m_str in marker_to_info:
            return f"{m_str}={marker_to_info[m_str][0]} ({marker_to_info[m_str][1]})"
        if m_str in pfx_inv:
            return f"{m_str}={pfx_inv[m_str]} (prefix marker)"
        return f"{m_str}=?"

    pfx_desc = ", ".join(fmt_m(p) for p in pfxs) if pfxs else "(none)"
    sfx_desc = (
        ", ".join(fmt_m(s) for s in sfxs)
        if sfxs
        else "(none — zero-marked defaults: DECL/PRES/SG/REL_1_1/ACT/AFF)"
    )
    pc = classify_prefix(root)
    cls_line = f"{pc.prefix}- [{pc.key}] {pc.label}" if pc is not None else "<unclassified>"
    print(f"  Compact v2:  {word}")
    print(f"  Compact-R:   {' '.join(frame_compact_word_radio(word))}")
    print(f"  Prefixes:    {pfx_desc}")
    print(f"  Root:        {root or '<none>'} -> {root_gloss}")
    print(f"  Prefix Cls:  {cls_line}")
    print(f"  u-Suffixes:  {sfx_desc}")
    return True

def _show_5way_doc(sv: SyntaxVocab, doc: RecDoc, show_tree: bool = True):
    v2_al, _ = compress_doc(sv, doc)
    cr_al = render_radio_doc(sv, doc)
    v1_al, v1_en = render_rec_doc(sv, doc)
    sr_al = render_simple_radio_doc(sv, doc)

    print("\n" + "=" * 78)
    print(f"5-TIER PARALLEL VIEW (depth={doc.depth})")
    print("=" * 78)
    if show_tree:
        print(format_syntax_tree(doc))
    for lbl, c2, cr, c1, sr, ce in zip(_CLAUSE_LABELS, v2_al, cr_al, v1_al, sr_al, v1_en):
        print(f"\n[{lbl}]")
        print(f"  Compact v2 ({len(c2):2d}w): {' '.join(c2)}")
        print(f"  Compact-R  ({len(cr):2d}w): {' '.join(cr)}")
        print(f"  Simple  v1 ({len(c1):2d}w): {' '.join(c1)}")
        print(f"  Simple-R   ({len(sr):2d}w): {' '.join(sr)}")
        _print_interlinear(c1, ce)

def _corrupt_radio_clauses(
    clauses: List[List[str]], drop_prob: float
) -> Tuple[List[str], List[str], int, int]:
    noisy_lines: List[str] = []
    diff_lines: List[str] = []
    dropped = total = 0
    for words in clauses:
        noisy_w: List[str] = []
        diff_w: List[str] = []
        for w in words:
            syls = parse_syllables(w)
            kept: List[str] = []
            marked: List[str] = []
            for s in syls:
                total += 1
                if random.random() < drop_prob:
                    dropped += 1
                    marked.append(f"[{s}]")
                else:
                    kept.append(s)
                    marked.append(s)
            if kept:
                noisy_w.append("".join(kept))
            diff_w.append("".join(marked))
        if not noisy_w and words:
            noisy_w.append(words[0])
        noisy_lines.append(" ".join(noisy_w))
        diff_lines.append(" ".join(diff_w))
    return noisy_lines, diff_lines, dropped, total

def _build_marker_item_map(items_2k: List[Trainer2KItem]) -> Dict[str, Trainer2KItem]:
    out: Dict[str, Trainer2KItem] = {}
    for it in items_2k:
        if it.is_grammar:
            key = it.wiki_entry.meaning.split(" ", 1)[0]
            out[key] = it
    return out

# ---------------------------------------------------------------------------
# [1] Core Words & All 29 u-Markers (Leitner Spaced Repetition)
# ---------------------------------------------------------------------------
def _menu_words_and_markers(
    items_2k: List[Trainer2KItem],
    by_key_2k: Dict[str, Trainer2KItem],
    prog_2k: TrainerProgress,
    items_amb: List[AmbientTrainerItem],
    by_key_amb: Dict[str, AmbientTrainerItem],
    prog_amb: TrainerProgress,
):
    markers_only = [it for it in items_2k if it.is_grammar]
    while True:
        print("\n" + "=" * 78)
        print(f"[1] CORE WORDS & ALL {len(GRAMMAR_MARKERS)} u-MARKERS (Leitner Spaced Repetition)")
        print(f"  1 - {len(GRAMMAR_MARKERS)} u-markers only (Recognition)")
        print(f"  2 - {len(GRAMMAR_MARKERS)} u-markers only (Active Recall)")
        print("  3 - 2K Lexicon tiers (Recognition -> progress_2k.json)")
        print("  4 - 2K Lexicon tiers (Active Recall -> progress_2k.json)")
        print("  5 - Ambient 14 axes (Recognition -> progress_ambient.json)")
        print("  6 - Ambient 14 axes (Active Recall -> progress_ambient.json)")
        print("  b - Back")
        print("=" * 78)
        cmd = input("Choice [1-6 / b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "1":
            drill_recognition_2k(markers_only, items_2k, by_key_2k, prog_2k)
        elif cmd == "2":
            drill_recall_2k(markers_only, by_key_2k, prog_2k)
        elif cmd == "3":
            drill_recognition_2k(choose_scope_2k(items_2k), items_2k, by_key_2k, prog_2k)
        elif cmd == "4":
            drill_recall_2k(choose_scope_2k(items_2k), by_key_2k, prog_2k)
        elif cmd == "5":
            drill_recognition_amb(choose_scope_amb(items_amb), items_amb, by_key_amb, prog_amb)
        elif cmd == "6":
            drill_recall_amb(choose_scope_amb(items_amb), by_key_amb, prog_amb)

# ---------------------------------------------------------------------------
# [2] Prefix / Suffix Agglutination & Zero-Marking Breakdown Lab
# ---------------------------------------------------------------------------
def _sample_agglutinated_word(
    sv: SyntaxVocab,
) -> Tuple[str, str, List[str], str]:
    kind = random.choice(["verb", "noun", "role_noun", "time", "go_mood"])
    if kind == "verb":
        root = sv.w(random.choice(AXIS_LOOKUP["verb"][0]))
        ar_i = random.randrange(len(ARITY_KEYS))
        vo = random.randrange(2)
        pol = random.randrange(2)
        affs: List[str] = []
        keys: List[str] = []
        if ar_i != 0:
            ak = ARITY_KEYS[ar_i]
            affs.append(GRAMMAR_MARKERS[ak][0])
            keys.append(ak)
        if vo:
            affs.append(GRAMMAR_MARKERS["PASS"][0])
            keys.append("PASS")
        if pol:
            affs.append(GRAMMAR_MARKERS["NEG"][0])
            keys.append("NEG")
        return _glue(root, affs), root, keys, "zero-marked defaults on verb: REL_1_1, ACT, AFF"
    if kind == "role_noun":
        root = sv.w(random.choice(AXIS_LOOKUP["landmark"][0]))
        rk = random.choice(["AGT", "PAT", "CAUS", "TGT", "EFF"])
        pfx = PREFIX_MARKERS[rk] if rk in PREFIX_MARKERS else GRAMMAR_MARKERS[rk][0]
        num_i = random.randrange(len(NUMBER_KEYS))
        affs = [GRAMMAR_MARKERS[NUMBER_KEYS[num_i]][0]] if num_i != 0 else []
        keys = [rk] + ([NUMBER_KEYS[num_i]] if num_i != 0 else [])
        return _glue(root, affs, [pfx]), root, keys, "role prefix comes BEFORE the root; SG is zero-marked"
    if kind == "noun":
        root = sv.w(random.choice(AXIS_LOOKUP["landmark"][0]))
        num_i = random.randrange(len(NUMBER_KEYS))
        affs = [GRAMMAR_MARKERS[NUMBER_KEYS[num_i]][0]] if num_i != 0 else []
        keys = [NUMBER_KEYS[num_i]] if num_i != 0 else []
        return _glue(root, affs), root, keys, "zero-marked default on noun: SG (1)"
    if kind == "time":
        root = sv.w(random.choice(AXIS_LOOKUP["time"][0]))
        t_i = random.randrange(len(TENSE_KEYS))
        m_i = random.randrange(3)
        affs = []
        keys = []
        if t_i != 1:
            tk = TENSE_KEYS[t_i]
            affs.append(GRAMMAR_MARKERS[tk][0])
            keys.append(tk)
        if m_i == 1:
            affs.append(GRAMMAR_MARKERS["Q"][0])
            keys.append("Q")
        elif m_i == 2:
            affs.append(GRAMMAR_MARKERS["IMP"][0])
            keys.append("IMP")
        return _glue(root, affs), root, keys, "zero-marked defaults on time: PRES, DECL"
    root = sv.w("go")
    pat = random.choice([["IMP"], ["IMP", "NEG"], ["FUT"], ["FUT", "NEG"], ["FUT", "Q"]])
    affs = [GRAMMAR_MARKERS[k][0] for k in pat]
    return _glue(root, affs), root, list(pat), "Compact-R frames NEG with 'keumiki' and splits VV+u seams"

def _agglutination_quiz(
    sv: SyntaxVocab,
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
    marker_items: Dict[str, Trainer2KItem],
    prog_2k: TrainerProgress,
):
    print("\n[Prefix/Suffix & Zero-Marking Quiz] Enter root + marker keys ('none' if bare, 'b' back).")
    while True:
        word, root, exp_keys, zm_hint = _sample_agglutinated_word(sv)
        print(f"\nWord: >>> {word} <<<   (Compact-R: '{' '.join(frame_compact_word_radio(word))}')")
        raw_root = input("  Root (AlphaLang or English, 's' reveal, 'b' back): ").strip().lower()
        if raw_root == "b":
            save_progress(prog_2k, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
            return
        if raw_root == "s":
            _describe_word_breakdown(word, al_to_entry, marker_to_info)
            print(f"  Tip: {zm_hint}")
            continue

        e = al_to_entry.get(root)
        en_root = e.english.lower() if e is not None else ""
        root_ok = raw_root == root or (en_root != "" and raw_root == en_root)
        print(f"  [{'OK' if root_ok else 'MISS'}] Root = '{root}' ({en_root or '?'})")
        if e is not None:
            prog_2k.record(build_items_2k([e])[0][0].wiki_entry, root_ok)

        raw_m = input("  Marker keys (space-separated, or 'none' if zero-marked): ").strip().upper()
        got_set = set() if raw_m in ("", "NONE", "0") else set(raw_m.split())
        exp_set = set(exp_keys)
        m_ok = got_set == exp_set
        exp_str = " ".join(exp_keys) if exp_keys else "none (zero-marked)"
        print(f"  [{'OK' if m_ok else 'MISS'}] Markers = {exp_str}")
        for mk in exp_keys:
            if mk in marker_items:
                prog_2k.record(marker_items[mk].wiki_entry, mk in got_set)

        _describe_word_breakdown(word, al_to_entry, marker_to_info)
        print(f"  Note: {zm_hint}")
        save_progress(prog_2k, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)

def _menu_agglutination(
    sv: SyntaxVocab,
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
    marker_items: Dict[str, Trainer2KItem],
    prog_2k: TrainerProgress,
):
    while True:
        print("\n" + "=" * 78)
        print("[2] PREFIX / SUFFIX AGGLUTINATION & ZERO-MARKING LAB")
        print("  1 - Walkthrough of classic prefixed/suffixed words")
        print("  2 - Interactive dissection & zero-marking quiz (updates progress_2k.json)")
        print("  3 - Dissect any word you type")
        print("  b - Back")
        print("=" * 78)
        cmd = input("Choice [1-3 / b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "1":
            print("\nZero-marked defaults in Compact v2: DECL, PRES, SG, REL_1_1, ACT, AFF")
            print("Roles precede the root (una/une/uni/uno/ue); NEG ('u') is ALWAYS last.")
            for w in _build_classic_words(sv):
                print()
                _describe_word_breakdown(w, al_to_entry, marker_to_info)
        elif cmd == "2":
            _agglutination_quiz(sv, al_to_entry, marker_to_info, marker_items, prog_2k)
        elif cmd == "3":
            w = input("Enter AlphaLang word: ").strip().lower()
            if w:
                _describe_word_breakdown(w, al_to_entry, marker_to_info)

# ---------------------------------------------------------------------------
# [3] 5-Tier Translation & Conversion Lab
# ---------------------------------------------------------------------------
def _drill_conversion(sv: SyntaxVocab):
    print("\nConversion direction:")
    print("  [1] Compact-R -> Compact v2")
    print("  [2] Simple v1 -> Compact v2")
    print("  [3] Compact v2 -> Compact-R")
    print("  [4] Simple v1 -> Simple-R")
    print("  [5] Compact v2 -> Simple v1")
    pick = input("Choice [1-5, Enter=2]: ").strip()
    pairs = {
        "1": ("Compact-R", "Compact v2"),
        "2": ("Simple v1", "Compact v2"),
        "3": ("Compact v2", "Compact-R"),
        "4": ("Simple v1", "Simple-R"),
        "5": ("Compact v2", "Simple v1"),
    }
    src_name, tgt_name = pairs.get(pick, ("Simple v1", "Compact v2"))
    print(f"\n[{src_name} -> {tgt_name}] Type the target clause ('s' reveal, 'g' 5-way, 'b' back).")

    while True:
        doc = sample_rec_doc(depth=random.choice([2, 3]))
        v2_al, _ = compress_doc(sv, doc)
        cr_al = render_radio_doc(sv, doc)
        v1_al, v1_en = render_rec_doc(sv, doc)
        sr_al = render_simple_radio_doc(sv, doc)
        tier_map = {
            "Compact v2": v2_al,
            "Compact-R": cr_al,
            "Simple v1": v1_al,
            "Simple-R": sr_al,
        }
        ci = random.choice([1, 2, 3, 4])
        src_w = tier_map[src_name][ci]
        tgt_w = tier_map[tgt_name][ci]

        print(f"\n[{_CLAUSE_LABELS[ci]}] {src_name}: >>> {' '.join(src_w)} <<<")
        print(f"  English hint: {' '.join(v1_en[ci])}")
        raw = input(f"  {tgt_name} ({len(tgt_w)}w): ").strip().lower()
        if raw == "b":
            return
        if raw == "g":
            _show_5way_doc(sv, doc, show_tree=True)
            continue
        if raw == "s":
            print(f"  Target: >>> {' '.join(tgt_w)} <<<")
            continue

        guess = raw.split()
        hits = 0
        for i, exp_w in enumerate(tgt_w):
            got = guess[i] if i < len(guess) else "<missing>"
            ok = got == exp_w
            hits += int(ok)
            print(f"  [{'OK  ' if ok else 'MISS'}] #{i+1}: expected '{exp_w}', got '{got}'")
        if len(guess) > len(tgt_w):
            print(f"  [EXTRA] Ignored extra token(s): {' '.join(guess[len(tgt_w):])}")
        print(f"Score: {hits}/{len(tgt_w)}")
        if hits < len(tgt_w):
            print(f"  Compact v2: {' '.join(v2_al[ci])}")
            print(f"  Compact-R:  {' '.join(cr_al[ci])}")
            print(f"  Simple v1:  {' '.join(v1_al[ci])}")
            print(f"  Simple-R:   {' '.join(sr_al[ci])}")

def _live_translator(
    sv: SyntaxVocab,
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
):
    print("\n[Live Lossless Translator] Paste 5 clauses separated by '|' (Compact v2 / Compact-R / Simple-R),")
    print("or enter a single word to dissect it. Press Enter empty to go back.")
    radio_ctrl = {RADIO_AFF, RADIO_NEG, RADIO_ACT, RADIO_PASS, RADIO_RB}
    while True:
        raw = input("\nInput: ").strip().lower()
        if not raw:
            return
        if "|" not in raw and len(raw.split()) == 1:
            _describe_word_breakdown(raw, al_to_entry, marker_to_info)
            continue
        parts = [p.strip().split() for p in raw.split("|")]
        if len(parts) != 5 or any(not p for p in parts):
            print("  Expected 5 non-empty clauses separated by '|' (S1 | S2 | S3 | Q | A).")
            continue
        try:
            is_radio = any(w in radio_ctrl for c in parts for w in c)
            if is_radio and sv.w("which") in parts[0]:
                v1_parts = strip_simple_radio_to_v1(parts)
                print("\n[Decompressed Simple-R -> Simple v1]")
                for lbl, cl in zip(_CLAUSE_LABELS, v1_parts):
                    print(f"  [{lbl}] {' '.join(cl)}")
                continue
            c2 = strip_radio_to_compact(sv, parts) if is_radio else parts
            doc, _, _ = translate_compact_to_simplified(sv, c2)
            _show_5way_doc(sv, doc, show_tree=True)
        except (KeyError, IndexError, ValueError) as exc:
            print(f"  [Parse Error] {exc}")

_EN_TAG_ALIASES: Dict[str, str] = {
    "NOT": "NEG",
    "1:1": "REL_1_1",
    "1:N": "REL_1_N",
    "N:1": "REL_N_1",
    "N:M": "REL_N_M",
    "PASSIVE": "PASS",
    "DID": "PAST",
    "WAS": "PAST",
    "WERE": "PAST",
    "IS": "PRES",
    "ARE": "PRES",
    "AM": "PRES",
    "?": "Q",
    "!": "IMP",
}
_AMBIGUOUS_LOWER_TAGS: Set[str] = {"all", "some", "none", "pass"}
_EN_CONTRACTIONS: Dict[str, List[str]] = {
    "don't": ["PRES", "NEG"],
    "doesn't": ["PRES", "NEG"],
    "didn't": ["PAST", "NEG"],
    "won't": ["FUT", "NEG"],
    "wouldn't": ["COND", "NEG"],
    "isn't": ["PRES", "NEG"],
    "aren't": ["PRES", "NEG"],
    "wasn't": ["PAST", "NEG"],
    "weren't": ["PAST", "NEG"],
}
_EN_ARTICLES: Set[str] = {"a", "an", "the"}

def _marker_val(key: str) -> str:
    if key in GRAMMAR_MARKERS:
        return GRAMMAR_MARKERS[key][0]
    return PREFIX_MARKERS[key]

def _print_en_translator_guide():
    m = lambda k: _marker_val(k)
    print("\n" + "=" * 78)
    print("ENGLISH -> ALPHALANG GRAMMAR & TAG GUIDE (v1 / v2 / Compact-R / Simple-R)")
    print("=" * 78)
    print(f"  Tenses   : PAST({m('PAST')})  PRES({m('PRES')})*  FUT({m('FUT')})  PROG({m('PROG')})  PERF({m('PERF')})  COND({m('COND')})")
    print(f"  Relations: 1:1({m('REL_1_1')})*  1:N({m('REL_1_N')})  N:1({m('REL_N_1')})  N:M({m('REL_N_M')})")
    print(f"  Number   : SG({m('SG')})*  DU({m('DU')})  PL({m('PL')})  ALL({m('ALL')})  SOME({m('SOME')})  NONE({m('NONE')})")
    print(f"  Stance   : DECL({m('DECL')})*  Q({m('Q')})/'?'  IMP({m('IMP')})/'!'  PASS({m('PASS')})  ACT({m('ACT')})*")
    print(f"  Polarity : NEG/not({m('NEG')})  AFF({m('AFF')})*  |  Radio: {RADIO_AFF} / {RADIO_NEG}")
    print(f"  Roles    : AGT({m('AGT')})  PAT({m('PAT')})  CAUS({m('CAUS')})  TGT({m('TGT')})  EFF({m('EFF')})  (prefix in v2/R)")
    print(f"  Derive   : VERB({m('VERB')})  NOM({m('NOM')})  ADJ({m('ADJ')})  ADV({m('ADV')})  (postfix after word)")
    print("  * Zero-marked in Compact v2; explicit in Compact-R and Simple-R.")
    print("  Explicit : attach via word+TAG+TAG  (clauses split by '|')")
    print("  Duplicate glosses (e.g. 'align') trigger interactive disambiguation.")
    print("  Commands : 'e' 10 live examples, 'g' guided S-V-O builder, 'h' guide, 'b' back")
    print("=" * 78)

def _resolve_tag_key(raw: str, force_tag: bool = False) -> str | None:
    up = raw.strip().upper()
    if up in _EN_TAG_ALIASES:
        return _EN_TAG_ALIASES[up]
    if up in GRAMMAR_MARKERS or up in PREFIX_MARKERS:
        if not force_tag and raw.strip() in _AMBIGUOUS_LOWER_TAGS:
            return None
        return up
    return None

def _build_neo_gloss_map(neos: List[NeologismEntry]) -> Dict[str, List[NeologismEntry]]:
    out: Dict[str, List[NeologismEntry]] = {}
    for ne in neos:
        out.setdefault(ne.gloss.lower(), []).append(ne)
    return out

def _prompt_disambiguation(
    tok: str,
    candidates: List[Tuple[str, str, str]],
) -> Tuple[str, str]:
    print(f"\n  Multiple meanings found for '{tok}':")
    for i, (al_w, gl, detail) in enumerate(candidates, 1):
        print(f"    [{i}] {al_w:<10s} ({detail}) -> '{gl}'")
    while True:
        raw = input(f"  Choose meaning [1-{len(candidates)}, Enter=1]: ").strip()
        if raw == "":
            return candidates[0][0], candidates[0][1]
        if raw.isdigit() and 1 <= int(raw) <= len(candidates):
            picked = candidates[int(raw) - 1]
            return picked[0], picked[1]
        print(f"    Enter a number from 1 to {len(candidates)} (or press Enter for 1).")

def _resolve_root(
    tok: str,
    eng_to_entry: Dict[str, Lex2KEntry],
    al_to_entry: Dict[str, Lex2KEntry],
    neo_by_word: Dict[str, NeologismEntry],
    neo_by_gloss: Dict[str, List[NeologismEntry]],
    interactive: bool = True,
    notes: List[str] | None = None,
) -> Tuple[str, str, bool]:
    low = tok.lower()
    candidates: List[Tuple[str, str, str]] = []

    if low in eng_to_entry:
        e = eng_to_entry[low]
        extra_pos = f", also: {e.other_pos}" if e.other_pos else ""
        candidates.append((e.word, e.english, f"lexicon_2k | {e.pos}, #{e.rank}{extra_pos}"))
    if low in neo_by_gloss:
        for ne in neo_by_gloss[low]:
            cls_tag = ne.sem_class or "unclassified"
            detail = f"neologism | {cls_tag}, {ne.status}, {ne.source}, def: {ne.definition_v2}"
            candidates.append((ne.word, ne.gloss, detail))

    if candidates:
        if len(candidates) == 1:
            return candidates[0][0], candidates[0][1], True
        if interactive:
            al_w, gl = _prompt_disambiguation(tok, candidates)
            return al_w, gl, True
        if notes is not None:
            opts = " / ".join(c[0] for c in candidates)
            notes.append(f"multiple meanings for '{tok}' ({opts}) -> using '{candidates[0][0]}'")
        return candidates[0][0], candidates[0][1], True

    if low in al_to_entry:
        e = al_to_entry[low]
        return e.word, e.english, True
    if low in neo_by_word:
        ne = neo_by_word[low]
        return ne.word, ne.gloss, True
    return f"?({tok})", f"?({tok})", False

def _translate_en_clause(
    clause_text: str,
    eng_to_entry: Dict[str, Lex2KEntry],
    al_to_entry: Dict[str, Lex2KEntry],
    neo_by_word: Dict[str, NeologismEntry],
    neo_by_gloss: Dict[str, List[NeologismEntry]],
    interactive: bool = True,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    slots: List[Tuple[str, List[str], str, bool]] = []
    pending_pre: List[str] = []
    notes: List[str] = []
    clause_moods: List[str] = []
    omitted_defaults: List[str] = []

    for raw_tok in clause_text.split():
        tok = raw_tok.strip(",.")
        if not tok:
            continue
        end_moods: List[str] = []
        while len(tok) > 1 and tok[-1] in ("?", "!"):
            end_moods.append("Q" if tok[-1] == "?" else "IMP")
            tok = tok[:-1]
        end_moods.reverse()

        low = tok.lower()
        if low in _EN_ARTICLES and not end_moods:
            notes.append(f"dropped article '{tok}'")
            continue

        if "+" in tok:
            pieces = [p for p in tok.split("+") if p]
            if not pieces:
                continue
            head = pieces[0]
            attached: List[str] = list(pending_pre)
            pending_pre.clear()
            for p in pieces[1:]:
                mk = _resolve_tag_key(p, force_tag=True)
                if mk is not None:
                    attached.append(mk)
                    if mk in ("Q", "IMP"):
                        clause_moods.append(mk)
                else:
                    notes.append(f"unknown tag '+{p}'")
            attached.extend(end_moods)
            clause_moods.extend(end_moods)
            al_w, gl, ok = _resolve_root(
                head, eng_to_entry, al_to_entry, neo_by_word, neo_by_gloss,
                interactive=interactive, notes=notes,
            )
            slots.append((al_w, attached, gl, ok))
            continue

        if low in _EN_CONTRACTIONS:
            pending_pre.extend(_EN_CONTRACTIONS[low])
            clause_moods.extend(end_moods)
            pending_pre.extend(end_moods)
            continue

        mk = _resolve_tag_key(tok, force_tag=False)
        if mk is not None:
            if mk in ("Q", "IMP"):
                clause_moods.append(mk)
            if mk in _POSTFIX_KEYS and slots:
                slots[-1][1].append(mk)
            else:
                pending_pre.append(mk)
            if end_moods:
                clause_moods.extend(end_moods)
                pending_pre.extend(end_moods)
            continue

        al_w, gl, ok = _resolve_root(
            tok, eng_to_entry, al_to_entry, neo_by_word, neo_by_gloss,
            interactive=interactive, notes=notes,
        )
        if not ok:
            mk_fb = _resolve_tag_key(tok, force_tag=True)
            if mk_fb is not None:
                if mk_fb in ("Q", "IMP"):
                    clause_moods.append(mk_fb)
                if mk_fb in _POSTFIX_KEYS and slots:
                    slots[-1][1].append(mk_fb)
                else:
                    pending_pre.append(mk_fb)
                continue

        attached = list(pending_pre)
        pending_pre.clear()
        attached.extend(end_moods)
        clause_moods.extend(end_moods)
        slots.append((al_w, attached, gl, ok))

    if pending_pre:
        if slots:
            slots[-1][1].extend(pending_pre)
        else:
            for k in pending_pre:
                slots.append((_marker_val(k), [], k, True))

    v1_words: List[str] = []
    v2_words: List[str] = []
    r_words: List[str] = []
    gloss_parts: List[str] = []

    for al_root, keys, gl, ok in slots:
        role_keys = [k for k in keys if k in _ROLE_PREFIX_KEYS]
        post_keys = [k for k in keys if k in _POSTFIX_KEYS]
        pre_keys = [k for k in keys if k not in _POSTFIX_KEYS and k not in _ROLE_PREFIX_KEYS]
        pre_non_neg = [k for k in pre_keys if k != "NEG"]
        pre_neg = ["NEG"] if "NEG" in pre_keys else []

        v1_words.extend(_marker_val(k) for k in role_keys + pre_non_neg + pre_neg)
        v1_words.append(al_root)
        v1_words.extend(_marker_val(k) for k in post_keys)

        g_tags = role_keys + pre_non_neg + post_keys + pre_neg
        gloss_parts.append(f"{gl}({'+'.join(g_tags)})" if g_tags else gl)

        if not ok:
            v2_words.append(al_root)
            r_words.append(al_root)
            continue

        kept_sfx: List[str] = []
        for k in pre_non_neg + post_keys + pre_neg:
            if k in _ZERO_MARKED_KEYS:
                if k not in omitted_defaults:
                    omitted_defaults.append(k)
            elif k not in kept_sfx:
                kept_sfx.append(k)

        pfxs = [_marker_val(k) for k in role_keys]
        sfxs = [_marker_val(k) for k in kept_sfx]
        if (pfxs or sfxs) and not al_root.startswith("u"):
            v2_w = _glue(al_root, sfxs, pfxs)
            v2_words.append(v2_w)
            r_words.extend(frame_compact_word_radio(v2_w))
        else:
            v2_words.append(al_root)
            r_words.append(al_root)

    mood_m = _marker_val(clause_moods[-1] if clause_moods else "DECL")
    r_words.append(mood_m)
    return v1_words, v2_words, r_words, gloss_parts, omitted_defaults, notes

def _pick_lex_index(prompt: str, default_en: str, eng_to_idx: Dict[str, int]) -> int | None:
    while True:
        raw = input(f"  {prompt} [Enter='{default_en}', 'b'=cancel]: ").strip().lower()
        if raw == "b":
            return None
        key = raw if raw else default_en
        if key in eng_to_idx:
            return eng_to_idx[key]
        print(f"    '{key}' not found in lexicon_2k.json. Try another English word.")

def _guided_svo_builder(entries: List[Lex2KEntry]):
    eng_to_idx = {e.english: i for i, e in enumerate(entries)}
    print("\n[Guided S-V-O Sentence Translator] (any word from lexicon_2k)")

    print("  Mood:     " + "  ".join(f"{i}:{m}" for i, m in enumerate(_MOOD_ORDER)))
    ms = input("  Mood [Enter=0 DECL]: ").strip()
    mood_i = int(ms) if ms in ("0", "1", "2") else 0

    print("  Tense:    " + "  ".join(f"{i}:{t}" for i, t in enumerate(TENSE_KEYS)))
    ts = input("  Tense [Enter=1 PRES]: ").strip()
    tense_i = int(ts) if ts.isdigit() and 0 <= int(ts) < len(TENSE_KEYS) else 1

    ps = input("  Polarity [0=AFF / 1=NEG(not), Enter=0]: ").strip()
    pol = 1 if ps == "1" else 0

    subj_i = _pick_lex_index("Subject", "drone", eng_to_idx)
    if subj_i is None:
        return
    print("  Subj Num: " + "  ".join(f"{i}:{n}" for i, n in enumerate(NUMBER_KEYS)))
    sns = input("  Subject number [Enter=0 SG]: ").strip()
    snum_i = int(sns) if sns.isdigit() and 0 <= int(sns) < len(NUMBER_KEYS) else 0

    print("  Arity:    " + "  ".join(f"{i}:{a}" for i, a in enumerate(ARITY_KEYS)))
    ars = input("  Relation arity [Enter=0 REL_1_1]: ").strip()
    arity_i = int(ars) if ars.isdigit() and 0 <= int(ars) < len(ARITY_KEYS) else 0

    vs = input("  Voice [0=ACTIVE / 1=PASSIVE, Enter=0]: ").strip()
    voice = 1 if vs == "1" else 0

    verb_i = _pick_lex_index("Verb", "repair", eng_to_idx)
    if verb_i is None:
        return

    obj_i = _pick_lex_index("Object", "valve", eng_to_idx)
    if obj_i is None:
        return
    print("  Obj Num:  " + "  ".join(f"{i}:{n}" for i, n in enumerate(NUMBER_KEYS)))
    ons = input("  Object number [Enter=0 SG]: ").strip()
    onum_i = int(ons) if ons.isdigit() and 0 <= int(ons) < len(NUMBER_KEYS) else 0

    v1_words = compose_sentence_words(
        entries, subj_i, verb_i, obj_i, pol, tense_i, snum_i, onum_i, arity_i, voice
    )
    if mood_i != 0:
        v1_words = [GRAMMAR_MARKERS[_MOOD_ORDER[mood_i]][0]] + v1_words

    s_aff = [] if snum_i == 0 else [GRAMMAR_MARKERS[NUMBER_KEYS[snum_i]][0]]
    o_aff = [] if onum_i == 0 else [GRAMMAR_MARKERS[NUMBER_KEYS[onum_i]][0]]
    v_aff: List[str] = []
    omitted: List[str] = []
    if tense_i != 1:
        v_aff.append(GRAMMAR_MARKERS[TENSE_KEYS[tense_i]][0])
    else:
        omitted.append("PRES")
    if mood_i != 0:
        v_aff.append(GRAMMAR_MARKERS[_MOOD_ORDER[mood_i]][0])
    else:
        omitted.append("DECL")
    if arity_i != 0:
        v_aff.append(GRAMMAR_MARKERS[ARITY_KEYS[arity_i]][0])
    else:
        omitted.append("REL_1_1")
    if voice == 1:
        v_aff.append(GRAMMAR_MARKERS["PASS"][0])
    else:
        omitted.append("ACT")
    if pol == 1:
        v_aff.append(GRAMMAR_MARKERS["NEG"][0])
    else:
        omitted.append("AFF")
    if snum_i == 0 or onum_i == 0:
        omitted.append("SG")

    sw = _glue(entries[subj_i].word, s_aff, [GRAMMAR_MARKERS["AGT"][0]])
    ow = _glue(entries[obj_i].word, o_aff, [GRAMMAR_MARKERS["PAT"][0]])
    vw = _glue(entries[verb_i].word, v_aff)
    v2_words = [ow, sw, vw] if voice == 1 else [sw, ow, vw]

    mood_m = GRAMMAR_MARKERS[_MOOD_ORDER[mood_i]][0]
    r_words = [mood_m]
    for w in v2_words:
        r_words.extend(frame_compact_word_radio(w))
    r_words.extend([RADIO_PASS if voice else RADIO_ACT, RADIO_NEG if pol else RADIO_AFF, mood_m])

    print("\n" + "-" * 78)
    print(
        f"  Meaning:    [{_MOOD_ORDER[mood_i]} | {TENSE_KEYS[tense_i]} | "
        f"{'NEG' if pol else 'AFF'} | {'PASS' if voice else 'ACT'} | {ARITY_KEYS[arity_i]}] "
        f"{entries[subj_i].english}({NUMBER_KEYS[snum_i]}) --{entries[verb_i].english}--> "
        f"{entries[obj_i].english}({NUMBER_KEYS[onum_i]})"
    )
    print(f"  Simple  v1: {' '.join(v1_words)}")
    print(f"  Compact v2: {' '.join(v2_words)}   (zero-marked: {', '.join(omitted)})")
    print(f"  Compact-R:  {' '.join(r_words)}")
    print("-" * 78)

def _render_en_translation(
    raw: str,
    eng_to_entry: Dict[str, Lex2KEntry],
    al_to_entry: Dict[str, Lex2KEntry],
    neo_by_word: Dict[str, NeologismEntry],
    neo_by_gloss: Dict[str, List[NeologismEntry]],
    show_full_join: bool = True,
    interactive: bool = True,
):
    clauses = [c.strip() for c in raw.split("|") if c.strip()]
    v1_all: List[str] = []
    v2_all: List[str] = []
    r_all: List[str] = []
    for idx, cl in enumerate(clauses, 1):
        v1_w, v2_w, r_w, gl, om, notes = _translate_en_clause(
            cl, eng_to_entry, al_to_entry, neo_by_word, neo_by_gloss, interactive=interactive
        )
        tag = f" [Clause {idx}]" if len(clauses) > 1 else ""
        print(f"{tag} Parsed: {' '.join(gl)}")
        print(f"  Simple  v1: {' '.join(v1_w)}")
        print(f"  Compact v2: {' '.join(v2_w)}")
        print(f"  Compact-R:  {' '.join(r_w)}")
        if om:
            print(f"  Zero-marked omitted in v2: {', '.join(om)}")
        if notes:
            print(f"  Notes: {'; '.join(notes)}")
        v1_all.append(" ".join(v1_w))
        v2_all.append(" ".join(v2_w))
        r_all.append(" ".join(r_w))
    if show_full_join and len(clauses) > 1:
        print("  Full Simple  v1: " + " | ".join(v1_all))
        print("  Full Compact v2: " + " | ".join(v2_all))
        print("  Full Compact-R:  " + " | ".join(r_all))

def _print_en_examples(
    eng_to_entry: Dict[str, Lex2KEntry],
    al_to_entry: Dict[str, Lex2KEntry],
    neo_by_word: Dict[str, NeologismEntry],
    neo_by_gloss: Dict[str, List[NeologismEntry]],
):
    fb_notes: List[str] = []

    def pick(word: str, fallback: str) -> str:
        if word in eng_to_entry:
            return word
        fb_notes.append(f"'{word}' not in lexicon_2k -> demo uses '{fallback}'")
        return fallback

    cat_w = pick("cat", "drone")
    dog_w = pick("dog", "sensor")
    stop_w = pick("stop", "end")
    leg_w = pick("leg", "part")

    examples: List[Tuple[str, str, str]] = [
        (
            "1. Simple present (zero-marked defaults)",
            "The man sees the house.",
            "man see house",
        ),
        (
            "2. Past negation + article dropped",
            "The drone did not repair the valve.",
            "drone didn't repair the valve",
        ),
        (
            "3. Future question + VV+u hiatus split",
            "Will you go? Do not cool!",
            "go+FUT+Q | not cool!",
        ),
        (
            "4. Numbers + arity (1:N, N:M) + passive",
            "The valve is not repaired (1:N) by the drones; all sensors scan the two cores (N:M).",
            "drone+PL repair+1:N+PASS+NEG valve | sensor+ALL scan+N:M core+DU",
        ),
        (
            "5. Regular derivation (VERB / ADJ / NOM / ADV)",
            "Morning, rainy, heat, brightly.",
            "morning rain+ADJ hot+NOM bright+ADV",
        ),
        (
            "6. Causal + temporal link with role prefixes",
            "Because the core does not cool, the sensors will therefore change.",
            "because core+CAUS+NEG cool | therefore sensor+EFF+PL change+FUT",
        ),
        (
            "7. Conditional safety order (if -> IMP NEG)",
            "If the forest does not cool, do not go to the tree below here!",
            "if forest+CAUS cool+NEG | tree+TGT go+IMP+NEG below here",
        ),
        (
            "8. Embedded relative clause (which) + spatial chain",
            "An old red house that remains far away between the river and the mountain.",
            "old red house which remain far between river and mountain",
        ),
        (
            "9. Counterfactual Q + passive + concessive",
            "Would the white beacon be dark, even though the tanks were not purged, if a windy storm remains?",
            "white beacon be+COND+Q dark | although tank+PL purge+PAST+PASS+NEG | if wind+ADJ storm remain",
        ),
        (
            "10. Intricate Q + IF + OR + compositional modifier",
            "Will the cat be red if the dog stops being yellow or four-legged?",
            f"{cat_w} be+FUT+Q red | if {dog_w} {stop_w} be yellow or four {leg_w}+ADJ",
        ),
    ]

    print("\n" + "=" * 78)
    print("PROGRESSIVE EN -> ALPHALANG EXAMPLES (1 simple -> 10 intricate)")
    print("=" * 78)
    for title, orig_en, expr in examples:
        print(f"\n[{title}]")
        print(f"  Original:   {orig_en}")
        print(f"  EN input:   {expr}")
        _render_en_translation(
            expr, eng_to_entry, al_to_entry, neo_by_word, neo_by_gloss,
            show_full_join=False, interactive=False,
        )
    if fb_notes:
        print("\n  Fallback note(s) for Example 10 (coin missing words in [7]):")
        for note in fb_notes:
            print(f"    - {note}")

def _english_to_all_translator(
    entries: List[Lex2KEntry],
    al_to_entry: Dict[str, Lex2KEntry],
    coin_cfg: CoinageConfig,
):
    eng_to_entry = {e.english: e for e in entries}
    neos = load_neologisms(coin_cfg.neo_json)
    neo_by_word = {ne.word.lower(): ne for ne in neos}
    neo_by_gloss = _build_neo_gloss_map(neos)

    _print_en_translator_guide()
    while True:
        print(
            "\nCommands: type English/tags (split clauses with '|'), "
            "'e' examples, 'g' guided S-V-O, 'h' guide, 'b' back"
        )
        raw = input("EN> ").strip()
        low = raw.lower()
        if not raw or low == "b":
            return
        if low == "h":
            _print_en_translator_guide()
            continue
        if low == "e":
            _print_en_examples(eng_to_entry, al_to_entry, neo_by_word, neo_by_gloss)
            continue
        if low == "g":
            _guided_svo_builder(entries)
            continue

        print()
        _render_en_translation(
            raw, eng_to_entry, al_to_entry, neo_by_word, neo_by_gloss,
            show_full_join=True, interactive=True,
        )

def _menu_4tier_translation(
    entries: List[Lex2KEntry],
    sv: SyntaxVocab,
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
    coin_cfg: CoinageConfig,
):
    while True:
        print("\n" + "=" * 78)
        print("[3] 5-TIER TRANSLATION LAB (EN / v1 / v2 / Compact-R / Simple-R)")
        print("  1 - Show a random 5-tier parallel passage (depth 2-4)")
        print("  2 - Interactive clause conversion drill")
        print("  3 - Live lossless translator (Compact v2 / Compact-R / Simple-R)")
        print("  4 - English -> v1 / v2 / Compact-R translator (+ disambiguation)")
        print("  b - Back")
        print("=" * 78)
        cmd = input("Choice [1-4 / b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "1":
            ds = input("Depth [2 / 3 / 4, Enter=3]: ").strip()
            d = int(ds) if ds in ("2", "3", "4") else 3
            _show_5way_doc(sv, sample_rec_doc(depth=d), show_tree=True)
        elif cmd == "2":
            _drill_conversion(sv)
        elif cmd == "3":
            _live_translator(sv, al_to_entry, marker_to_info)
        elif cmd == "4":
            _english_to_all_translator(entries, al_to_entry, coin_cfg)

# ---------------------------------------------------------------------------
# [4] Full Recursive Passage Reading Quiz
# ---------------------------------------------------------------------------
def _quiz_recursive_passages(sv: SyntaxVocab):
    print("\nSelect passage dialect:")
    print("  [1] Simple v1   [2] Simple-R   [3] Compact-R   [4] Compact v2   [5] Mixed")
    dp = input("Dialect [1-5, Enter=5]: ").strip()
    ds = input("Depth [2 / 3 / 4, Enter=3]: ").strip()
    fixed_depth = int(ds) if ds in ("2", "3", "4") else 3
    lm_names = AXIS_LOOKUP["landmark"][0]
    ok_sum = tot_sum = 0

    while True:
        doc = sample_rec_doc(depth=fixed_depth)
        dialect = dp if dp in ("1", "2", "3", "4") else random.choice(["1", "2", "3", "4"])
        if dialect == "1":
            clauses, _ = render_rec_doc(sv, doc)
            d_label = "Simple v1"
        elif dialect == "2":
            clauses = render_simple_radio_doc(sv, doc)
            d_label = "Simple-R"
        elif dialect == "3":
            clauses = render_radio_doc(sv, doc)
            d_label = "Compact-R"
        else:
            clauses, _ = compress_doc(sv, doc)
            d_label = "Compact v2"

        total_w = sum(len(c) for c in clauses)
        print("\n" + "-" * 78)
        print(f"PASSAGE [{d_label} | depth={doc.depth} | {total_w} words]")
        for lbl, cl in zip(_CLAUSE_LABELS, clauses):
            print(f"  [{lbl}] {' '.join(cl)}")
        print("-" * 78)

        cmd = input("Enter to quiz, '5' reveal all 5 tiers, 'b' back: ").strip().lower()
        if cmd == "b":
            if tot_sum:
                print(f"Session score: {ok_sum}/{tot_sum} ({100.0*ok_sum/tot_sum:.1f}%)")
            return
        if cmd == "5":
            _show_5way_doc(sv, doc, show_tree=True)
            continue

        opts = [lm_names[nd.landmark] for nd in doc.nodes]
        random.shuffle(opts)

        true_cause = lm_names[doc.nodes[doc.cause_idx].landmark]
        print(f"\nQ1 (S2 Causal, '{CAUSAL_CONNS[doc.causal_conn]}'): Which landmark is the CAUSE?")
        for i, o in enumerate(opts, 1):
            print(f"  [{i}] {o}", end="  ")
        print()
        a1 = input("Choice: ").strip()
        if a1.isdigit() and 1 <= int(a1) <= len(opts):
            ok = opts[int(a1) - 1] == true_cause
            ok_sum += int(ok)
            tot_sum += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {true_cause}")

        print(f"\nQ2 (S3 Cond, adj='{COND_ADJS[doc.cond_adj]}'): Should you GO or NOT GO?")
        a2 = input("Choice [1=GO / 2=NOT GO]: ").strip()
        if a2 in ("1", "2"):
            ok = (int(a2) - 1) == doc.act_neg
            ok_sum += int(ok)
            tot_sum += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {'NOT GO' if doc.act_neg else 'GO'}")

        true_tgt = lm_names[doc.nodes[doc.tgt_idx].landmark]
        print("\nQ3 (S3 Target): Which landmark does S3 direct you to (or away from)?")
        for i, o in enumerate(opts, 1):
            print(f"  [{i}] {o}", end="  ")
        print()
        a3 = input("Choice: ").strip()
        if a3.isdigit() and 1 <= int(a3) <= len(opts):
            ok = opts[int(a3) - 1] == true_tgt
            ok_sum += int(ok)
            tot_sum += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {true_tgt}")

        true_ans = lm_names[doc.ans_kind]
        print(f"\nQ4 (S4 Q&A, {Q_TYPES[doc.q_type]}): Which landmark answers Q?")
        for i, o in enumerate(opts, 1):
            print(f"  [{i}] {o}", end="  ")
        print()
        a4 = input("Choice: ").strip()
        if a4.isdigit() and 1 <= int(a4) <= len(opts):
            ok = opts[int(a4) - 1] == true_ans
            ok_sum += int(ok)
            tot_sum += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {true_ans}")

        print(f"\nRunning score: {ok_sum}/{tot_sum}")
        _show_5way_doc(sv, doc, show_tree=True)

# ---------------------------------------------------------------------------
# [5] Radio Static Listening Drill (Compact-R or Simple-R, up to 50%)
# ---------------------------------------------------------------------------
def _radio_listening_drill(sv: SyntaxVocab):
    dl = input("\nDialect: [1] Compact-R   [2] Simple-R [Enter=1]: ").strip()
    use_simple = dl == "2"
    d_name = "Simple-R" if use_simple else "Compact-R"

    print("\nSelect radio static level (true syllable deletion — NO '_' holes!):")
    print("  [1] Light (10%)  [2] Medium (20%)  [3] Heavy (35%)  [4] Extreme (50%)")
    lv = input("Choice [1-4, Enter=3]: ").strip()
    drop_prob = {"1": 0.10, "2": 0.20, "3": 0.35, "4": 0.50}.get(lv, 0.35)
    lm_names = AXIS_LOOKUP["landmark"][0]
    hits = asked = 0

    while True:
        doc = sample_rec_doc(depth=random.choice([2, 3]))
        vr_al = render_simple_radio_doc(sv, doc) if use_simple else render_radio_doc(sv, doc)
        noisy_lines, diff_lines, dropped, total = _corrupt_radio_clauses(vr_al, drop_prob)

        print("\n" + "-" * 78)
        print(
            f"{d_name} STATIC ({drop_prob*100:.0f}% target | "
            f"actual dropped: {dropped}/{total} syllables = {100.0*dropped/max(1, total):.1f}%)"
        )
        for lbl, line in zip(_CLAUSE_LABELS, noisy_lines):
            print(f"  [{lbl}] {line}")
        print("-" * 78)

        cmd = input("Enter to decode safety order, 'r' clean radio, 'b' back: ").strip().lower()
        if cmd == "b":
            if asked:
                print(f"Radio drill score: {hits}/{asked} ({100.0*hits/asked:.1f}%)")
            return
        if cmd == "r":
            for lbl, cl in zip(_CLAUSE_LABELS, vr_al):
                print(f"  [{lbl}] {' '.join(cl)}")
            continue

        print("\nQ1 (S3 Safety Action): GO or NOT GO?")
        a1 = input("Choice [1=GO / 2=NOT GO]: ").strip()
        if a1 in ("1", "2"):
            ok = (int(a1) - 1) == doc.act_neg
            hits += int(ok)
            asked += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {'NOT GO' if doc.act_neg else 'GO'}")

        cadj = COND_ADJS[doc.cond_adj]
        print(f"\nQ2 (S3 Condition): '{cadj}' or 'NOT {cadj}'?")
        a2 = input(f"Choice [1={cadj} / 2=NOT {cadj}]: ").strip()
        if a2 in ("1", "2"):
            ok = (int(a2) - 1) == doc.cond_neg
            hits += int(ok)
            asked += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {'NOT ' if doc.cond_neg else ''}{cadj}")

        opts = [lm_names[nd.landmark] for nd in doc.nodes]
        random.shuffle(opts)
        true_tgt = lm_names[doc.nodes[doc.tgt_idx].landmark]
        print("\nQ3 (S3 Target): Which landmark?")
        for i, o in enumerate(opts, 1):
            print(f"  [{i}] {o}", end="  ")
        print()
        a3 = input("Choice: ").strip()
        if a3.isdigit() and 1 <= int(a3) <= len(opts):
            ok = opts[int(a3) - 1] == true_tgt
            hits += int(ok)
            asked += 1
            print("  [OK]" if ok else f"  [MISS] Correct: {true_tgt}")

        print("\nDropped syllables highlighted in [brackets]:")
        for lbl, dl_line in zip(_CLAUSE_LABELS, diff_lines):
            print(f"  [{lbl}] {dl_line}")
        print(f"  Tree S3: if {lm_names[doc.nodes[doc.cond_idx].landmark]} {'NOT ' if doc.cond_neg else ''}{cadj} -> {'NOT ' if doc.act_neg else ''}GO {true_tgt}")
        print(f"  Running score: {hits}/{asked}")

# ---------------------------------------------------------------------------
# [6] Grounded Field Drills
# ---------------------------------------------------------------------------
def _alley_explorer(lex: AmbientLexicon):
    aw = generate_alley_world(num_landmarks=8)
    print("\n[AlleyWorld Fog-of-War] w/s/a/d move | q/e turn | n new map | b back")
    while True:
        render_alley_ascii(aw)
        amb_clauses, extras = narrate_alley(lex, aw)
        for tag, al_w, en_g, summary, _ in amb_clauses:
            print(f"\n  [{tag}] {summary}")
            _print_interlinear(al_w, en_g)
        for tag, al_w, en_g, summary in extras:
            print(f"\n  [{tag}] {summary}")
            _print_interlinear(al_w, en_g)

        cmd = input("\nAlley [w/s/a/d/q/e/n/b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "n":
            aw = generate_alley_world(num_landmarks=8)
        elif cmd == "w":
            move_alley_observer(aw, 1, 0)
        elif cmd == "s":
            move_alley_observer(aw, -1, 0)
        elif cmd == "a":
            move_alley_observer(aw, 0, -1)
        elif cmd == "d":
            move_alley_observer(aw, 0, 1)
        elif cmd == "q":
            turn_alley_observer(aw, -1)
        elif cmd == "e":
            turn_alley_observer(aw, 1)

def _alley_scout_quiz(sv: SyntaxVocab):
    print("\n[AlleyWorld Scout Compact v2 Radio Quiz] Decode incoming Scout reports ('b' back).")
    lm_names = AXIS_LOOKUP["landmark"][0]
    pos_names = AXIS_LOOKUP["position"][0]
    while True:
        has_sight = random.random() < 0.78
        lm_i = random.randrange(NUM_LM)
        num_i = random.randrange(NUM_NUM)
        sz_i = random.randrange(NUM_SZ)
        col_i = 0 if random.random() < 0.2 else random.randint(1, NUM_COL - 1)
        vb_i = random.randrange(NUM_VB)
        ar_i = random.randrange(NUM_AR)
        vo_i = random.randrange(2)
        pol_i = random.randrange(2)
        pos_i = random.randrange(NUM_POS)
        dst_i = random.randrange(NUM_DST)
        q_pos_i = random.randrange(NUM_POS)
        q_dst_i = random.randrange(NUM_DST)

        v2, v1, en = format_scout_report_3tier(
            sv, has_sight, [lm_i, num_i, sz_i, col_i, vb_i, ar_i, vo_i, pol_i], pos_i, dst_i, q_pos_i, q_dst_i
        )
        print("\n" + "-" * 78)
        print(f"SCOUT RADIO (Compact v2): >>> {v2} <<<")
        print("-" * 78)
        cmd = input("Enter to quiz, 'g' gloss, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            print(f"  v1: {v1}\n  EN: {en}")
            continue

        a1 = input("Q1: [1] Empty alley / [2] Landmark sighted? ").strip()
        if a1 in ("1", "2"):
            ok = (a1 == "2") == has_sight
            print("  [OK]" if ok else f"  [MISS] Correct: {'Sighting' if has_sight else 'Empty alley'}")

        if has_sight:
            opts = [lm_i] + random.sample([i for i in range(NUM_LM) if i != lm_i], 3)
            random.shuffle(opts)
            print("Q2: Which landmark?")
            for i, oi in enumerate(opts, 1):
                print(f"  [{i}] {lm_names[oi]}", end="  ")
            print()
            a2 = input("Choice [1-4]: ").strip()
            if a2.isdigit() and 1 <= int(a2) <= 4:
                ok = opts[int(a2) - 1] == lm_i
                print("  [OK]" if ok else f"  [MISS] Correct: {lm_names[lm_i]}")

            a3 = input("Q3: Polarity [1=AFF / 2=NEG(NOT)]? ").strip()
            if a3 in ("1", "2"):
                ok = (int(a3) - 1) == pol_i
                print("  [OK]" if ok else f"  [MISS] Correct: {'NEG' if pol_i else 'AFF'}")

            print("Q4: Position?")
            for i, pn in enumerate(pos_names, 1):
                print(f"  [{i}] {pn}", end="  ")
            print()
            a4 = input(f"Choice [1-{len(pos_names)}]: ").strip()
            if a4.isdigit() and 1 <= int(a4) <= len(pos_names):
                ok = int(a4) - 1 == pos_i
                print("  [OK]" if ok else f"  [MISS] Correct: {pos_names[pos_i]}")

        print(f"  Simple v1: {v1}")
        print(f"  English:   {en}")

def _menu_field_drills(lex: AmbientLexicon, sv: SyntaxVocab):
    while True:
        print("\n" + "=" * 78)
        print("[6] GROUNDED FIELD DRILLS (AlleyWorld & Tactical Briefing Lab)")
        print("  1 - Tactical Briefing Lab (31-word orders + quiz)")
        print("  2 - AlleyWorld Fog-of-War Explorer (41x21 corridors + memory)")
        print("  3 - AlleyWorld Scout Compact v2 radio quiz")
        print("  b - Back")
        print("=" * 78)
        cmd = input("Choice [1-3 / b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "1":
            run_tactical_briefing_lab()
        elif cmd == "2":
            _alley_explorer(lex)
        elif cmd == "3":
            _alley_scout_quiz(sv)

# ---------------------------------------------------------------------------
# [7] Neologisms & Fast-Mapping Lab
# ---------------------------------------------------------------------------
def _print_neologisms(entries: List[NeologismEntry]):
    print("\n" + "=" * 78)
    print(f"NEOLOGISMS (agent_wiki/neologisms.json | total={len(entries)})")
    print("=" * 78)
    if not entries:
        print("  (empty)")
        return
    for i, e in enumerate(entries, 1):
        cls_tag = f" | {e.sem_class}" if e.sem_class else ""
        print(f"  [{i:2d}] '{e.word}' ({'-'.join(e.syls)}) [{e.status.upper()} | {e.source}{cls_tag}] -> {e.gloss}")
        print(f"       v2: {e.definition_v2}")
        print(f"       v1: {e.definition_v1}")

def _fastmap_quiz(sv: SyntaxVocab, unseen_pool: List[str], entries: List[NeologismEntry]):
    print("\nFast-mapping word source:")
    print("  [1] Random unseen 3-syllable words")
    print("  [2] 1-syllable minimal pairs (hard!)")
    print("  [3] Include a saved neologism from neologisms.json")
    pick = input("Choice [1-3, Enter=2]: ").strip()
    pool_set = set(unseen_pool)

    while True:
        custom_words: List[str] | None = None
        minimal_pair = pick in ("", "2")
        if pick == "3" and entries:
            neo = random.choice(entries)
            custom_words = [neo.word] + random.sample([w for w in unseen_pool if w != neo.word], 2)
            random.shuffle(custom_words)
            minimal_pair = False

        doc = sample_coinage_doc(unseen_pool, pool_set, minimal_pair=minimal_pair, custom_words=custom_words)
        print("\n" + "-" * 78)
        for k, nd in enumerate(doc.defs):
            v2, _, _ = format_def_3tier(sv, nd)
            print(f"  [S{k+1}] {' '.join(v2)}")
        rv2, _, _ = format_ref_3tier(sv, doc)
        print(f"  [S4] >>> {' '.join(rv2)} <<<")
        print("-" * 78)

        cmd = input("Enter to quiz, 'g' 3-tier gloss, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            for k, nd in enumerate(doc.defs):
                v2, v1, en = format_def_3tier(sv, nd)
                print(f"  [S{k+1}] v2: {' '.join(v2)} | v1: {' '.join(v1)} | {en}")
            rv2, rv1, ren = format_ref_3tier(sv, doc)
            print(f"  [S4] v2: {' '.join(rv2)} | v1: {' '.join(rv1)} | {ren}")
            continue

        a1 = input("Q1: Which definition [1 / 2 / 3] does S4 refer to? ").strip()
        if a1 in ("1", "2", "3"):
            ok = int(a1) - 1 == doc.ref_idx
            print("  [OK]" if ok else f"  [MISS] Correct: S{doc.ref_idx+1} ('{doc.defs[doc.ref_idx].word}')")

        print("Q2: Command/statement type?")
        for i, ct in enumerate(CMD_TYPES, 1):
            print(f"  [{i}] {ct}", end="  ")
        print()
        a2 = input("Choice [1-3]: ").strip()
        if a2 in ("1", "2", "3"):
            ok = int(a2) - 1 == doc.cmd_type
            print("  [OK]" if ok else f"  [MISS] Correct: {CMD_TYPES[doc.cmd_type]}")

        ref_nd = doc.defs[doc.ref_idx]
        true_pos = DEF_POS_WORDS[ref_nd.position]
        print("Q3: Position of the referenced neologism?")
        for i, pw in enumerate(DEF_POS_WORDS, 1):
            print(f"  [{i}] {pw}", end="  ")
        print()
        a3 = input("Choice [1-4]: ").strip()
        if a3 in ("1", "2", "3", "4"):
            ok = DEF_POS_WORDS[int(a3) - 1] == true_pos
            print("  [OK]" if ok else f"  [MISS] Correct: {true_pos}")

        print("\n3-tier reveal:")
        for k, nd in enumerate(doc.defs):
            _, v1, en = format_def_3tier(sv, nd)
            mark = " <-- REF" if k == doc.ref_idx else ""
            print(f"  [S{k+1}] {en} (v1: {' '.join(v1)}){mark}")
        _, rv1, ren = format_ref_3tier(sv, doc)
        print(f"  [S4] {ren} (v1: {' '.join(rv1)})")

def _menu_neologisms(sv: SyntaxVocab, coin_cfg: CoinageConfig):
    entries = load_neologisms(coin_cfg.neo_json)
    _, unseen_pool, reserved = build_free_3syl_pools(coin_cfg.seed, coin_cfg.train_pool_size)
    while True:
        print("\n" + "=" * 78)
        print(f"[7] NEOLOGISMS & FAST-MAPPING LAB (saved: {len(entries)})")
        print("  1 - List agent_wiki/neologisms.json")
        print("  2 - Agent coins a fresh collision-free word (smart phonosemantic)")
        print("  3 - Human coins a custom word (validated, locked)")
        print("  4 - Toggle lock status (candidate <-> locked) or delete entry")
        print("  5 - Fast-mapping comprehension quiz (ostensive S1-S3 + S4)")
        print("  b - Back")
        print("=" * 78)
        cmd = input("Choice [1-5 / b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "1":
            _print_neologisms(entries)
        elif cmd == "2":
            lex_entries = load_lexicon_2k(Lexicon2KConfig())
            coin_concept_smart_interactive(lex_entries, entries, reserved, coin_cfg.neo_json)
        elif cmd == "3":
            forbidden = reserved | {e.word for e in entries}
            raw_w = input("New AlphaLang word (2-4 syllables, NO 'u'): ").strip().lower()
            ok, msg, syls = validate_neologism_word(raw_w, forbidden)
            if not ok:
                print(f"  [REJECTED] {msg}")
                continue
            gloss = input("English meaning: ").strip() or "custom object"
            pair = [raw_w] + random.sample([w for w in unseen_pool if w != raw_w], 2)
            doc = sample_coinage_doc(unseen_pool, set(unseen_pool), custom_words=pair)
            v2, v1, _ = format_def_3tier(sv, doc.defs[0])
            entries.append(
                NeologismEntry(
                    word=raw_w,
                    syls=syls,
                    gloss=gloss,
                    definition_v2=" ".join(v2),
                    definition_v1=" ".join(v1),
                    source="human",
                    status="locked",
                )
            )
            save_neologisms(entries, coin_cfg.neo_json)
            print(f"  [LOCKED] '{raw_w}' ({'-'.join(syls)}) = '{gloss}'")
        elif cmd == "4":
            _print_neologisms(entries)
            if not entries:
                continue
            idx_s = input("Entry number to edit ('b' cancel): ").strip()
            if not idx_s.isdigit() or not (1 <= int(idx_s) <= len(entries)):
                continue
            idx = int(idx_s) - 1
            act = input("[t]oggle lock / [d]elete: ").strip().lower()
            if act == "t":
                entries[idx].status = "candidate" if entries[idx].status == "locked" else "locked"
                save_neologisms(entries, coin_cfg.neo_json)
                print(f"  Updated '{entries[idx].word}' -> {entries[idx].status}")
            elif act == "d":
                removed = entries.pop(idx)
                save_neologisms(entries, coin_cfg.neo_json)
                print(f"  Deleted '{removed.word}'.")
        elif cmd == "5":
            _fastmap_quiz(sv, unseen_pool, entries)

# ---------------------------------------------------------------------------
# [8] Unified Progress Dashboard
# ---------------------------------------------------------------------------
def _summary_line(label: str, mastered: int, total: int, prog: TrainerProgress):
    tot_c = sum(s.correct for s in prog.words.values())
    tot_w = sum(s.wrong for s in prog.words.values())
    acc = 100.0 * tot_c / max(1, tot_c + tot_w)
    bar_len = int(round((mastered / max(1, total)) * 16))
    bar = "#" * bar_len + "." * (16 - bar_len)
    print(
        f"  {label:14s} [{bar}] {mastered:4d}/{total:<4d} mastered (Box>={min(3, MAX_BOX)}) | "
        f"rev={prog.total_reviews:4d} acc={acc:5.1f}% streak={prog.streak} (best {prog.best_streak})"
    )

def _menu_unified_stats(
    items_2k: List[Trainer2KItem],
    prog_2k: TrainerProgress,
    items_amb: List[AmbientTrainerItem],
    prog_amb: TrainerProgress,
    prog_44: TrainerProgress,
    coin_cfg: CoinageConfig,
):
    m_2k = sum(1 for it in items_2k if prog_2k.ensure_entry(it.wiki_entry).box >= 3)
    m_amb = sum(1 for it in items_amb if prog_amb.ensure_entry(it.wiki_entry).box >= 3)
    wiki_44 = load_wiki(DEFAULT_WIKI_DIR) if wiki_exists(DEFAULT_WIKI_DIR) else None
    neos = load_neologisms(coin_cfg.neo_json)
    locked_neo = sum(1 for e in neos if e.status == "locked")

    print("\n" + "=" * 78)
    print("UNIFIED ALPHALANGUAGE PROGRESS DASHBOARD")
    print("=" * 78)
    _summary_line(f"2K + {len(GRAMMAR_MARKERS)} u-mk", m_2k, len(items_2k), prog_2k)
    _summary_line(f"Ambient ({len(items_amb)})", m_amb, len(items_amb), prog_amb)
    if wiki_44 is not None:
        assigned_44 = [e for e in wiki_44.entries if e.word]
        m_44 = sum(1 for e in assigned_44 if prog_44.ensure_entry(e).box >= 3)
        _summary_line("Station (44)", m_44, len(assigned_44), prog_44)
    print(
        f"  {'Neologisms':14s} total={len(neos)} (locked={locked_neo}, candidate={len(neos)-locked_neo})"
    )
    print("\nDetailed view: [1] 2K tiers  [2] Ambient axes  [3] Station 44  [b] Back")
    cmd = input("Choice: ").strip().lower()
    if cmd == "1":
        show_stats_2k(items_2k, prog_2k)
    elif cmd == "2":
        show_stats_amb(items_amb, prog_amb)
    elif cmd == "3" and wiki_44 is not None:
        show_stats_44(wiki_44, prog_44)

# ---------------------------------------------------------------------------
# [0] Cheat Sheets & Unified Lookup
# ---------------------------------------------------------------------------
def _show_dialect_card():
    print("\n" + "=" * 78)
    print("ALPHALANGUAGE 5-TIER ARCHITECTURE CARD")
    print("=" * 78)
    print("  7-Consonant Grammar Matrix (28/28 u+CV + u + 4 u+V prefixes):")
    print("    uk- PAST/PRES/FUT/PROG  | um- PERF/COND/SOME/NONE | ul- SG/DU/PL/ALL")
    print("    ut- 1:1/1:N/N:1/N:M     | us- DECL/Q/IMP/PASS     | ur- VERB/NOM/ADJ/ADV")
    print("    un- AGT/PAT/CAUS/TGT    | u+V ua=AFF ue=EFF ui=CLASS uo=ACT | u=NEG")
    print("  Simple v1   : Analytic baseline (SVO, explicit markers)")
    print("  Compact v2  : SOV + role prefixes (uni/ue/uno) + agglutinative suffixes + zero-marking")
    print(f"  Compact-R   : Radio on v2 — no zero-marking, {RADIO_AFF}/{RADIO_NEG}, {RADIO_ACT}/{RADIO_PASS},")
    print(f"                ui<cls> class concord, '{RADIO_RB}' readback for S2 & S3")
    print("  Simple-R    : Radio on v1 — same heavy-noise redundancy on analytic word order")
    print("  English/AST : Lossless 100.00% round-trip across all dialects")

def _unified_lookup(
    entries: List[Lex2KEntry],
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
    coin_cfg: CoinageConfig,
):
    eng_to_entry = {e.english: e for e in entries}
    neos = {e.word: e for e in load_neologisms(coin_cfg.neo_json)}
    q = input("\nSearch English, AlphaLang, prefixed/suffixed word, u-marker, or neologism: ").strip().lower()
    if not q:
        return
    found = False
    if q in eng_to_entry:
        e = eng_to_entry[q]
        print(
            f"  [2K EN] '{e.english}' = '{e.word}' ({'-'.join(e.syls)}) | "
            f"#{e.rank} | {e.pos} | {e.cefr} | also: {e.other_pos or '-'}"
        )
        found = True
    if q in al_to_entry:
        e = al_to_entry[q]
        print(f"  [2K AL] '{e.word}' ({'-'.join(e.syls)}) = '{e.english}' | #{e.rank} | {e.pos}")
        found = True
    if q.upper() in GRAMMAR_MARKERS:
        mk, grp, desc = GRAMMAR_MARKERS[q.upper()]
        print(f"  [MARKER] {q.upper()} = '{mk}' [{grp}] {desc}")
        found = True
    elif q.upper() in PREFIX_MARKERS:
        print(f"  [PREFIX] {q.upper()} = '{PREFIX_MARKERS[q.upper()]}'")
        found = True
    if q in marker_to_info:
        k, desc = marker_to_info[q]
        print(f"  [MARKER] '{q}' = {k} ({desc})")
        found = True
    if q in neos:
        ne = neos[q]
        print(f"  [NEOLOGISM] '{ne.word}' [{ne.status}/{ne.source}] = {ne.gloss}")
        found = True
    if not found:
        if not _describe_word_breakdown(q, al_to_entry, marker_to_info):
            print("  Not found.")

def _menu_reference(
    entries: List[Lex2KEntry],
    lex: AmbientLexicon,
    al_to_entry: Dict[str, Lex2KEntry],
    marker_to_info: Dict[str, Tuple[str, str]],
    coin_cfg: CoinageConfig,
):
    while True:
        print("\n" + "=" * 78)
        print("[0] CHEAT SHEETS & UNIFIED LOOKUP")
        print(f"  1 - 33 syllables, {len(GRAMMAR_MARKERS)} u-markers & 32 1-syllable roots")
        print("  2 - Ambient 97 roots / 14 axes cheat sheet")
        print("  3 - Unified lookup (EN / AL / prefixed-suffixed word / marker / neologism)")
        print("  4 - 5-tier dialect architecture card (v1 / v2 / Compact-R / Simple-R / EN)")
        print("  5 - Phonosemantic prefix table (all 32 content syllables)")
        print("  b - Back")
        print("=" * 78)
        cmd = input("Choice [1-5 / b]: ").strip().lower()
        if cmd == "b":
            return
        elif cmd == "1":
            show_cheatsheet_2k(entries)
        elif cmd == "2":
            show_cheatsheet_amb(lex)
        elif cmd == "3":
            _unified_lookup(entries, al_to_entry, marker_to_info, coin_cfg)
        elif cmd == "4":
            _show_dialect_card()
        elif cmd == "5":
            print_prefix_table()

def run_unified_trainer_mode():
    lex_cfg = Lexicon2KConfig()
    coin_cfg = CoinageConfig()
    entries = load_lexicon_2k(lex_cfg)
    lex = load_ambient_lexicon(lex_cfg)
    sv = load_syntax_vocab(lex_cfg)

    items_2k, by_key_2k = build_items_2k(entries)
    items_amb, by_key_amb, _ = build_items_amb(lex)
    marker_items = _build_marker_item_map(items_2k)
    al_to_entry = {e.word: e for e in entries}
    marker_to_info = {v[0]: (k, v[2]) for k, v in GRAMMAR_MARKERS.items()}

    prog_2k = load_progress(DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
    prog_amb = load_progress(DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
    prog_44 = load_progress(DEFAULT_WIKI_DIR)

    print(
        f"AlphaLanguage Unified Grand Trainer loaded "
        f"({len(entries)} roots | {len(GRAMMAR_MARKERS)} u-markers | "
        f"v1 / Simple-R / Compact-R / Compact v2 / EN)"
    )
    notify_ready(
        "AlphaLanguage - Unified Trainer",
        "Grand Trainer ready for command input.",
    )

    while True:
        print("\n" + "=" * 78)
        print("UNIFIED GRAND TRAINER  (Simple v1 / Simple-R / Compact-R / Compact v2)")
        print("  0 - Cheat sheets, 5-tier architecture card & unified lookup")
        print(f"  1 - Core words & all {len(GRAMMAR_MARKERS)} u-markers (Leitner recognition / recall)")
        print("  2 - Prefix / suffix agglutination & zero-marking lab")
        print("  3 - 5-tier translation lab (EN -> v1/v2/Compact-R & lossless converter)")
        print("  4 - Full recursive passage reading quiz (depth 2-4, S1-S4)")
        print("  5 - Radio static listening drill (Compact-R / Simple-R, 10%..50%)")
        print("  6 - Field drills (Tactical Briefing Lab + AlleyWorld Explorer/Quiz)")
        print("  7 - Neologisms & fast-mapping lab (agent_wiki/neologisms.json)")
        print("  8 - Unified progress dashboard (progress.json / _2k / _ambient / neologisms)")
        print("  q - Save & Quit")
        print("=" * 78)

        cmd = input("\nSelect module [0-8 / q]: ").strip().lower()
        if cmd == "q":
            save_progress(prog_2k, DEFAULT_WIKI_DIR, PROGRESS_2K_FILE)
            save_progress(prog_amb, DEFAULT_WIKI_DIR, PROGRESS_AMB_FILE)
            print("Saved progress_2k.json & progress_ambient.json. See you next session!")
            break
        elif cmd == "0":
            _menu_reference(entries, lex, al_to_entry, marker_to_info, coin_cfg)
        elif cmd == "1":
            _menu_words_and_markers(items_2k, by_key_2k, prog_2k, items_amb, by_key_amb, prog_amb)
        elif cmd == "2":
            _menu_agglutination(sv, al_to_entry, marker_to_info, marker_items, prog_2k)
        elif cmd == "3":
            _menu_4tier_translation(entries, sv, al_to_entry, marker_to_info, coin_cfg)
        elif cmd == "4":
            _quiz_recursive_passages(sv)
        elif cmd == "5":
            _radio_listening_drill(sv)
        elif cmd == "6":
            _menu_field_drills(lex, sv)
        elif cmd == "7":
            _menu_neologisms(sv, coin_cfg)
        elif cmd == "8":
            _menu_unified_stats(items_2k, prog_2k, items_amb, prog_amb, prog_44, coin_cfg)
