import os
import random
from typing import List, Set

import torch

from src.core.alarm import notify_ready
from src.core.config import CoinageConfig
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP
from src.v15_recursive_syntax.syntax_gen import SyntaxVocab, load_syntax_vocab
from src.v18_word_coinage.coinage_net import (
    ALL_HEAD_DIMS,
    CMD_TYPES,
    DEF_POS_WORDS,
    FastMapListener,
    evaluate_def_swap,
    evaluate_fastmap,
    format_def_3tier,
    format_ref_3tier,
    generate_coinage_dataset,
    pack_coinage_docs,
    sample_coinage_doc,
    train_fastmap_listener,
)
from src.v18_word_coinage.neologism_store import (
    NeologismEntry,
    build_free_3syl_pools,
    coin_fresh_word,
    load_neologisms,
    save_neologisms,
    validate_neologism_word,
)


def _print_neologisms(entries: List[NeologismEntry]):
    print("\n" + "=" * 78)
    print(f"COINED NEOLOGISMS (agent_wiki/neologisms.json | total={len(entries)})")
    print("=" * 78)
    if not entries:
        print("  (empty — use command [2] or [3] to coin your first word!)")
        return
    for i, e in enumerate(entries, 1):
        print(f"  [{i:2d}] '{e.word}' ({'-'.join(e.syls)}) [{e.status.upper()} | {e.source}] -> {e.gloss}")
        print(f"       v2: {e.definition_v2}")
        print(f"       v1: {e.definition_v1}")


@torch.no_grad()
def _live_fastmap_demo(
    sv: SyntaxVocab,
    model: FastMapListener,
    pool: List[str],
    cfg: CoinageConfig,
    device: torch.device,
    minimal_pair: bool = False,
    custom_words: List[str] | None = None,
):
    doc = sample_coinage_doc(pool, set(pool), minimal_pair=minimal_pair, custom_words=custom_words)
    x, sp, y = pack_coinage_docs(sv, [doc], cfg.max_seq_len)
    model.eval()
    out = model(x.to(device), sp.to(device))
    preds = {k: int(out[k][0].argmax().item()) for k in ALL_HEAD_DIMS}
    ok_cnt = sum(1 for k in ALL_HEAD_DIMS if preds[k] == int(y[k][0].item()))

    label = "MINIMAL-PAIR" if minimal_pair else ("CUSTOM HUMAN WORD" if custom_words else "UNSEEN HELD-OUT")
    print("\n" + "=" * 78)
    print(f"LIVE ZERO-SHOT FAST-MAPPING DEMO ({label})")
    print("=" * 78)
    for k, nd in enumerate(doc.defs):
        v2, v1, en = format_def_3tier(sv, nd)
        mark = "  <-- REFERENT" if k == doc.ref_idx else ""
        print(f"  [S{k+1}] v2: {' '.join(v2)}{mark}")
        print(f"       v1: {' '.join(v1)}")
        print(f"       EN: {en}")
    rv2, rv1, ren = format_ref_3tier(sv, doc)
    print(f"\n  [S4] v2: {' '.join(rv2)}")
    print(f"       v1: {' '.join(rv1)}")
    print(f"       EN: {ren}")
    print(
        f"\n  FastMapListener: {ok_cnt}/9 OK | Pred ptr=S{preds['ptr_idx']+1} "
        f"(gt S{doc.ref_idx+1}) | cmd={CMD_TYPES[preds['cmd_type']]} "
        f"{'NEG' if preds['cmd_pol'] else 'AFF'}"
    )


def _coin_and_save_agent(
    sv: SyntaxVocab,
    unseen_pool: List[str],
    entries: List[NeologismEntry],
    reserved: Set[str],
    cfg: CoinageConfig,
):
    word, syls = coin_fresh_word(unseen_pool, entries, reserved)
    doc = sample_coinage_doc(unseen_pool, set(unseen_pool), custom_words=[word, unseen_pool[0], unseen_pool[1]])
    nd = doc.defs[0]
    v2, v1, en = format_def_3tier(sv, nd)
    gloss = en.split("= ", 1)[1].rstrip(".")
    entry = NeologismEntry(
        word=word,
        syls=syls,
        gloss=gloss,
        definition_v2=" ".join(v2),
        definition_v1=" ".join(v1),
        source="agent",
        status="candidate",
    )
    entries.append(entry)
    save_neologisms(entries, cfg.neo_json)
    print(f"\n  [AGENT COINED] '{word}' ({'-'.join(syls)}) -> {gloss}")
    print(f"  Saved to '{cfg.neo_json}' (total={len(entries)}).")


def _human_coin_and_test(
    sv: SyntaxVocab,
    model: FastMapListener,
    unseen_pool: List[str],
    entries: List[NeologismEntry],
    reserved: Set[str],
    cfg: CoinageConfig,
    device: torch.device,
):
    forbidden = reserved | {e.word for e in entries}
    raw_w = input("\nEnter your new AlphaLang word (2-4 syllables, NO 'u'): ").strip().lower()
    ok, msg, syls = validate_neologism_word(raw_w, forbidden)
    if not ok:
        print(f"  [REJECTED] {msg}")
        return
    gloss = input("Enter English meaning / concept: ").strip() or "custom object"
    pair_words = [raw_w] + random.sample([w for w in unseen_pool if w != raw_w], 2)
    doc = sample_coinage_doc(unseen_pool, set(unseen_pool), custom_words=pair_words)
    doc.ref_idx = 0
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
    save_neologisms(entries, cfg.neo_json)
    print(f"  [LOCKED] '{raw_w}' ({'-'.join(syls)}) = '{gloss}' -> saved to '{cfg.neo_json}'.")
    _live_fastmap_demo(sv, model, unseen_pool, cfg, device, custom_words=pair_words)


def _run_evals(
    sv: SyntaxVocab,
    model: FastMapListener,
    unseen_pool: List[str],
    cfg: CoinageConfig,
    device: torch.device,
):
    xu, su, yu = generate_coinage_dataset(sv, unseen_pool, cfg.eval_docs, cfg.max_seq_len, minimal_pair_prob=0.0)
    ru = evaluate_fastmap(model, xu, su, yu, device)

    xm, sm, ym = generate_coinage_dataset(sv, unseen_pool, 500, cfg.max_seq_len, minimal_pair_prob=1.0)
    rm = evaluate_fastmap(model, xm, sm, ym, device)

    sw = evaluate_def_swap(model, sv, unseen_pool, cfg, device, num_docs=250)

    print("\n" + "=" * 78)
    print("ZERO-SHOT FAST-MAPPING EVALUATION (100% HELD-OUT UNSEEN NEOLOGISMS)")
    print("=" * 78)
    print(
        f"  Random Unseen (1,000):  Exact9={ru['exact9']*100:5.1f}% | PtrAcc={ru['ptr_acc']*100:5.1f}% | "
        f"PtrMCC={ru['ptr_mcc']:.3f} | MeanF1={ru['mean_f1']:.3f}"
    )
    print(
        f"  1-Syl MinPairs (500):   Exact9={rm['exact9']*100:5.1f}% | PtrAcc={rm['ptr_acc']*100:5.1f}% | "
        f"PtrMCC={rm['ptr_mcc']:.3f} | MeanF1={rm['mean_f1']:.3f}"
    )
    print(f"  Def-Swap S1<->S2 (250): {sw*100:5.1f}%")


def run_coinage_mode(device: torch.device, eval_only: bool, ckpt_path: str | None):
    cfg = CoinageConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    sv = load_syntax_vocab()
    train_pool, unseen_pool, reserved = build_free_3syl_pools(cfg.seed, cfg.train_pool_size)
    entries = load_neologisms(cfg.neo_json)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Dynamic Word Coinage & Fast-Mapping on {device} ({gpu_name})")
    print(
        f"Free 3-syllable slots (collision-free, no 'u'): {len(train_pool) + len(unseen_pool):,} "
        f"(train={len(train_pool):,}, held-out unseen={len(unseen_pool):,})"
    )

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        payload = torch.load(cfg.ckpt_path, map_location=device, weights_only=True)
        model = FastMapListener(cfg).to(device)
        model.load_state_dict(payload["model"])
        print(f"Loaded model binary from '{cfg.ckpt_path}'")
    else:
        model = train_fastmap_listener(sv, train_pool, unseen_pool, cfg, device)

    _run_evals(sv, model, unseen_pool, cfg, device)
    _live_fastmap_demo(sv, model, unseen_pool, cfg, device, minimal_pair=True)

    print("\n" + "=" * 78)
    print("WORD COINAGE & FAST-MAPPING LAB")
    print("1 - Live zero-shot demo on 3 random UNSEEN neologisms")
    print("2 - Agent coins a brand-new word & saves to agent_wiki/neologisms.json")
    print("3 - Human coins a custom word (validated) & tests FastMapListener live")
    print("4 - Re-run Unseen / 1-Syl Minimal-Pair / Def-Swap benchmarks")
    print("5 - Print agent_wiki/neologisms.json")
    print("q - Quit")
    print("=" * 78)

    notify_ready("AlphaLanguage - Word Coinage Ready", "FastMapListener & Coinage Lab ready.")

    while True:
        cmd = input("\nSelect command [1-5 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _live_fastmap_demo(sv, model, unseen_pool, cfg, device, minimal_pair=False)
        elif cmd == "2":
            _coin_and_save_agent(sv, unseen_pool, entries, reserved, cfg)
        elif cmd == "3":
            _human_coin_and_test(sv, model, unseen_pool, entries, reserved, cfg, device)
        elif cmd == "4":
            _run_evals(sv, model, unseen_pool, cfg, device)
        elif cmd == "5":
            _print_neologisms(entries)