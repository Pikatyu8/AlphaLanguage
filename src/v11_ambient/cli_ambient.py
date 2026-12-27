import os
import random
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import AmbientConfig
from src.v9_lexicon2k.grammar import GRAMMAR_MARKERS, encode_phrase_syllables
from src.v11_ambient.ambient_net import (
    AmbientListener,
    evaluate_ambient_listener,
    load_ambient_ckpt,
    train_ambient_listener,
)
from src.v11_ambient.ambient_vocab import (
    HEAD_DIMS,
    HEAD_NAMES,
    LEXICAL_AXES,
    AmbientLexicon,
    axis_value_label,
    compose_ambient_sentence,
    generate_ambient_dataset,
    load_ambient_lexicon,
    sample_random_scene,
)

def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 8):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("  AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("  EN: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))

def _print_per_axis(per_axis: Dict[str, tuple[float, float, float]]):
    print("\n" + "=" * 68)
    print(f"{'Axis':<14} | {'Acc':<7} | {'MacroF1':<7} | {'MCC':<7} | {'Classes'}")
    print("-" * 68)
    for name in HEAD_NAMES:
        acc, f1, mcc = per_axis[name]
        print(f"{name:<14} | {acc*100:6.1f}% | {f1:7.3f} | {mcc:7.3f} | {HEAD_DIMS[name]}")

def _print_ambient_lexicon(lex: AmbientLexicon):
    print("\n" + "=" * 78)
    print("AMBIENT DESCRIPTION LEXICON (Strictly disjoint roots + ALL 23 u-markers)")
    print("=" * 78)
    print(f"\n[Grammar u-markers used ({len(GRAMMAR_MARKERS)})]")
    for k, (m, grp, desc) in GRAMMAR_MARKERS.items():
        print(f"  {m:4s} = {k:8s} [{grp:8s}] {desc}")
    for axis, words, omit, adj_set in LEXICAL_AXES:
        tag = " (optional)" if omit else ""
        print(f"\n[{axis}{tag}]")
        adj_m = GRAMMAR_MARKERS["ADJ"][0]
        items = [
            f"{w}={' '.join([lex.word_for(w), adj_m]) if w in adj_set else lex.word_for(w)}"
            for w in words
        ]
        for i in range(0, len(items), 4):
            print("  " + " | ".join(f"{it:<18s}" for it in items[i : i + 4]))

@torch.no_grad()
def _decode_scene(
    model: AmbientListener, al_words: List[str], cfg: AmbientConfig, device: torch.device
) -> Dict[str, int]:
    model.eval()
    ids = torch.tensor(
        [encode_phrase_syllables(al_words, cfg.max_seq_len)], dtype=torch.long, device=device
    )
    out = model(ids)
    return {name: int(lg[0].argmax(dim=-1).item()) for name, lg in out.items()}

@torch.no_grad()
def _show_samples(
    lex: AmbientLexicon,
    model: AmbientListener,
    cfg: AmbientConfig,
    device: torch.device,
    count: int = 5,
):
    total_h = len(HEAD_NAMES)
    print("\n" + "=" * 78)
    print(f"SAMPLE AMBIENT DESCRIPTIONS ({count} random scenes + live listener check)")
    print("=" * 78)
    for idx in range(1, count + 1):
        sc = sample_random_scene(cfg.omit_prob)
        al_words, en_gloss, summary = compose_ambient_sentence(lex, sc)
        pred = _decode_scene(model, al_words, cfg, device)
        mismatches = [
            f"{k}({axis_value_label(k, sc[k])}->{axis_value_label(k, pred[k])})"
            for k in HEAD_NAMES
            if pred[k] != sc[k]
        ]
        status = f"{total_h}/{total_h} OK" if not mismatches else "DIFF: " + ", ".join(mismatches)
        print(f"\n[{idx}] {summary}")
        _print_interlinear(al_words, en_gloss)
        print(f"  Listener: {status}")

def _scene_builder(
    lex: AmbientLexicon, model: AmbientListener, cfg: AmbientConfig, device: torch.device
):
    print("\n[Scene Builder] Enter index for each axis (Enter = random):")
    sc = sample_random_scene(cfg.omit_prob)
    for name in HEAD_NAMES:
        opts = ", ".join(f"{i}:{axis_value_label(name, i)}" for i in range(HEAD_DIMS[name]))
        print(f"  {name}: {opts}")
        raw = input(f"    {name} [Enter=rand]: ").strip()
        if raw.isdigit() and 0 <= int(raw) < HEAD_DIMS[name]:
            sc[name] = int(raw)

    al_words, en_gloss, summary = compose_ambient_sentence(lex, sc)
    pred = _decode_scene(model, al_words, cfg, device)
    hits = sum(1 for k in HEAD_NAMES if pred[k] == sc[k])
    print(f"\nSummary:   {summary}")
    print(f"AlphaLang: >>> {' '.join(al_words)} <<<")
    _print_interlinear(al_words, en_gloss)
    print(f"Listener decoded: {hits}/{len(HEAD_NAMES)} exact axes.")

def _quiz_ambient(lex: AmbientLexicon, cfg: AmbientConfig):
    print("\n[Ambient Comprehension Quiz] Answer 3 axes per scene ('b' to return).")
    while True:
        sc = sample_random_scene(cfg.omit_prob)
        al_words, en_gloss, summary = compose_ambient_sentence(lex, sc)
        print("\n" + "-" * 78)
        print(f"SCENE: >>> {' '.join(al_words)} <<<")
        print("-" * 78)
        cmd = input("Press Enter to answer, 'g' for gloss, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            _print_interlinear(al_words, en_gloss)
            print(f"  {summary}")
            continue

        quiz_axes = random.sample(
            [
                "mood", "weather", "temperature", "light", "landmark",
                "novelty", "arity", "voice", "position", "distance", "size", "perspective",
            ],
            3,
        )
        for ax in quiz_axes:
            opts = [f"{i}:{axis_value_label(ax, i)}" for i in range(HEAD_DIMS[ax])]
            print(f"\n  {ax}: " + "  ".join(opts))
            raw = input("  Index: ").strip()
            if raw.isdigit() and 0 <= int(raw) < HEAD_DIMS[ax]:
                ok = int(raw) == sc[ax]
                print(
                    f"    [OK] {axis_value_label(ax, sc[ax])}"
                    if ok
                    else f"    [MISS] Correct: {axis_value_label(ax, sc[ax])}"
                )
        print("\nInterlinear gloss:")
        _print_interlinear(al_words, en_gloss)
        print(f"  {summary}")

def run_ambient_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = AmbientConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    lex = load_ambient_lexicon()
    root_cnt = sum(len(w) for _, w, _, _ in LEXICAL_AXES)
    total_h = len(HEAD_NAMES)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Ambient Descriptions on {device} ({gpu_name})")
    print(
        f"Loaded {root_cnt} disjoint roots across {len(LEXICAL_AXES)} lexical axes "
        f"(+ all {len(GRAMMAR_MARKERS)} u-markers, {total_h} heads)."
    )

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        model = load_ambient_ckpt(cfg, device, cfg.ckpt_path)
        x_ev, y_ev = generate_ambient_dataset(lex, cfg.eval_scenes, cfg)
        st, per_axis = evaluate_ambient_listener(model, x_ev, y_ev, device)
        print(
            f"\nEVAL ({cfg.eval_scenes} unseen scenes): Exact{total_h}={st['exact_acc']*100:.1f}% | "
            f"MeanAcc={st['mean_acc']*100:.1f}% | MinAcc={st['min_acc']*100:.1f}% | "
            f"MeanF1={st['mean_f1']:.3f} | MeanMCC={st['mean_mcc']:.3f}"
        )
    else:
        model, per_axis = train_ambient_listener(lex, cfg, device)

    _print_per_axis(per_axis)
    _show_samples(lex, model, cfg, device, count=5)

    print("\n" + "=" * 78)
    print("AMBIENT DESCRIPTIONS INSPECTOR")
    print("1 - Generate 5 fresh scenes + interlinear gloss + listener check")
    print("2 - Scene builder (choose axes -> AlphaLang + round-trip check)")
    print("3 - Comprehension quiz (3 random axes per scene)")
    print(f"4 - Print full ambient lexicon ({root_cnt} roots + {len(GRAMMAR_MARKERS)} u-markers)")
    print("5 - Stress test listener on 1,000 unseen random scenes")
    print("q - Quit")
    print("=" * 78)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Ambient Ready",
            "Ambient Descriptions ready for command input.",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1-5 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _show_samples(lex, model, cfg, device, count=5)
        elif cmd == "2":
            _scene_builder(lex, model, cfg, device)
        elif cmd == "3":
            _quiz_ambient(lex, cfg)
        elif cmd == "4":
            _print_ambient_lexicon(lex)
        elif cmd == "5":
            xs, ys = generate_ambient_dataset(lex, 1000, cfg)
            st, pa = evaluate_ambient_listener(model, xs, ys, device)
            print(
                f"\nSTRESS TEST (1,000 unseen): Exact{total_h}={st['exact_acc']*100:.1f}% | "
                f"MeanAcc={st['mean_acc']*100:.1f}% | MinAcc={st['min_acc']*100:.1f}% | "
                f"MeanF1={st['mean_f1']:.3f} | MeanMCC={st['mean_mcc']:.3f}"
            )
            _print_per_axis(pa)