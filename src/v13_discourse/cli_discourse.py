import os
import random
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import AmbientConfig, DiscourseConfig
from src.v11_ambient.ambient_net import load_ambient_ckpt
from src.v11_ambient.ambient_vocab import (
    HEAD_NAMES,
    AmbientLexicon,
    axis_value_label,
    load_ambient_lexicon,
)
from src.v12_ambient_world.cli_world import render_world_ascii
from src.v12_ambient_world.world_gen import generate_world, narrate_world
from src.v13_discourse.discourse_net import (
    DiscourseListener,
    diagnose_ellipsis_failure,
    encode_discourse,
    evaluate_discourse,
    generate_discourse_dataset,
    load_discourse_ckpt,
    train_discourse_listener,
)

def _print_eval_table(title: str, res: Dict[str, Dict[str, float]]):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(f"{'Clause':<10} | {'Exact22':<8} | {'MeanAcc':<7} | {'MinAcc':<7} | {'MeanF1':<7} | {'MeanMCC':<7} | {'N'}")
    print("-" * 78)
    for name in ("S1_Full", "S2_Ellip", "S3_Ellip", "S_Pro_ko"):
        if name not in res:
            continue
        r = res[name]
        extra = f" (coref={r['coref_exact']*100:.1f}%)" if name == "S_Pro_ko" else ""
        print(
            f"{name:<10} | {r['exact']*100:6.1f}%  | {r['mean_acc']*100:6.1f}% | "
            f"{r['min_acc']*100:6.1f}% | {r['mean_f1']:7.3f} | {r['mean_mcc']:7.3f} | "
            f"{int(r['n'])}{extra}"
        )

@torch.no_grad()
def _inspect_random_world(
    lex: AmbientLexicon,
    model: DiscourseListener,
    cfg: DiscourseConfig,
    device: torch.device,
):
    model.eval()
    n_lm = random.choice([2, 3])
    world = generate_world(n_lm)
    render_world_ascii(world)
    clauses = narrate_world(lex, world)
    al_list = [c[1] for c in clauses]
    ids, sp = encode_discourse(al_list, cfg.max_seq_len)

    if n_lm == 3:
        sep4 = [sp[0], sp[1], sp[2], sp[3]]
        slot_map = [0, 1, 2, 3]
    else:
        sep4 = [sp[0], sp[1], 0, sp[2]]
        slot_map = [0, 1, 3]

    bx = torch.tensor([ids], dtype=torch.long, device=device)
    bsep = torch.tensor([sep4], dtype=torch.long, device=device)
    out = model(bx, bsep)

    print(f"\nMulti-sentence decode check ({n_lm} landmarks, ko -> last landmark):")
    for ci, (tag, al_w, _, summary, sc) in enumerate(clauses):
        si = slot_map[ci]
        diffs = []
        for k in HEAD_NAMES:
            pk = int(out[k][0, si].argmax(dim=-1).item())
            if pk != sc[k]:
                diffs.append(f"{k}({axis_value_label(k, sc[k])}->{axis_value_label(k, pk)})")
        total_h = len(HEAD_NAMES)
        status = f"{total_h}/{total_h} OK" if not diffs else "DIFF: " + ", ".join(diffs)
        print(f"\n  [{tag}] {summary}")
        print(f"    AL: {' '.join(al_w)}")
        print(f"    DiscourseListener: {status}")

def run_discourse_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = DiscourseConfig()
    amb_cfg = AmbientConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    lex = load_ambient_lexicon()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Multi-Sentence DiscourseListener on {device} ({gpu_name})")

    amb_model = None
    if os.path.exists(amb_cfg.ckpt_path):
        amb_model = load_ambient_ckpt(amb_cfg, device, amb_cfg.ckpt_path)
        diagnose_ellipsis_failure(lex, amb_model, amb_cfg, device, num_worlds=500)

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        model = load_discourse_ckpt(cfg, device, cfg.ckpt_path)
    else:
        model = train_discourse_listener(lex, cfg, device)

    x_ev, sep_ev, s3_ev, y_ev = generate_discourse_dataset(lex, cfg.eval_docs, cfg, ood=False)
    res_id = evaluate_discourse(model, x_ev, sep_ev, s3_ev, y_ev, device)
    _print_eval_table(f"GROUNDED DISCOURSE EVAL ({cfg.eval_docs} unseen worlds)", res_id)

    x_ood, sep_ood, s3_ood, y_ood = generate_discourse_dataset(lex, cfg.ood_docs, cfg, ood=True)
    res_ood = evaluate_discourse(model, x_ood, sep_ood, s3_ood, y_ood, device)
    _print_eval_table(
        f"OOD PHYSICS-BROKEN STRESS TEST ({cfg.ood_docs} worlds, e.g. hot snow)", res_ood
    )

    _inspect_random_world(lex, model, cfg, device)

    print("\n" + "=" * 78)
    print("DISCOURSE INSPECTOR")
    print("1 - Inspect a fresh random world (map + S1/S2/S3/ko decode check)")
    print("2 - Re-run single-sentence S2 Ellipsis failure audit (bin/alpha_ambient.bin)")
    print("3 - Re-run Grounded + OOD discourse benchmarks")
    print("q - Quit")
    print("=" * 78)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Discourse Ready",
            "DiscourseListener ready for command input.",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _inspect_random_world(lex, model, cfg, device)
        elif cmd == "2":
            if amb_model is not None:
                diagnose_ellipsis_failure(lex, amb_model, amb_cfg, device, num_worlds=500)
            else:
                print(f"'{amb_cfg.ckpt_path}' not found.")
        elif cmd == "3":
            xe, se, h3e, ye = generate_discourse_dataset(lex, cfg.eval_docs, cfg, ood=False)
            _print_eval_table(
                f"GROUNDED DISCOURSE EVAL ({cfg.eval_docs} unseen worlds)",
                evaluate_discourse(model, xe, se, h3e, ye, device),
            )
            xo, so, h3o, yo = generate_discourse_dataset(lex, cfg.ood_docs, cfg, ood=True)
            _print_eval_table(
                f"OOD PHYSICS-BROKEN STRESS TEST ({cfg.ood_docs} worlds)",
                evaluate_discourse(model, xo, so, h3o, yo, device),
            )