import os
import random
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import AmbientConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import encode_phrase_syllables
from src.v11_ambient.ambient_net import AmbientListener, load_ambient_ckpt
from src.v11_ambient.ambient_vocab import (
    HEAD_DIMS,
    HEAD_NAMES,
    AmbientLexicon,
    axis_value_label,
    load_ambient_lexicon,
)
from src.v12_ambient_world.world_gen import (
    DIR_ARROWS,
    DIR_NAMES,
    WorldState,
    compute_landmark_geometry,
    generate_world,
    move_observer,
    narrate_world,
    turn_observer,
)

LANDMARK_HEADS = [
    "landmark", "number", "size", "color", "novelty", "arity",
    "voice", "polarity", "verb", "position", "distance", "perspective",
]

def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 8):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("    AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("    EN: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))

def render_world_ascii(world: WorldState, half: int = 10):
    size = 2 * half + 1
    grid = [["." for _ in range(size)] for _ in range(size)]

    for lm in world.landmarks:
        rx = lm.x - world.obs_x
        ry = lm.y - world.obs_y
        gx = max(0, min(size - 1, rx + half))
        gy = max(0, min(size - 1, ry + half))
        grid[gy][gx] = str(lm.tag)

    grid[half][half] = DIR_ARROWS[world.obs_dir]

    print(
        f"\nObserver at ({world.obs_x:+d}, {world.obs_y:+d}) facing {DIR_NAMES[world.obs_dir]} ({DIR_ARROWS[world.obs_dir]}) | "
        f"{world.time_word}, {world.weather_word}, {world.temp_word}, {world.light_word}"
    )
    for row in grid:
        print("  " + " ".join(row))

    print("Landmarks (relative to observer):")
    for lm in world.landmarks:
        pos_w, dist_w, persp_w, dist = compute_landmark_geometry(world, lm)
        dx = lm.x - world.obs_x
        dy = lm.y - world.obs_y
        col_s = f"{lm.color_word} " if lm.color_word else ""
        print(
            f"  [{lm.tag}] {lm.size_word} {col_s}{lm.kind:8s} "
            f"d=({dx:+3d},{dy:+3d},z={lm.z:+d}) r={dist:4.1f} -> {pos_w}, {dist_w}, view:{persp_w}"
        )

@torch.no_grad()
def _decode_phrase(
    model: AmbientListener, al_words: List[str], cfg: AmbientConfig, device: torch.device
) -> Dict[str, int]:
    model.eval()
    ids = torch.tensor(
        [encode_phrase_syllables(al_words, cfg.max_seq_len)], dtype=torch.long, device=device
    )
    out = model(ids)
    return {name: int(lg[0].argmax(dim=-1).item()) for name, lg in out.items()}

@torch.no_grad()
def run_grounded_benchmark(
    lex: AmbientLexicon,
    model: AmbientListener,
    cfg: AmbientConfig,
    device: torch.device,
    num_worlds: int = 500,
):
    model.eval()
    s1_seqs, s2_seqs = [], []
    s1_gt: Dict[str, List[int]] = {k: [] for k in HEAD_NAMES}
    s2_gt: Dict[str, List[int]] = {k: [] for k in HEAD_NAMES}

    for _ in range(num_worlds):
        w = generate_world()
        clauses = narrate_world(lex, w)
        _, al1, _, _, sc1 = clauses[0]
        _, al2, _, _, sc2 = clauses[1]
        s1_seqs.append(encode_phrase_syllables(al1, cfg.max_seq_len))
        s2_seqs.append(encode_phrase_syllables(al2, cfg.max_seq_len))
        for k in HEAD_NAMES:
            s1_gt[k].append(sc1[k])
            s2_gt[k].append(sc2[k])

    def eval_batch(seqs: List[List[int]], gt: Dict[str, List[int]], heads: List[str]):
        x = torch.tensor(seqs, dtype=torch.long, device=device)
        preds: Dict[str, List[int]] = {k: [] for k in heads}
        for start in range(0, x.size(0), 256):
            out = model(x[start : start + 256])
            for k in heads:
                preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())
        exact = sum(
            1 for i in range(num_worlds) if all(preds[k][i] == gt[k][i] for k in heads)
        ) / num_worlds
        accs = [
            sum(1 for a, b in zip(gt[k], preds[k]) if a == b) / num_worlds for k in heads
        ]
        f1s = [compute_macro_f1(gt[k], preds[k], HEAD_DIMS[k]) for k in heads]
        mccs = [compute_mcc(gt[k], preds[k], HEAD_DIMS[k]) for k in heads]
        return exact, sum(accs) / len(accs), sum(f1s) / len(f1s), sum(mccs) / len(mccs)

    e1, a1, f1_1, m1 = eval_batch(s1_seqs, s1_gt, HEAD_NAMES)
    e2_all, a2_all, _, _ = eval_batch(s2_seqs, s2_gt, HEAD_NAMES)
    e2_lm, a2_lm, f1_2lm, m2_lm = eval_batch(s2_seqs, s2_gt, LANDMARK_HEADS)

    print("\n" + "=" * 78)
    print(f"ZERO-SHOT GROUNDED BENCHMARK ({num_worlds} procedural worlds -> bin/alpha_ambient.bin)")
    print("=" * 78)
    total_h = len(HEAD_NAMES)
    lm_h = len(LANDMARK_HEADS)
    print(
        f"  S1 Full (all {total_h} axes):      Exact={e1*100:5.1f}% | MeanAcc={a1*100:5.1f}% | "
        f"F1={f1_1:.3f} | MCC={m1:.3f}"
    )
    print(
        f"  S2 Ellipsis (all {total_h} axes):  Exact={e2_all*100:5.1f}% | MeanAcc={a2_all*100:5.1f}%  "
        "(expected drop: env header omitted!)"
    )
    print(
        f"  S2 Ellipsis ({lm_h} landmark):  Exact={e2_lm*100:5.1f}% | MeanAcc={a2_lm*100:5.1f}% | "
        f"F1={f1_2lm:.3f} | MCC={m2_lm:.3f}"
    )

def _show_world_narration(
    lex: AmbientLexicon,
    world: WorldState,
    model: AmbientListener | None,
    cfg: AmbientConfig,
    device: torch.device,
):
    render_world_ascii(world)
    print("\nMulti-sentence AlphaLanguage narration:")
    clauses = narrate_world(lex, world)
    for tag, al_w, en_g, summary, sc in clauses:
        print(f"\n  [{tag}] {summary}")
        _print_interlinear(al_w, en_g)
        if model is not None and tag.startswith("Full"):
            pred = _decode_phrase(model, al_w, cfg, device)
            diffs = [
                f"{k}({axis_value_label(k, sc[k])}->{axis_value_label(k, pred[k])})"
                for k in HEAD_NAMES
                if pred[k] != sc[k]
            ]
            total_h = len(HEAD_NAMES)
            print(
                f"    Listener S1: {f'{total_h}/{total_h} OK' if not diffs else 'DIFF: ' + ', '.join(diffs)}"
            )

def run_ambient_world_mode(device: torch.device, ckpt_path: str | None):
    cfg = AmbientConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    lex = load_ambient_lexicon()

    model: AmbientListener | None = None
    if os.path.exists(cfg.ckpt_path):
        model = load_ambient_ckpt(cfg, device, cfg.ckpt_path)
    else:
        print(
            f"[WARN] '{cfg.ckpt_path}' not found — run 'python main.py --mode ambient' "
            "to enable live AmbientListener verification."
        )

    if model is not None:
        run_grounded_benchmark(lex, model, cfg, device, num_worlds=500)

    world = generate_world()
    _show_world_narration(lex, world, model, cfg, device)

    print("\n" + "=" * 78)
    print("AMBIENT WORLD EXPLORER (North-up map: ^/>/v/< observer, 1/2/3 landmarks)")
    print("w/s/a/d - Move Fwd / Back / Strafe Left / Strafe Right")
    print("q/e     - Turn Left / Right")
    print("n       - Generate new procedural world")
    print("t       - Re-run 500-world zero-shot benchmark (S1 Full vs S2 Ellipsis)")
    print("x       - Quit")
    print("=" * 78)

    notify_ready("AlphaLanguage - World Ready", "Ambient World Explorer ready for command input.")

    while True:
        cmd = input("\nCommand [w/s/a/d/q/e/n/t/x]: ").strip().lower()
        if cmd == "x":
            break
        elif cmd == "w":
            move_observer(world, 2, 0)
        elif cmd == "s":
            move_observer(world, -2, 0)
        elif cmd == "a":
            move_observer(world, 0, -2)
        elif cmd == "d":
            move_observer(world, 0, 2)
        elif cmd == "q":
            turn_observer(world, -1)
        elif cmd == "e":
            turn_observer(world, 1)
        elif cmd == "n":
            world = generate_world()
        elif cmd == "t":
            if model is not None:
                run_grounded_benchmark(lex, model, cfg, device, num_worlds=500)
            else:
                print("AmbientListener checkpoint missing.")
            continue
        else:
            continue
        _show_world_narration(lex, world, model, cfg, device)