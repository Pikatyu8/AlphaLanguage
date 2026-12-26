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
    WATER_KINDS,
    WorldState,
    build_terrain_map,
    compute_landmark_geometry,
    generate_world,
    move_observer,
    narrate_trails,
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


def render_world_ascii(world: WorldState, half_x: int = 20, half_y: int = 10):
    w = 2 * half_x + 1  # 41
    h = 2 * half_y + 1  # 21
    grid = [["." for _ in range(w)] for _ in range(h)]

    # Layer 1: terrain footprints scaled by radius
    tmap = build_terrain_map(world.landmarks)
    for (tx, ty), (glyph, _) in tmap.items():
        gx = tx - world.obs_x + half_x
        gy = ty - world.obs_y + half_y
        if 0 <= gx < w and 0 <= gy < h:
            grid[gy][gx] = glyph

    # Layer 2: grounded trails (+) and water-crossing bridges (#)
    for tr in world.trails:
        for tx, ty in tr.cells:
            gx = tx - world.obs_x + half_x
            gy = ty - world.obs_y + half_y
            if 0 <= gx < w and 0 <= gy < h:
                is_water = (tx, ty) in tmap and tmap[(tx, ty)][1] in WATER_KINDS
                grid[gy][gx] = "#" if is_water else "+"

    # Layer 3: landmark tags (clamped to border edge if outside viewport so nothing vanishes)
    for lm in world.landmarks:
        gx = max(0, min(w - 1, lm.x - world.obs_x + half_x))
        gy = max(0, min(h - 1, lm.y - world.obs_y + half_y))
        grid[gy][gx] = str(lm.tag)

    # Layer 4: observer arrow
    grid[half_y][half_x] = DIR_ARROWS[world.obs_dir]

    inner_w = 2 * w - 1
    top_lbl = "--- N ---"
    bot_lbl = "--- S ---"
    pad_l = (inner_w - len(top_lbl)) // 2
    pad_r = inner_w - len(top_lbl) - pad_l

    print(
        f"\nObserver ({world.obs_x:+d}, {world.obs_y:+d}) facing {DIR_NAMES[world.obs_dir]} "
        f"({DIR_ARROWS[world.obs_dir]}) | {world.time_word}, {world.weather_word}, "
        f"{world.temp_word}, {world.light_word} | {len(world.landmarks)} landmarks, "
        f"{len(world.trails)} trails"
    )
    print("  +" + "-" * pad_l + top_lbl + "-" * pad_r + "+")
    for ry, row in enumerate(grid):
        side_l = "W" if ry == half_y else "|"
        side_r = "E" if ry == half_y else "|"
        print(f"  {side_l}" + " ".join(row) + f"{side_r}")
    print("  +" + "-" * pad_l + bot_lbl + "-" * pad_r + "+")
    print("  Legend: T=forest Y=tree M=mtn n=hill _=valley ~=water :=desert ,=beach o=island")
    print("          ==road #=bridge H=house B=city +=trail 1..8=landmarks ^/>/v/<=you")


def _print_landmark_directory(world: WorldState):
    print("\nLandmarks (relative to observer):")
    for lm in world.landmarks:
        pos_w, dist_w, persp_w, dist = compute_landmark_geometry(world, lm)
        dx = lm.x - world.obs_x
        dy = lm.y - world.obs_y
        col_s = f"{lm.color_word} " if lm.color_word else ""
        nov_s = f"{lm.novelty_word} " if lm.novelty_word else ""
        print(
            f"  [{lm.tag}] {lm.size_word} {col_s}{nov_s}{lm.kind:8s} "
            f"d=({dx:+3d},{dy:+3d},z={lm.z:+d}) r={dist:4.1f} -> {pos_w}, {dist_w}, view:{persp_w}"
        )
    if world.trails:
        print("Trails:")
        for tr in world.trails:
            la, lb = world.landmarks[tr.a_idx], world.landmarks[tr.b_idx]
            br = " [BRIDGE]" if tr.has_bridge else ""
            print(f"  [{la.tag}]{la.kind} <--> [{lb.tag}]{lb.kind} ({len(tr.cells)} cells){br}")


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
        w = generate_world(num_landmarks=3)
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
    show_all: bool = False,
):
    render_world_ascii(world, half_x=20, half_y=10)
    limit = None if show_all else 3
    print(
        f"\nMulti-sentence AlphaLanguage narration "
        f"({'all ' + str(len(world.landmarks)) if show_all else '3 nearest'} landmarks + trails):"
    )
    clauses = narrate_world(lex, world, max_landmarks=limit)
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

    for tag, al_w, en_g, sm, _ in narrate_trails(lex, world, max_trails=2):
        print(f"\n  [{tag}] {sm}")
        _print_interlinear(al_w, en_g)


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

    show_all = False
    world = generate_world(num_landmarks=8)
    _show_world_narration(lex, world, model, cfg, device, show_all=show_all)

    print("\n" + "=" * 78)
    print("AMBIENT WORLD EXPLORER (41x21 North-up map: 8 landmarks + trails/bridges)")
    print("w/s/a/d - Move Fwd / Back / Strafe Left / Strafe Right")
    print("q/e     - Turn Left / Right")
    print("f       - Toggle narration (3 nearest vs ALL 8 landmarks)")
    print("l       - List all 8 landmarks & trails")
    print("n       - Generate new procedural world (8 landmarks)")
    print("t       - Re-run 500-world zero-shot benchmark (S1 Full vs S2 Ellipsis)")
    print("x       - Quit")
    print("=" * 78)

    notify_ready("AlphaLanguage - World Ready", "Ambient World Explorer ready for command input.")

    while True:
        cmd = input("\nCommand [w/s/a/d/q/e/f/l/n/t/x]: ").strip().lower()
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
        elif cmd == "f":
            show_all = not show_all
        elif cmd == "l":
            _print_landmark_directory(world)
            continue
        elif cmd == "n":
            world = generate_world(num_landmarks=8)
        elif cmd == "t":
            if model is not None:
                run_grounded_benchmark(lex, model, cfg, device, num_worlds=500)
            else:
                print("AmbientListener checkpoint missing.")
            continue
        else:
            continue
        _show_world_narration(lex, world, model, cfg, device, show_all=show_all)