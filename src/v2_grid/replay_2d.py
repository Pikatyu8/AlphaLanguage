from collections import Counter, defaultdict
from typing import Dict, List

import torch

from src.v2_grid.agents_2d import Receiver2D, Sender2D
from src.core.config import World2DConfig
from src.v2_grid.env_2d import GridWorld2D
from src.core.alarm import notify_ready
from src.core.metrics import mutual_info

ACTION_NAMES = ["Turn Left", "Forward", "Turn Right"]
COLOR_NAMES = ["Red", "Blue", "Green"]
DIR_ARROWS = ["^", ">", "v", "<"]
REL_DIR_NAMES = ["Ahead", "Right", "Behind", "Left"]


def _vec_to_rel_dir(rel_fwd: float, rel_right: float) -> int:
    if abs(rel_fwd) >= abs(rel_right):
        return 0 if rel_fwd >= 0 else 2
    return 1 if rel_right >= 0 else 3


def _format_2d_phrase(toks: List[int], cfg: World2DConfig) -> str:
    return "-".join(cfg.syllables[t] for t in toks)


@torch.no_grad()
def collect_eval_episodes(
    sender: Sender2D,
    receiver: Receiver2D,
    cfg: World2DConfig,
    device: torch.device,
    num_envs: int = 128,
) -> List[Dict]:
    sender.eval()
    receiver.eval()
    env = GridWorld2D(cfg, device, num_envs=num_envs)
    h_r = torch.zeros((num_envs, cfg.hidden_dim), device=device)
    prev_act = torch.full((num_envs,), 3, dtype=torch.long, device=device)

    episodes: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.max_steps * 2):
        if len(finished) >= num_envs:
            break
        sg, sv, rg = env.get_observations()
        toks, _, _, _ = sender(sg, sv, eval_mode=True)
        acts, _, _, h_next = receiver(rg, toks, prev_act, h_r, eval_mode=True)

        # Snapshot world state before step for clean visualization
        walls_cpu = env.walls.cpu().tolist()
        obj_cpu = env.obj_pos.cpu().tolist()
        gcol_cpu = env.goal_color.cpu().tolist()
        apos_cpu = env.agent_pos.cpu().tolist()
        adir_cpu = env.agent_dir.cpu().tolist()
        toks_cpu = toks.cpu().tolist()
        acts_cpu = acts.cpu().tolist()
        sv_cpu = sv.cpu().tolist()

        _, done, info = env.step(acts, (toks != 0).sum(dim=-1), 0.0)
        done_cpu = done.cpu().tolist()
        goal_cpu = info["reached_goal"].cpu().tolist()
        trap_cpu = info["hit_trap"].cpu().tolist()

        for b in range(num_envs):
            episodes[b].append(
                {
                    "walls": walls_cpu[b],
                    "obj_pos": obj_cpu[b],
                    "goal_color": gcol_cpu[b],
                    "agent_pos": apos_cpu[b],
                    "agent_dir": adir_cpu[b],
                    "toks": toks_cpu[b],
                    "act": acts_cpu[b],
                    "rel_dir": _vec_to_rel_dir(sv_cpu[b][0], sv_cpu[b][1]),
                }
            )
            if done_cpu[b]:
                finished.append(
                    {
                        "steps": episodes[b],
                        "success": goal_cpu[b],
                        "trap": trap_cpu[b],
                    }
                )
                episodes[b] = []

        prev_act = torch.where(done, torch.full_like(acts, 3), acts)
        h_r = torch.where(done.unsqueeze(-1), torch.zeros_like(h_next), h_next)

    return finished


def analyze_2d_language(episodes: List[Dict], cfg: World2DConfig):
    all_steps = [st for ep in episodes for st in ep["steps"]]
    n_succ = sum(1 for ep in episodes if ep["success"])
    n_trap = sum(1 for ep in episodes if ep["trap"])
    print("\n" + "=" * 70)
    print(
        f"2D EVALUATION ({len(episodes)} episodes): "
        f"Success={100*n_succ/len(episodes):.1f}% | Trap={100*n_trap/len(episodes):.1f}%"
    )
    print("=" * 70)

    axes = {
        "Action": ([st["act"] for st in all_steps], ACTION_NAMES),
        "GoalDir": ([st["rel_dir"] for st in all_steps], REL_DIR_NAMES),
        "GoalColor": ([st["goal_color"] for st in all_steps], COLOR_NAMES),
    }

    for slot in range(cfg.msg_len):
        toks_slot = [st["toks"][slot] for st in all_steps]
        silent_pct = 100.0 * sum(t == 0 for t in toks_slot) / len(toks_slot)

        # Analyze correlation on spoken tokens (t != 0)
        spoken_idx = [i for i, t in enumerate(toks_slot) if t != 0]
        print(f"\n[Slot {slot + 1}] (silent: {silent_pct:.1f}%)")
        if len(spoken_idx) < 20:
            print("   Mostly silent.")
            continue

        spoken_toks = [toks_slot[i] for i in spoken_idx]
        best_axis = None
        best_mi = -1.0
        best_hx = 1.0
        for name, (vals, _) in axes.items():
            sub_vals = [vals[i] for i in spoken_idx]
            mi, hx = mutual_info(spoken_toks, sub_vals)
            if mi > best_mi:
                best_mi = mi
                best_axis = name
                best_hx = hx

        purity = 100.0 * best_mi / (best_hx + 1e-12)
        vals_full, labels = axes[best_axis]  # type: ignore[index]
        print(f"   Best aligned with '{best_axis}' (MI/H = {purity:.1f}%)")

        tok_map = defaultdict(list)
        for i in spoken_idx:
            tok_map[toks_slot[i]].append(vals_full[i])

        meaning_to_sylls = defaultdict(list)
        for t, vlist in sorted(tok_map.items(), key=lambda item: -len(item[1])):
            if len(vlist) < 15:
                continue
            top_v, top_c = Counter(vlist).most_common(1)[0]
            conf = 100.0 * top_c / len(vlist)
            lbl = labels[top_v]
            meaning_to_sylls[lbl].append(cfg.syllables[t])
            print(
                f"   syllable '{cfg.syllables[t]:2s}' -> {lbl:10s} "
                f"(confidence: {conf:5.1f}%, count={len(vlist)})"
            )

        syn_summary = ", ".join(f"{k}: {len(v)} word(s)" for k, v in meaning_to_sylls.items())
        if syn_summary:
            print(f"   Synonym check -> {syn_summary}")


def render_step_ascii(step: Dict, cfg: World2DConfig, step_idx: int):
    G = len(step["walls"])
    grid_chars = [["." for _ in range(G)] for _ in range(G)]
    for y in range(G):
        for x in range(G):
            if step["walls"][y][x]:
                grid_chars[y][x] = "#"

    c_chars = ["R", "B", "G"]
    for c in range(3):
        oy, ox = step["obj_pos"][c]
        grid_chars[oy][ox] = c_chars[c]

    ay, ax = step["agent_pos"]
    grid_chars[ay][ax] = DIR_ARROWS[step["agent_dir"]]

    phrase = _format_2d_phrase(step["toks"], cfg)
    goal_name = COLOR_NAMES[step["goal_color"]]
    act_name = ACTION_NAMES[step["act"]]
    rel_name = REL_DIR_NAMES[step["rel_dir"]]

    print(
        f"\n--- Step {step_idx} | Goal={goal_name} ({rel_name}) | "
        f"Sender='{phrase}' | Receiver={act_name} ---"
    )
    for row in grid_chars:
        print("  " + " ".join(row))


def replay_session(sender: Sender2D, receiver: Receiver2D, cfg: World2DConfig, device: torch.device):
    episodes = collect_eval_episodes(sender, receiver, cfg, device, num_envs=128)
    analyze_2d_language(episodes, cfg)

    succ_eps = [ep for ep in episodes if ep["success"]]
    fail_eps = [ep for ep in episodes if not ep["success"]]

    print("\n" + "=" * 70)
    print("2D EPISODE INSPECTOR")
    print("1 - Replay a random SUCCESS episode (step-by-step ASCII)")
    print("2 - Replay a random FAIL/TRAP episode (step-by-step ASCII)")
    print("3 - Reprint decoded dictionary")
    print("q - Quit")
    print("=" * 70)

    notify_ready(
        "AlphaLanguage - 2D Ready",
        f"Ready for command input.\nSuccess: {100.0 * len(succ_eps) / max(1, len(episodes)):.1f}%",
    )

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            if not succ_eps:
                print("No successful episodes recorded.")
                continue
            ep = succ_eps[int(torch.randint(0, len(succ_eps), (1,)).item())]
            for i, st in enumerate(ep["steps"]):
                render_step_ascii(st, cfg, i)
            print("\n>>> RESULT: REACHED GOAL! <<<")
        elif cmd == "2":
            if not fail_eps:
                print("No failed episodes recorded!")
                continue
            ep = fail_eps[int(torch.randint(0, len(fail_eps), (1,)).item())]
            for i, st in enumerate(ep["steps"]):
                render_step_ascii(st, cfg, i)
            res = "HIT TRAP!" if ep["trap"] else "TIMEOUT!"
            print(f"\n>>> RESULT: {res} <<<")
        elif cmd == "3":
            analyze_2d_language(episodes, cfg)