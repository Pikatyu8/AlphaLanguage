from collections import Counter, defaultdict
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import TrafficWorldConfig
from src.core.metrics import mutual_info
from src.v3_traffic.agents_traffic import TrafficReceiver, TrafficSender
from src.v3_traffic.env_traffic import TrafficGridWorld

ACTION_NAMES = ["Turn Left", "Forward", "Turn Right", "Wait"]
LIGHT_NAMES = ["Green", "Amber", "Red"]
LIGHT_CHARS = ["G", "A", "R"]
DIR_ARROWS = ["^", ">", "v", "<"]


def _format_s2r(toks: List[int], cfg: TrafficWorldConfig) -> str:
    return "-".join(cfg.syllables_s2r[t] for t in toks)


def _format_r2s(tok: int, cfg: TrafficWorldConfig) -> str:
    return cfg.syllables_r2s[tok]


@torch.no_grad()
def run_solo_light_test(
    receiver: TrafficReceiver, cfg: TrafficWorldConfig, device: torch.device, n: int = 200
):
    receiver.eval()
    env = TrafficGridWorld(cfg, device, num_envs=n)
    env.agent_dir.fill_(0)  # Facing North toward row 3
    env.agent_pos[:, 0] = 4
    env.agent_pos[:, 1] = env.gate_pos[:, 0, 1]

    half = n // 2
    env.gate_phase[:half, 0] = 1     # Green
    env.gate_phase[half:, 0] = 7     # Red

    _, rg, rv = env.get_observations()
    h = torch.zeros((n, cfg.hidden_dim), device=device)
    prev_act = torch.full((n,), 4, dtype=torch.long, device=device)
    silent_s2r = torch.zeros((n, cfg.msg_len_s2r), dtype=torch.long, device=device)

    vis = receiver.encode_vision(rg, rv)
    q_tok, _, _, _ = receiver.query(vis, h, eval_mode=True)
    acts, _, _, _ = receiver.act(vis, silent_s2r, q_tok, prev_act, h, eval_mode=True)

    green_go = 100.0 * (acts[:half] == 1).float().mean().item()
    red_avoid = 100.0 * (acts[half:] != 1).float().mean().item()
    red_wait = 100.0 * (acts[half:] == 3).float().mean().item()
    print(
        f"SOLO LIGHT REFLEX TEST (Sender muted): "
        f"Green->Forward={green_go:.1f}% | Red->SafeAvoid={red_avoid:.1f}% (Wait={red_wait:.1f}%)"
    )


@torch.no_grad()
def collect_traffic_episodes(
    sender: TrafficSender,
    receiver: TrafficReceiver,
    cfg: TrafficWorldConfig,
    device: torch.device,
    num_envs: int = 128,
) -> List[Dict]:
    sender.eval()
    receiver.eval()
    env = TrafficGridWorld(cfg, device, num_envs=num_envs)
    h_r = torch.zeros((num_envs, cfg.hidden_dim), device=device)
    prev_act = torch.full((num_envs,), 4, dtype=torch.long, device=device)

    episodes: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.max_steps * 2):
        if len(finished) >= num_envs:
            break
        sv, rg, rv = env.get_observations()
        vis = receiver.encode_vision(rg, rv)
        tok_r2s, _, _, _ = receiver.query(vis, h_r, eval_mode=True)
        tok_s2r, _, _, _ = sender(sv, tok_r2s, eval_mode=True)
        acts, _, _, h_next = receiver.act(vis, tok_s2r, tok_r2s, prev_act, h_r, eval_mode=True)

        lights, _ = env.phase_to_light(env.gate_phase)
        walls_c = env.walls.cpu().tolist()
        gpos_c = env.gate_pos.cpu().tolist()
        lights_c = lights.cpu().tolist()
        spos_c = env.station_pos.cpu().tolist()
        tgt_c = env.target_station.cpu().tolist()
        apos_c = env.agent_pos.cpu().tolist()
        adir_c = env.agent_dir.cpu().tolist()
        r2s_c = tok_r2s.cpu().tolist()
        s2r_c = tok_s2r.cpu().tolist()
        acts_c = acts.cpu().tolist()

        _, done, info = env.step(acts, torch.zeros((num_envs,), device=device), 0.0)
        done_c = done.cpu().tolist()
        goal_c = info["reached_goal"].cpu().tolist()
        red_c = info["hit_red"].cpu().tolist()
        wrong_c = info["hit_wrong"].cpu().tolist()

        for b in range(num_envs):
            near_gate = any(
                abs(apos_c[b][0] - gpos_c[b][gi][0]) + abs(apos_c[b][1] - gpos_c[b][gi][1]) <= 1
                for gi in range(2)
            )
            episodes[b].append(
                {
                    "walls": walls_c[b],
                    "gate_pos": gpos_c[b],
                    "lights": lights_c[b],
                    "station_pos": spos_c[b],
                    "target": tgt_c[b],
                    "agent_pos": apos_c[b],
                    "agent_dir": adir_c[b],
                    "r2s": r2s_c[b],
                    "s2r": s2r_c[b],
                    "act": acts_c[b],
                    "near_gate": 1 if near_gate else 0,
                }
            )
            if done_c[b]:
                finished.append(
                    {
                        "steps": episodes[b],
                        "success": goal_c[b],
                        "hit_red": red_c[b],
                        "hit_wrong": wrong_c[b],
                    }
                )
                episodes[b] = []

        prev_act = torch.where(done, torch.full_like(acts, 4), acts)
        h_r = torch.where(done.unsqueeze(-1), torch.zeros_like(h_next), h_next)

    return finished


def analyze_traffic_language(
    episodes: List[Dict],
    receiver: TrafficReceiver,
    cfg: TrafficWorldConfig,
    device: torch.device,
):
    all_steps = [st for ep in episodes for st in ep["steps"]]
    n_eps = len(episodes)
    n_succ = sum(1 for ep in episodes if ep["success"])
    n_red = sum(1 for ep in episodes if ep["hit_red"])
    n_wrong = sum(1 for ep in episodes if ep["hit_wrong"])

    print("\n" + "=" * 78)
    print(
        f"TRAFFIC EVALUATION ({n_eps} episodes): Success={100*n_succ/n_eps:.1f}% | "
        f"RedHit={100*n_red/n_eps:.1f}% | WrongStation={100*n_wrong/n_eps:.1f}%"
    )
    run_solo_light_test(receiver, cfg, device)
    print("=" * 78)

    s_axes = {
        "TargetStation": ([st["target"] for st in all_steps], ["Station 1", "Station 2"]),
        "Gate1Light": ([st["lights"][0] for st in all_steps], ["G1:Green", "G1:Amber", "G1:Red"]),
        "Gate2Light": ([st["lights"][1] for st in all_steps], ["G2:Green", "G2:Amber", "G2:Red"]),
    }

    print("\n--- SENDER -> RECEIVER (Dispatch Protocol) ---")
    for slot in range(cfg.msg_len_s2r):
        toks_slot = [st["s2r"][slot] for st in all_steps]
        silent_pct = 100.0 * sum(t == 0 for t in toks_slot) / len(toks_slot)
        spoken_idx = [i for i, t in enumerate(toks_slot) if t != 0]
        print(f"\n[Sender Slot {slot + 1}] (silent: {silent_pct:.1f}%)")
        if len(spoken_idx) < 20:
            print("   Mostly silent.")
            continue

        spoken_toks = [toks_slot[i] for i in spoken_idx]
        best_axis = "TargetStation"
        best_mi = -1.0
        best_hx = 1.0
        for name, (vals, _) in s_axes.items():
            sub_vals = [vals[i] for i in spoken_idx]
            mi, hx = mutual_info(spoken_toks, sub_vals)
            if mi > best_mi:
                best_mi = mi
                best_axis = name
                best_hx = hx

        purity = 100.0 * best_mi / (best_hx + 1e-12)
        vals_full, labels = s_axes[best_axis]
        print(f"   Best aligned with '{best_axis}' (MI/H = {purity:.1f}%)")

        tok_map = defaultdict(list)
        for i in spoken_idx:
            tok_map[toks_slot[i]].append(vals_full[i])

        for t, vlist in sorted(tok_map.items(), key=lambda item: -len(item[1])):
            if len(vlist) < 15:
                continue
            top_v, top_c = Counter(vlist).most_common(1)[0]
            print(
                f"   syllable '{cfg.syllables_s2r[t]:2s}' -> {labels[top_v]:10s} "
                f"(confidence: {100.0*top_c/len(vlist):5.1f}%, count={len(vlist)})"
            )

    r_axes = {
        "NearGate": ([st["near_gate"] for st in all_steps], ["Far", "NearGate"]),
        "Action": ([st["act"] for st in all_steps], ACTION_NAMES),
    }
    print("\n--- RECEIVER -> SENDER (Field Query) ---")
    toks_r = [st["r2s"] for st in all_steps]
    silent_r = 100.0 * sum(t == 0 for t in toks_r) / len(toks_r)
    spoken_r = [i for i, t in enumerate(toks_r) if t != 0]
    print(f"[Receiver Query] (silent: {silent_r:.1f}%)")
    if len(spoken_r) >= 20:
        sp_toks = [toks_r[i] for i in spoken_r]
        best_r_axis = "NearGate"
        best_mi = -1.0
        best_hx = 1.0
        for name, (vals, _) in r_axes.items():
            mi, hx = mutual_info(sp_toks, [vals[i] for i in spoken_r])
            if mi > best_mi:
                best_mi = mi
                best_r_axis = name
                best_hx = hx
        vals_full, labels = r_axes[best_r_axis]
        print(f"   Best aligned with '{best_r_axis}' (MI/H = {100.0*best_mi/(best_hx+1e-12):.1f}%)")
        tok_map = defaultdict(list)
        for i in spoken_r:
            tok_map[toks_r[i]].append(vals_full[i])
        for t, vlist in sorted(tok_map.items(), key=lambda item: -len(item[1])):
            if len(vlist) < 15:
                continue
            top_v, top_c = Counter(vlist).most_common(1)[0]
            print(
                f"   syllable '{cfg.syllables_r2s[t]:2s}' -> {labels[top_v]:10s} "
                f"(confidence: {100.0*top_c/len(vlist):5.1f}%, count={len(vlist)})"
            )


def render_traffic_step(st: Dict, cfg: TrafficWorldConfig, step_idx: int):
    G = len(st["walls"])
    grid = [["." for _ in range(G)] for _ in range(G)]
    for y in range(G):
        for x in range(G):
            if st["walls"][y][x]:
                grid[y][x] = "#"

    for si in range(2):
        sy, sx = st["station_pos"][si]
        grid[sy][sx] = f"{si + 1}"

    for gi in range(2):
        gy, gx = st["gate_pos"][gi]
        grid[gy][gx] = LIGHT_CHARS[st["lights"][gi]]

    ay, ax = st["agent_pos"]
    grid[ay][ax] = DIR_ARROWS[st["agent_dir"]]

    g1_l = LIGHT_NAMES[st["lights"][0]]
    g2_l = LIGHT_NAMES[st["lights"][1]]
    r2s = _format_r2s(st["r2s"], cfg)
    s2r = _format_s2r(st["s2r"], cfg)
    act = ACTION_NAMES[st["act"]]
    tgt = st["target"] + 1

    print(
        f"\nStep {step_idx:2d} | Target=S{tgt} | G1={g1_l:5s} G2={g2_l:5s} | "
        f"Recv->'{r2s}' | Send->'{s2r}' | Act={act}"
    )
    for row in grid:
        print("  " + " ".join(row))


def replay_traffic_session(
    sender: TrafficSender,
    receiver: TrafficReceiver,
    cfg: TrafficWorldConfig,
    device: torch.device,
):
    episodes = collect_traffic_episodes(sender, receiver, cfg, device, num_envs=128)
    analyze_traffic_language(episodes, receiver, cfg, device)

    succ_eps = [ep for ep in episodes if ep["success"]]
    fail_eps = [ep for ep in episodes if not ep["success"]]

    print("\n" + "=" * 78)
    print("TRAFFIC WORLD INSPECTOR (Legend: #=Wall, 1/2=Stations, G/A/R=Gate Lights)")
    print("1 - Replay a random SUCCESS episode (step-by-step ASCII)")
    print("2 - Replay a random FAIL episode (step-by-step ASCII)")
    print("3 - Run Solo Light Reflex Test (Sender muted)")
    print("4 - Reprint evaluation & two-way lexicon")
    print("q - Quit")
    print("=" * 78)

    notify_ready(
        "AlphaLanguage - Traffic Ready",
        f"Ready for command input.\nSuccess: {100.0 * len(succ_eps) / max(1, len(episodes)):.1f}%",
    )

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / 4 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            if not succ_eps:
                print("No successful episodes recorded.")
                continue
            ep = succ_eps[int(torch.randint(0, len(succ_eps), (1,)).item())]
            for i, st in enumerate(ep["steps"]):
                render_traffic_step(st, cfg, i)
            print("\n>>> RESULT: REACHED TARGET STATION! <<<")
        elif cmd == "2":
            if not fail_eps:
                print("No failed episodes recorded!")
                continue
            ep = fail_eps[int(torch.randint(0, len(fail_eps), (1,)).item())]
            for i, st in enumerate(ep["steps"]):
                render_traffic_step(st, cfg, i)
            res = "HIT RED GATE!" if ep["hit_red"] else ("WRONG STATION!" if ep["hit_wrong"] else "TIMEOUT!")
            print(f"\n>>> RESULT: {res} <<<")
        elif cmd == "3":
            run_solo_light_test(receiver, cfg, device)
        elif cmd == "4":
            analyze_traffic_language(episodes, receiver, cfg, device)