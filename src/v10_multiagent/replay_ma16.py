import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch

from src.core.config import MultiAgent16Config
from src.core.metrics import mutual_info
from src.v10_multiagent.agents_ma16 import EngineerAgent, ScoutAgent
from src.v10_multiagent.env_ma16 import TOPO_NAMES, MultiAgentStation16, build_ma16_vocab
from src.v10_multiagent.train_ma16 import load_ma16_ckpt, train_ma16

ACTION_NAMES = ["L", "F", "R", "W"]


@torch.no_grad()
def evaluate_ma16(
    scout: ScoutAgent,
    engineer: EngineerAgent,
    cfg: MultiAgent16Config,
    device: torch.device,
    mute_scout: bool = False,
    num_envs: int = 128,
) -> Tuple[float, List[Dict]]:
    scout.eval()
    engineer.eval()
    env = MultiAgentStation16(cfg, device, num_envs=num_envs)
    h_e = torch.zeros((num_envs, 2, cfg.hidden_dim), device=device)
    prev_act = torch.full((num_envs, 2), 4, dtype=torch.long, device=device)
    prev_emsg = torch.zeros((num_envs, 2), dtype=torch.long, device=device)

    eps_buf: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.max_steps * 2):
        if len(finished) >= num_envs:
            break
        s_obs = env.get_scout_obs(prev_emsg)
        e0_obs = env.get_engineer_obs(0)
        e1_obs = env.get_engineer_obs(1)
        s_toks, _, _, _, _ = scout(s_obs, eval_mode=True)
        if mute_scout:
            s_toks = torch.zeros_like(s_toks)

        a0, m0, _, _, _, h0_n = engineer(e0_obs, s_toks, prev_act[:, 0], h_e[:, 0], eval_mode=True)
        a1, m1, _, _, _, h1_n = engineer(e1_obs, s_toks, prev_act[:, 1], h_e[:, 1], eval_mode=True)
        acts = torch.stack([a0, a1], dim=-1)
        emsgs = torch.stack([m0, m1], dim=-1)

        snap_pos = env.agent_pos.cpu().tolist()
        snap_en = env.energy.cpu().tolist()
        snap_sw = env.sw_on.cpu().tolist()
        snap_co = env.core_on.cpu().tolist()
        snap_red = env.phase_to_is_red(env.gate_phase).cpu().tolist()
        snap_topo = env.topo.cpu().tolist()
        snap_msw = env.master_sw.cpu().tolist()
        snap_tc = env.target_core.cpu().tolist()
        snap_st = s_toks.cpu().tolist()
        snap_em = emsgs.cpu().tolist()
        snap_ac = acts.cpu().tolist()

        _, done, info = env.step(acts, torch.zeros((num_envs,), device=device), 0.0)
        done_c = done.cpu().tolist()
        win_c = info["win"].cpu().tolist()
        sc_c = info["short_circuit"].cpu().tolist()
        wc_c = info["wrong_core"].cpu().tolist()
        bat_c = info["battery_dead"].cpu().tolist()

        for b in range(num_envs):
            eps_buf[b].append(
                {
                    "pos": snap_pos[b],
                    "en": snap_en[b],
                    "sw": snap_sw[b],
                    "co": snap_co[b],
                    "red": snap_red[b],
                    "topo": snap_topo[b],
                    "msw": snap_msw[b],
                    "tc": snap_tc[b],
                    "s_tok": snap_st[b],
                    "e_msg": snap_em[b],
                    "act": snap_ac[b],
                }
            )
            if done_c[b]:
                finished.append(
                    {
                        "steps": eps_buf[b],
                        "win": win_c[b],
                        "topo": snap_topo[b],
                        "sc": sc_c[b],
                        "wc": wc_c[b],
                        "bat": bat_c[b],
                    }
                )
                eps_buf[b] = []

        h_next = torch.stack([h0_n, h1_n], dim=1)
        h_e = torch.where(done.view(num_envs, 1, 1), torch.zeros_like(h_next), h_next)
        prev_act = torch.where(done.unsqueeze(-1), torch.full_like(acts, 4), acts)
        prev_emsg = torch.where(done.unsqueeze(-1), torch.zeros_like(emsgs), emsgs)

    win_rate = sum(1 for e in finished if e["win"]) / max(1, len(finished))
    return win_rate, finished


def analyze_ma16_comms(episodes: List[Dict], scout_vocab: List[str], eng_vocab: List[str]):
    all_steps = [st for ep in episodes for st in ep["steps"]]
    print("\n" + "=" * 78)
    print("SCOUT BROADCAST LEXICON (Information-Dense Arity & Context Packets)")
    print("=" * 78)

    s_axes = {
        "Topology": ([st["topo"] for st in all_steps], TOPO_NAMES),
        "MasterSw(1:N)": ([st["msw"] for st in all_steps], ["S0", "S1"]),
        "TargetCore(N:1)": ([st["tc"] for st in all_steps], ["C0", "C1"]),
    }

    for slot in range(2):
        toks = [st["s_tok"][slot] for st in all_steps]
        silent = 100.0 * sum(t == 0 for t in toks) / len(toks)
        spoken = [i for i, t in enumerate(toks) if t != 0]
        print(f"\n[Scout Slot {slot + 1}] (silent: {silent:.1f}%)")
        if len(spoken) < 20:
            print("  Mostly silent.")
            continue
        sp_toks = [toks[i] for i in spoken]
        best_name, best_mi, best_hx = "Topology", -1.0, 1.0
        for name, (vals, _) in s_axes.items():
            mi, hx = mutual_info(sp_toks, [vals[i] for i in spoken])
            if mi > best_mi:
                best_name, best_mi, best_hx = name, mi, hx
        vals_full, labels = s_axes[best_name]
        print(f"  Best aligned with '{best_name}' (MI/H = {100.0*best_mi/(best_hx+1e-12):.1f}%)")
        tmap = defaultdict(list)
        for i in spoken:
            tmap[toks[i]].append(vals_full[i])
        for t, vl in sorted(tmap.items(), key=lambda p: -len(p[1])):
            if len(vl) < 20:
                continue
            top_v, top_c = Counter(vl).most_common(1)[0]
            print(
                f"    '{scout_vocab[t]:6s}' -> {labels[top_v]:6s} "
                f"(conf: {100.0*top_c/len(vl):5.1f}%, n={len(vl)})"
            )

    # Also print average win rate per topology
    print("\nWin rate by relation topology:")
    for ti, tname in enumerate(TOPO_NAMES):
        sub = [e for e in episodes if e["topo"] == ti]
        if sub:
            wr = 100.0 * sum(1 for e in sub if e["win"]) / len(sub)
            print(f"  {tname:4s} ({scout_vocab[ti+1]:3s}): {wr:5.1f}%  (n={len(sub)})")


def render_ma16_step(st: Dict, idx: int, scout_vocab: List[str], eng_vocab: List[str]):
    grid = [["." for _ in range(16)] for _ in range(16)]
    for i in range(16):
        grid[0][i] = grid[15][i] = grid[i][0] = grid[i][15] = "#"
        if 1 <= i <= 14:
            grid[8][i] = "#"
            grid[i][8] = "#"
    ns_ch = "R" if st["red"][0] else "G"
    we_ch = "R" if st["red"][1] else "G"
    for gy, gx in [(3, 8), (4, 8), (11, 8), (12, 8)]:
        grid[gy][gx] = ns_ch
    for gy, gx in [(8, 3), (8, 4), (8, 11), (8, 12)]:
        grid[gy][gx] = we_ch

    grid[6][6] = grid[10][6] = "+"
    grid[3][3] = "S" if st["sw"][0] else "s"
    grid[12][3] = "S" if st["sw"][1] else "s"
    grid[3][12] = "C" if st["co"][0] else "c"
    grid[12][12] = "C" if st["co"][1] else "c"

    grid[st["pos"][0][0]][st["pos"][0][1]] = "A"
    grid[st["pos"][1][0]][st["pos"][1][1]] = "B"

    s_txt = " ".join(scout_vocab[t] for t in st["s_tok"])
    e_txt = f"{eng_vocab[st['e_msg'][0]]}/{eng_vocab[st['e_msg'][1]]}"
    detail = f"msw=S{st['msw']}" if st["topo"] == 1 else (f"tgt=C{st['tc']}" if st["topo"] == 2 else "-")
    print(
        f"\nStep {idx:2d} | {TOPO_NAMES[st['topo']]} ({detail}) | "
        f"Scout='{s_txt}' | A/B='{e_txt}' | En={st['en'][0]:.2f}/{st['en'][1]:.2f} | "
        f"Act={ACTION_NAMES[st['act'][0]]}/{ACTION_NAMES[st['act'][1]]}"
    )
    for row in grid:
        print("  " + " ".join(row))


def run_ma16_mode(device: torch.device, eval_only: bool, ckpt_path: str | None):
    cfg = MultiAgent16Config()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    scout_vocab, eng_vocab = build_ma16_vocab()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Multi-Agent 16x16 Survival on {device} ({gpu_name})")
    print(f"Scout vocab (from lexicon_2k): {scout_vocab}")
    print(f"Engineer vocab:                {eng_vocab}\n")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        scout, engineer = load_ma16_ckpt(cfg, device, cfg.ckpt_path)
    else:
        scout, engineer = train_ma16(cfg, device)

    wr_comms, eps_comms = evaluate_ma16(scout, engineer, cfg, device, mute_scout=False)
    wr_muted, _ = evaluate_ma16(scout, engineer, cfg, device, mute_scout=True)
    print("\n" + "=" * 78)
    print(
        f"CAUSAL COMMS PROOF: WITH-COMMS Win={wr_comms*100:.1f}%  vs  "
        f"MUTED-SCOUT BLACKOUT Win={wr_muted*100:.1f}%"
    )
    print("=" * 78)
    analyze_ma16_comms(eps_comms, scout_vocab, eng_vocab)

    print("\n" + "=" * 78)
    print("MULTI-AGENT 16x16 INSPECTOR (A/B=Engineers, s/S=Switch, c/C=Core, +=Charger, G/R=Gate)")
    print("1 - Replay a random WIN episode")
    print("2 - Replay a random FAIL episode")
    print("3 - Reprint comms lexicon & topology stats")
    print("q - Quit")
    print("=" * 78)

    wins = [e for e in eps_comms if e["win"]]
    fails = [e for e in eps_comms if not e["win"]]
    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd in ("1", "2"):
            pool = wins if cmd == "1" else fails
            if not pool:
                print("No episodes in this category.")
                continue
            ep = random.choice(pool)
            stride_s = input("Enter step stride (Enter=2): ").strip()
            stride = int(stride_s) if stride_s.isdigit() and int(stride_s) >= 1 else 2
            for i, st in enumerate(ep["steps"]):
                if i == 0 or i == len(ep["steps"]) - 1 or i % stride == 0:
                    render_ma16_step(st, i, scout_vocab, eng_vocab)
            print("\n>>> RESULT: WIN!" if ep["win"] else "\n>>> RESULT: FAIL!")
        elif cmd == "3":
            analyze_ma16_comms(eps_comms, scout_vocab, eng_vocab)