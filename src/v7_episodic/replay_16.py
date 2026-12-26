import os
import random
from typing import Dict, List, Tuple

import torch

from src.core.alarm import notify_ready
from src.core.config import EpisodicConfig, ReadableConfig
from src.v6_wiki.cli_wiki import print_wiki
from src.v7_episodic.env_16 import StationGrid16
from src.v7_episodic.exec_16 import Executor16, train_executor_16
from src.v7_episodic.listener import StoryListener, train_story_listener
from src.v7_episodic.story_engine import (
    ensure_narrative_wiki,
    render_stories_to_ids,
    sample_incidents,
    story_ids_to_alpha,
)

ACTION_NAMES = ["Turn Left", "Forward", "Turn Right", "Wait"]
LIGHT_CHARS = ["G", "A", "R"]
DIR_ARROWS = ["^", ">", "v", "<"]


def save_episodic_ckpt(listener: StoryListener, executor: Executor16, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "episodic",
            "listener": listener.state_dict(),
            "executor": executor.state_dict(),
        },
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_episodic_ckpt(
    cfg: EpisodicConfig, vocab_size: int, device: torch.device, path: str
) -> Tuple[StoryListener, Executor16]:
    payload = torch.load(path, map_location=device, weights_only=True)
    listener = StoryListener(vocab_size, cfg.max_story_len, cfg.hidden_dim).to(device)
    executor = Executor16(cfg.exec_hidden_dim).to(device)
    listener.load_state_dict(payload["listener"])
    executor.load_state_dict(payload["executor"])
    print(f"Loaded model binary from '{path}'")
    return listener, executor


@torch.no_grad()
def eval_station_16(
    listener: StoryListener,
    executor: Executor16,
    word_to_id: Dict[str, int],
    id_to_alpha: List[str],
    cfg: EpisodicConfig,
    device: torch.device,
    num_envs: int = 64,
) -> List[Dict]:
    listener.eval()
    executor.eval()
    env = StationGrid16(cfg, listener, word_to_id, device, num_envs=num_envs)
    episodes: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.exec_max_steps * 2):
        if len(finished) >= num_envs:
            break
        rg, rv, _ = env.get_obs()
        acts, _, _ = executor.act(rg, rv, eval_mode=True)

        walls_c = env.walls.cpu().tolist()
        lights_c = env.phase_to_light(env.gate_phase).cpu().tolist()
        opos_c = env.obj_pos.cpu().tolist()
        apos_c = env.agent_pos.cpu().tolist()
        adir_c = env.agent_dir.cpu().tolist()
        acts_c = acts.cpu().tolist()
        sids_c = env.story_ids.cpu().tolist()
        eng_snap = list(env.eng_texts)

        _, done, info = env.step(acts)
        done_c = done.cpu().tolist()
        succ_c = info["reached_target"].cpu().tolist()
        red_c = info["hit_red"].cpu().tolist()
        wrong_c = info["hit_wrong"].cpu().tolist()

        for b in range(num_envs):
            episodes[b].append(
                {
                    "walls": walls_c[b],
                    "lights": lights_c[b],
                    "obj_pos": opos_c[b],
                    "agent_pos": apos_c[b],
                    "agent_dir": adir_c[b],
                    "act": acts_c[b],
                    "eng": eng_snap[b],
                    "alpha": story_ids_to_alpha(sids_c[b], id_to_alpha),
                }
            )
            if done_c[b]:
                finished.append(
                    {
                        "steps": episodes[b],
                        "success": succ_c[b],
                        "hit_red": red_c[b],
                        "hit_wrong": wrong_c[b],
                    }
                )
                episodes[b] = []

    n = max(1, len(finished))
    s_pct = 100.0 * sum(1 for e in finished if e["success"]) / n
    r_pct = 100.0 * sum(1 for e in finished if e["hit_red"]) / n
    w_pct = 100.0 * sum(1 for e in finished if e["hit_wrong"]) / n
    print(
        f"\n16x16 STATION EVALUATION ({len(finished)} eps): "
        f"Success={s_pct:.1f}% | RedHit={r_pct:.1f}% | WrongObj={w_pct:.1f}%"
    )
    return finished


def render_16_step(st: Dict, step_idx: int, gate_coords: List[Tuple[int, int]]):
    grid = [["." for _ in range(16)] for _ in range(16)]
    for y in range(16):
        for x in range(16):
            if st["walls"][y][x]:
                grid[y][x] = "#"
    for gi, (gy, gx) in enumerate(gate_coords):
        grid[gy][gx] = LIGHT_CHARS[st["lights"][gi]]
    for oi, ch in enumerate(["T", "X", "Y", "Z"]):
        oy, ox = st["obj_pos"][oi]
        grid[oy][ox] = ch
    ay, ax = st["agent_pos"]
    grid[ay][ax] = DIR_ARROWS[st["agent_dir"]]

    if step_idx == 0:
        print(f"\nEnglish:   {st['eng']}")
        print(f"AlphaLang: {st['alpha']}")
    print(f"\nStep {step_idx:2d} | Act={ACTION_NAMES[st['act']]}")
    for row in grid:
        print("  " + "".join(c + " " for c in row))


def run_episodic_mode(device: torch.device, eval_only: bool, ckpt_path: str | None):
    base_cfg = ReadableConfig()
    cfg = EpisodicConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage 16x16 Episodic Narration on {device} ({gpu_name})")

    wiki, word_to_id, id_to_alpha = ensure_narrative_wiki(base_cfg, device)
    vocab_size = len(id_to_alpha)

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        listener, executor = load_episodic_ckpt(cfg, vocab_size, device, cfg.ckpt_path)
    else:
        listener = train_story_listener(cfg, vocab_size, word_to_id, device)
        executor = train_executor_16(listener, word_to_id, cfg, device)
        save_episodic_ckpt(listener, executor, cfg.ckpt_path)

    episodes = eval_station_16(listener, executor, word_to_id, id_to_alpha, cfg, device)
    succ_eps = [ep for ep in episodes if ep["success"]]
    gate_coords = [(4, 8), (12, 8), (8, 4), (8, 12)]

    print("\nSample multi-sentence AlphaLanguage stories:")
    samp_inc = sample_incidents(5, device)
    samp_ids, samp_eng = render_stories_to_ids(samp_inc, word_to_id, cfg.max_story_len, device)
    for e_txt, row in zip(samp_eng, samp_ids.cpu().tolist()):
        print(f"\n  EN: {e_txt}")
        print(f"  AL: {story_ids_to_alpha(row, id_to_alpha)}")

    print("\n" + "=" * 78)
    print("16x16 EPISODIC INSPECTOR (#=Wall, G/A/R=Airlocks, T=Target, X/Y/Z=Other)")
    print("1 - Replay a random 16x16 mission (story + step-by-step ASCII)")
    print("2 - Print 5 fresh AlphaLanguage multi-sentence stories")
    print("3 - Print current 44-word agent_wiki dictionary")
    print("q - Quit")
    print("=" * 78)

    notify_ready(
        "AlphaLanguage - Episodic 16x16 Ready",
        f"Ready for command input.\nSuccess: {100.0 * len(succ_eps) / max(1, len(episodes)):.1f}%",
    )

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            pool = succ_eps if succ_eps else episodes
            if not pool:
                continue
            ep = random.choice(pool)
            step_stride = input("Press Enter for every step, or enter stride (e.g. 2): ").strip()
            stride = int(step_stride) if step_stride.isdigit() and int(step_stride) >= 1 else 1
            for i, st in enumerate(ep["steps"]):
                if i == 0 or i == len(ep["steps"]) - 1 or i % stride == 0:
                    render_16_step(st, i, gate_coords)
            print("\n>>> RESULT: SUCCESS!" if ep["success"] else "\n>>> RESULT: FAILED!")
        elif cmd == "2":
            s_inc = sample_incidents(5, device)
            s_ids, s_eng = render_stories_to_ids(s_inc, word_to_id, cfg.max_story_len, device)
            for e_txt, row in zip(s_eng, s_ids.cpu().tolist()):
                print(f"\n  EN: {e_txt}")
                print(f"  AL: {story_ids_to_alpha(row, id_to_alpha)}")
        elif cmd == "3":
            print_wiki(wiki)