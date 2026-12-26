import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch

from src.core.alarm import notify_ready
from src.core.config import ReadableConfig
from src.v4_morphology.exec_2d import Executor2D
from src.v5_readable.agents_readable import ReadableReceiver, ReadableSender
from src.v5_readable.exec_v5 import ReadableMissionGrid2D, compute_v5_obs_dim
from src.v5_readable.lexicon_env import ConceptMeta, concept_lookup_table, mission_to_str

ACTION_NAMES = ["Turn Left", "Forward", "Turn Right", "Wait"]
LIGHT_CHARS = ["G", "A", "R"]
DIR_ARROWS = ["^", ">", "v", "<"]


def save_readable_checkpoint(
    sender: ReadableSender,
    receiver: ReadableReceiver,
    executor: Executor2D,
    path: str,
):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "readable",
            "sender": sender.state_dict(),
            "receiver": receiver.state_dict(),
            "executor": executor.state_dict(),
        },
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_readable_checkpoint(
    cfg: ReadableConfig, num_concepts: int, device: torch.device, path: str
) -> Tuple[ReadableSender, ReadableReceiver, Executor2D]:
    payload = torch.load(path, map_location=device, weights_only=True)
    sender = ReadableSender(cfg, num_concepts).to(device)
    receiver = ReadableReceiver(cfg, num_concepts).to(device)
    executor = Executor2D(compute_v5_obs_dim(cfg), cfg.hidden_dim).to(device)
    sender.load_state_dict(payload["sender"])
    receiver.load_state_dict(payload["receiver"])
    executor.load_state_dict(payload["executor"])
    print(f"Loaded model binary from '{path}'")
    return sender, receiver, executor


def print_readable_dictionary(
    sender: ReadableSender,
    metas: List[ConceptMeta],
    cfg: ReadableConfig,
    device: torch.device,
) -> List[str]:
    _, lex_words = sender.get_lexicon_strings(device)
    counts = Counter(lex_words)
    homonyms = [w for w, c in counts.items() if c > 1]

    print("\n" + "=" * 72)
    print(f"ALPHA LANGUAGE DICTIONARY ({len(set(lex_words))}/{len(metas)} unique words, homonyms={len(homonyms)})")
    print("=" * 72)

    by_cat: Dict[str, List[Tuple[ConceptMeta, str]]] = defaultdict(list)
    for m, w in zip(metas, lex_words):
        by_cat[m.cat_name].append((m, w))

    for cat_name in cfg.attr_names:
        items = by_cat[cat_name]
        print(f"\n[{cat_name}]")
        for m, w in items:
            dup_mark = "  [COLLISION]" if counts[w] > 1 else ""
            print(f"   {m.name:10s}  =  {w:10s}  (Zipf freq: {m.zipf_prob*100:4.1f}%){dup_mark}")
    return lex_words


@torch.no_grad()
def eval_v5_2d(
    sender: ReadableSender,
    receiver: ReadableReceiver,
    executor: Executor2D,
    metas: List[ConceptMeta],
    cat_dists: List[torch.Tensor],
    lex_words: List[str],
    cfg: ReadableConfig,
    device: torch.device,
    num_envs: int = 128,
) -> List[Dict]:
    sender.eval()
    receiver.eval()
    executor.eval()
    lookup = concept_lookup_table(metas)
    env = ReadableMissionGrid2D(cfg, sender, receiver, metas, cat_dists, device, num_envs=num_envs)

    episodes: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.exec_max_steps * 2):
        if len(finished) >= num_envs:
            break
        obs, _ = env.get_obs()
        acts, _, _ = executor.act(obs, eval_mode=True)

        lights = env.phase_to_light(env.gate_phase).cpu().tolist()
        walls_c = env.walls.cpu().tolist()
        gpos_c = env.gate_pos.cpu().tolist()
        opos_c = env.obj_pos.cpu().tolist()
        apos_c = env.agent_pos.cpu().tolist()
        adir_c = env.agent_dir.cpu().tolist()
        miss_c = env.mission.cpu().tolist()
        acts_c = acts.cpu().tolist()

        _, done, info = env.step(acts)
        done_c = done.cpu().tolist()
        succ_c = info["reached_target"].cpu().tolist()
        red_c = info["hit_red"].cpu().tolist()
        wrong_c = info["hit_wrong"].cpu().tolist()

        for b in range(num_envs):
            episodes[b].append(
                {
                    "walls": walls_c[b],
                    "gate_pos": gpos_c[b],
                    "lights": lights[b],
                    "obj_pos": opos_c[b],
                    "agent_pos": apos_c[b],
                    "agent_dir": adir_c[b],
                    "mission": miss_c[b],
                    "phrase": sender.mission_to_phrase(miss_c[b], lookup, lex_words),
                    "act": acts_c[b],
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
        f"\n2D GROUNDED EXECUTION ({len(finished)} eps): "
        f"Success={s_pct:.1f}% | RedHit={r_pct:.1f}% | WrongObj={w_pct:.1f}%"
    )
    return finished


def render_v5_step(st: Dict, step_idx: int, cfg: ReadableConfig):
    grid = [["." for _ in range(7)] for _ in range(7)]
    for y in range(7):
        for x in range(7):
            if st["walls"][y][x]:
                grid[y][x] = "#"
    for gi in range(2):
        gy, gx = st["gate_pos"][gi]
        grid[gy][gx] = LIGHT_CHARS[st["lights"][gi]]
    for oi, ch in enumerate(["T", "X", "Y"]):
        oy, ox = st["obj_pos"][oi]
        grid[oy][ox] = ch
    ay, ax = st["agent_pos"]
    grid[ay][ax] = DIR_ARROWS[st["agent_dir"]]

    if step_idx == 0:
        print(f"\nMission:   {mission_to_str(st['mission'], cfg)}")
        print(f"AlphaLang: >>> {st['phrase']} <<<")
    print(f"Step {step_idx:2d} | Act={ACTION_NAMES[st['act']]}")
    for row in grid:
        print("  " + " ".join(row))


@torch.no_grad()
def replay_readable_session(
    sender: ReadableSender,
    receiver: ReadableReceiver,
    executor: Executor2D,
    metas: List[ConceptMeta],
    cat_dists: List[torch.Tensor],
    eval_missions: torch.Tensor,
    cfg: ReadableConfig,
    device: torch.device,
):
    lookup = concept_lookup_table(metas)
    lex_words = print_readable_dictionary(sender, metas, cfg, device)

    print("\nSample missions in human-friendly order [Signal Entity Condition Action Sector]:")
    for m in eval_missions[:10].cpu().tolist():
        print(f"  {sender.mission_to_phrase(m, lookup, lex_words):28s}  ==  {mission_to_str(m, cfg)}")

    episodes = eval_v5_2d(sender, receiver, executor, metas, cat_dists, lex_words, cfg, device)
    succ_eps = [ep for ep in episodes if ep["success"]]
    m_list = eval_missions.cpu().tolist()

    print("\n" + "=" * 72)
    print("READABLE ALPHALANGUAGE INSPECTOR")
    print("1 - Replay a random 2D grounded mission")
    print("2 - Quiz: AI gives a phrase, you guess the meaning")
    print("3 - Dictionary lookup / Translator")
    print("q - Quit")
    print("=" * 72)

    notify_ready(
        "AlphaLanguage - Readable Ready",
        f"Ready for command input.\n2D Success: {100.0 * len(succ_eps) / max(1, len(episodes)):.1f}%",
    )

    while True:
        cmd = input("\nSelect mode [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            pool = succ_eps if succ_eps else episodes
            if not pool:
                continue
            ep = random.choice(pool)
            for i, st in enumerate(ep["steps"]):
                render_v5_step(st, i, cfg)
            print(">>> SUCCESS!" if ep["success"] else ">>> FAILED!")
        elif cmd == "2":
            target = random.choice(m_list)
            phrase = sender.mission_to_phrase(target, lookup, lex_words)
            options = [target]
            while len(options) < 4:
                cand = list(target)
                for k in random.sample(range(len(cfg.attr_dims)), random.choice([1, 2])):
                    cand[k] = random.randrange(cfg.attr_dims[k])
                if cand not in options:
                    options.append(cand)
            random.shuffle(options)

            print(f"\nAI says: >>> {phrase} <<<")
            for i, opt in enumerate(options, 1):
                print(f"  [{i}] {mission_to_str(opt, cfg)}")
            ans = input("Your choice [1-4]: ").strip()
            if ans.isdigit() and 1 <= int(ans) <= 4:
                print(
                    "Correct!"
                    if options[int(ans) - 1] == target
                    else f"Wrong! Correct was: {mission_to_str(target, cfg)}"
                )
        elif cmd == "3":
            for k in cfg.syntax_order:
                opts = ", ".join(f"{i}:{v}" for i, v in enumerate(cfg.attr_values[k]))
                print(f"  [{k}] {cfg.attr_names[k]}: {opts}")
            raw = input("Enter 5 integers (Entity Signal Condition Action Sector): ").strip().split()
            dims = cfg.attr_dims
            if len(raw) == len(dims) and all(
                x.isdigit() and 0 <= int(x) < dims[i] for i, x in enumerate(raw)
            ):
                m = [int(x) for x in raw]
                phrase = sender.mission_to_phrase(m, lookup, lex_words)
                print(f"  Mission:   {mission_to_str(m, cfg)}")
                print(f"  AlphaLang: >>> {phrase} <<<")
            else:
                print("Invalid input.")