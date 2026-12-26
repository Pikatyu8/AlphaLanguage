import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import torch

from src.core.alarm import notify_ready
from src.core.config import MorphologyConfig
from src.v4_morphology.agents_morph import MorphReceiver, MorphSender
from src.v4_morphology.exec_2d import Executor2D, MissionGrid2D, compute_exec_obs_dim
from src.v4_morphology.world_morph import mission_to_str, sentence_to_text, word_to_text

ACTION_NAMES = ["Turn Left", "Forward", "Turn Right", "Wait"]
LIGHT_CHARS = ["G", "A", "R"]
DIR_ARROWS = ["^", ">", "v", "<"]


def save_morph_checkpoint(
    sender: MorphSender,
    receiver: MorphReceiver,
    executor: Executor2D,
    path: str,
):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "morph",
            "sender": sender.state_dict(),
            "receiver": receiver.state_dict(),
            "executor": executor.state_dict(),
        },
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_morph_checkpoint(
    cfg: MorphologyConfig, device: torch.device, path: str
) -> Tuple[MorphSender, MorphReceiver, Executor2D]:
    payload = torch.load(path, map_location=device, weights_only=True)
    sender = MorphSender(cfg).to(device)
    receiver = MorphReceiver(cfg).to(device)
    executor = Executor2D(compute_exec_obs_dim(cfg), cfg.hidden_dim).to(device)
    sender.load_state_dict(payload["sender"])
    receiver.load_state_dict(payload["receiver"])
    executor.load_state_dict(payload["executor"])
    print(f"Loaded model binary from '{path}'")
    return sender, receiver, executor


@torch.no_grad()
def analyze_morph_lexicon(
    sender: MorphSender, data_x: torch.Tensor, cfg: MorphologyConfig
):
    sender.eval()
    _, w_idx, w_act, _, _ = sender(data_x, eval_mode=True)
    missions = data_x.cpu().tolist()
    words_c = w_idx.cpu().tolist()
    act_c = w_act.round().long().cpu().tolist()

    # Map each unique word string to concepts present in those missions
    word_to_concepts: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    word_counts: Counter = Counter()

    for m, ws, acts in zip(missions, words_c, act_c):
        active_concepts = [
            (k, m[k])
            for k in range(len(cfg.attr_dims))
            if cfg.attr_values[k][m[k]] not in ("none", "any")
        ]
        for syls, is_a in zip(ws, acts):
            if not is_a:
                break
            w_str = word_to_text(syls, cfg)
            word_counts[w_str] += 1
            for c_pair in active_concepts:
                word_to_concepts[w_str].append(c_pair)

    print("\n" + "=" * 76)
    print("DISCOVERED MORPHOLOGICAL LEXICON (1-4 syllable words)")
    print("=" * 76)

    # For each word, compute purity against all concepts: P(concept | word)
    concept_to_words: Dict[str, List[Tuple[str, float, int]]] = defaultdict(list)
    for w_str, cnt in word_counts.most_common():
        if cnt < 15:
            continue
        c_counter = Counter(word_to_concepts[w_str])
        top_pair, top_hits = c_counter.most_common(1)[0]
        conf = 100.0 * top_hits / cnt
        k, val = top_pair
        c_label = f"{cfg.attr_names[k]}:{cfg.attr_values[k][val]}"
        concept_to_words[c_label].append((w_str, conf, cnt))

    for k in range(len(cfg.attr_dims)):
        print(f"\n[{cfg.attr_names[k]}]")
        for val_i, val_name in enumerate(cfg.attr_values[k]):
            if val_name in ("none", "any"):
                continue
            key = f"{cfg.attr_names[k]}:{val_name}"
            entries = concept_to_words.get(key, [])
            if entries:
                desc = ", ".join(
                    f"'{w}' ({conf:.0f}%, n={n})" for w, conf, n in entries[:3]
                )
            else:
                desc = "(no dedicated word found)"
            print(f"   {val_name:10s} <- {desc}")


@torch.no_grad()
def run_2d_mission_eval(
    sender: MorphSender,
    receiver: MorphReceiver,
    executor: Executor2D,
    cfg: MorphologyConfig,
    device: torch.device,
    num_envs: int = 128,
) -> List[Dict]:
    sender.eval()
    receiver.eval()
    executor.eval()
    env = MissionGrid2D(cfg, sender, receiver, device, num_envs=num_envs)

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

        _, w_idx, w_act, _, _ = sender(env.mission, eval_mode=True)
        w_c = w_idx.cpu().tolist()
        a_c = w_act.round().long().cpu().tolist()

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
                    "phrase": sentence_to_text(w_c[b], a_c[b], cfg),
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


def render_morph_2d_step(st: Dict, step_idx: int, cfg: MorphologyConfig):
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
        print(f"\nMission:    {mission_to_str(st['mission'], cfg)}")
        print(f"AlphaLang:  >>> {st['phrase']} <<<")
    print(f"Step {step_idx:2d} | Act={ACTION_NAMES[st['act']]}")
    for row in grid:
        print("  " + " ".join(row))


@torch.no_grad()
def replay_morph_session(
    sender: MorphSender,
    receiver: MorphReceiver,
    executor: Executor2D,
    test_x: torch.Tensor,
    cfg: MorphologyConfig,
    device: torch.device,
):
    analyze_morph_lexicon(sender, test_x, cfg)
    print("\nSample UNSEEN mission translations:")
    sample = test_x[:8]
    _, w_idx, w_act, _, _ = sender(sample, eval_mode=True)
    for m, ws, ac in zip(sample.cpu().tolist(), w_idx.cpu().tolist(), w_act.round().long().cpu().tolist()):
        print(f"  {sentence_to_text(ws, ac, cfg):26s}  ==  {mission_to_str(m, cfg)}")

    episodes = run_2d_mission_eval(sender, receiver, executor, cfg, device)
    succ_eps = [ep for ep in episodes if ep["success"]]
    test_list = test_x.cpu().tolist()

    print("\n" + "=" * 76)
    print("MORPHOLOGY + 2D INSPECTOR (Legend: #=Wall, G/A/R=Gates, T=Target, X/Y=Decoys)")
    print("1 - Replay a random 2D grounded mission")
    print("2 - Quiz: AI gives an unseen mission phrase, you guess the meaning")
    print("3 - Translator: enter 5 attribute IDs, AI translates to AlphaLanguage")
    print("q - Quit")
    print("=" * 76)

    notify_ready(
        "AlphaLanguage - Morphology Ready",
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
                render_morph_2d_step(st, i, cfg)
            print(">>> SUCCESS!" if ep["success"] else ">>> FAILED!")
        elif cmd == "2":
            target = random.choice(test_list)
            t_tensor = torch.tensor([target], device=device)
            _, ws, ac, _, _ = sender(t_tensor, eval_mode=True)
            phrase = sentence_to_text(ws[0].cpu().tolist(), ac[0].round().long().cpu().tolist(), cfg)

            options = [target]
            while len(options) < 4:
                cand = list(target)
                for k in random.sample(range(len(cfg.attr_dims)), random.choice([1, 2])):
                    cand[k] = random.randrange(cfg.attr_dims[k])
                if cand not in options:
                    options.append(cand)
            random.shuffle(options)

            print(f"\nAI speaks (unseen mission): >>> {phrase} <<<")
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
            for k, name in enumerate(cfg.attr_names):
                opts = ", ".join(f"{i}:{v}" for i, v in enumerate(cfg.attr_values[k]))
                print(f"  {name}: {opts}")
            raw = input("Enter 5 integers separated by space: ").strip().split()
            dims = cfg.attr_dims
            if len(raw) == len(dims) and all(
                x.isdigit() and 0 <= int(x) < dims[i] for i, x in enumerate(raw)
            ):
                m = [int(x) for x in raw]
                t_tensor = torch.tensor([m], device=device)
                w_oh, ws, ac, _, _ = sender(t_tensor, eval_mode=True)
                lgs, _ = receiver(w_oh, ac)
                dec = [lg.argmax(dim=-1).item() for lg in lgs]
                print(f"  Mission:   {mission_to_str(m, cfg)}")
                print(f"  AlphaLang: >>> {sentence_to_text(ws[0].cpu().tolist(), ac[0].round().long().cpu().tolist(), cfg)} <<<")
                print(f"  Decoded:   {mission_to_str(dec, cfg)}")
            else:
                print("Invalid input.")