import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.core.alarm import notify_ready
from src.core.config import TacticalConfig
from src.v9_lexicon2k.grammar import ARITY_KEYS, GRAMMAR_MARKERS
from src.v14_ma_tactical.env_tac import (
    NUM_TAC_ACTIONS,
    TacticalStation20,
    compute_tactical_critic_dim,
    compute_tactical_obs_dim,
)
from src.v14_ma_tactical.listener_tac import (
    TacticalListener,
    evaluate_tactical_listener,
    train_tactical_listener,
)
from src.v14_ma_tactical.tactical_vocab import (
    GATE_NUM_WORDS,
    TACTICAL_ACTIONS,
    TacticalVocab,
    load_tactical_vocab,
    render_tactical_briefings,
    sample_single_briefing,
    sample_tactical_missions,
)

ACT_SHORT = ["L", "F", "R", "W"] + [a[:3].upper() for a in TACTICAL_ACTIONS]
ARITY_SHORT = ["1:1", "1:N", "N:1", "N:M"]
LISTENER_CACHE_PATH = "bin/alpha_tactical_listener.bin"


class TacticalExecutor(nn.Module):
    def __init__(self, hidden_dim: int = 192):
        super().__init__()
        obs_dim = compute_tactical_obs_dim()
        crit_dim = compute_tactical_critic_dim()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, NUM_TAC_ACTIONS),
        )
        self.critic = nn.Sequential(
            nn.Linear(crit_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def act(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is not None:
            act = action
        elif eval_mode:
            act = logits.argmax(dim=-1)
        else:
            act = dist.sample()
        return act, dist.log_prob(act), dist.entropy()

    def value(self, c_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(c_obs).squeeze(-1)


def save_tactical_ckpt(listener: TacticalListener, executor: TacticalExecutor, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "tactical",
            "listener": listener.state_dict(),
            "executor": executor.state_dict(),
        },
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_tactical_ckpt(
    cfg: TacticalConfig, device: torch.device, path: str
) -> Tuple[TacticalListener, TacticalExecutor]:
    payload = torch.load(path, map_location=device, weights_only=True)
    listener = TacticalListener(cfg).to(device)
    executor = TacticalExecutor(cfg.hidden_dim).to(device)
    listener.load_state_dict(payload["listener"])
    executor.load_state_dict(payload["executor"])
    print(f"Loaded model binary from '{path}'")
    return listener, executor


def _get_or_train_listener(
    vocab: TacticalVocab, cfg: TacticalConfig, device: torch.device
) -> TacticalListener:
    if os.path.exists(LISTENER_CACHE_PATH):
        listener = TacticalListener(cfg).to(device)
        listener.load_state_dict(
            torch.load(LISTENER_CACHE_PATH, map_location=device, weights_only=True)
        )
        y_ev = sample_tactical_missions(cfg.eval_briefings, device)
        x_ev, _ = render_tactical_briefings(vocab, y_ev, cfg.max_seq_len, device)
        ls = evaluate_tactical_listener(listener, x_ev, y_ev, device)
        if ls["exact17"] >= 0.90:
            print(
                f"\nReused cached TacticalListener from '{LISTENER_CACHE_PATH}': "
                f"Exact17={ls['exact17']*100:.1f}% | ToolAcc={ls['tool_acc']*100:.1f}% | "
                f"ArityMCC={ls['arity_mcc']:.3f} | F1={ls['mean_f1']:.3f}"
            )
            return listener
        print(
            f"\n[WARN] Cached TacticalListener '{LISTENER_CACHE_PATH}' is stale "
            f"(Exact17={ls['exact17']*100:.1f}%, ArityMCC={ls['arity_mcc']:.3f}) — retraining Stage 1..."
        )

    listener = train_tactical_listener(vocab, cfg, device)
    os.makedirs(os.path.dirname(LISTENER_CACHE_PATH), exist_ok=True)
    torch.save(listener.state_dict(), LISTENER_CACHE_PATH)
    print(f"Cached Stage 1 listener to '{LISTENER_CACHE_PATH}'")
    return listener


def train_tactical_ppo(
    listener: TacticalListener,
    vocab: TacticalVocab,
    cfg: TacticalConfig,
    device: torch.device,
    init_executor: TacticalExecutor | None = None,
    resume: bool = False,
    num_updates: int | None = None,
) -> TacticalExecutor:
    env = TacticalStation20(cfg, listener, vocab, device)
    executor = init_executor if init_executor is not None else TacticalExecutor(cfg.hidden_dim).to(device)
    lr = cfg.ppo_lr * 0.5 if resume else cfg.ppo_lr
    total_updates = num_updates if num_updates is not None else cfg.ppo_updates
    opt = torch.optim.AdamW(executor.parameters(), lr=lr)

    B = cfg.num_envs
    T = cfg.max_steps
    obs_dim = compute_tactical_obs_dim()
    crit_dim = compute_tactical_critic_dim()
    mb_size = (T * B * 2) // cfg.ppo_minibatches

    tag = f"RESUME pure-hardcore, lr={lr:.1e}" if resume else f"fresh, lr={lr:.1e}"
    print(
        f"\nStage 2: Hardcore 20x20 6-Room Tactical PPO ({tag}) "
        f"({B} envs, 2 engineers, 10 actions, max_steps={T})\n"
    )
    print(
        f"{'Update':<9} | {'Win':<6} | {'1:1':<5} | {'1:N':<5} | {'N:1':<5} | {'N:M':<5} | "
        f"{'Fault':<5} | {'Red':<5} | {'Pat':<5} | {'Bat':<4} | {'TO':<5} | {'Curr':<4} | {'FPS':<6} | {'Time'}"
    )
    print("-" * 116)

    t0 = time.time()
    r_win = r_flt = r_red = r_pat = r_bat = r_to = r_eps = 0
    r_aw = [0, 0, 0, 0]
    r_an = [0, 0, 0, 0]
    best_win = -1.0
    best_state: Dict[str, torch.Tensor] | None = None

    for update in range(1, total_updates + 1):
        frac = (update - 1) / max(1, total_updates - 1)
        if resume:
            ent_coef = 0.006 + (0.002 - 0.006) * frac
            env.curriculum_prob = 0.0
        else:
            ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac
            if update <= 60:
                env.curriculum_prob = 0.50
            elif update <= 120:
                env.curriculum_prob = 0.50 * (1.0 - (update - 60) / 60.0)
            else:
                env.curriculum_prob = 0.0

        buf_obs = torch.zeros((T, B, 2, obs_dim), device=device)
        buf_cobs = torch.zeros((T, B, 2, crit_dim), device=device)
        buf_acts = torch.zeros((T, B, 2), dtype=torch.long, device=device)
        buf_logp = torch.zeros((T, B, 2), device=device)
        buf_vals = torch.zeros((T, B, 2), device=device)
        buf_rews = torch.zeros((T, B, 2), device=device)
        buf_dones = torch.zeros((T, B), dtype=torch.bool, device=device)

        executor.eval()
        with torch.no_grad():
            for t in range(T):
                obs, cobs = env.get_obs()
                act_2, lp_2, _ = executor.act(obs.reshape(B * 2, obs_dim))
                val_2 = executor.value(cobs.reshape(B * 2, crit_dim)).view(B, 2)
                acts = act_2.view(B, 2)
                rew, done, info = env.step(acts)

                buf_obs[t] = obs
                buf_cobs[t] = cobs
                buf_acts[t] = acts
                buf_logp[t] = lp_2.view(B, 2)
                buf_vals[t] = val_2
                buf_rews[t] = rew
                buf_dones[t] = done

                if done.any():
                    d_win = info["win"][done]
                    d_ar = info["arity"][done]
                    r_win += int(d_win.sum().item())
                    r_flt += int(info["wrong_fault"].sum().item())
                    r_red += int(info["hit_red"].sum().item())
                    r_pat += int(info["hit_patrol"].sum().item())
                    r_bat += int(info["battery_dead"].sum().item())
                    r_to += int(info["timeout"].sum().item())
                    r_eps += int(done.sum().item())
                    for ai_k in range(4):
                        am = d_ar == ai_k
                        if am.any():
                            r_aw[ai_k] += int(d_win[am].sum().item())
                            r_an[ai_k] += int(am.sum().item())

            _, next_cobs = env.get_obs()
            next_val = executor.value(next_cobs.reshape(B * 2, crit_dim)).view(B, 2)

        adv = torch.zeros((T, B, 2), device=device)
        last_gae = torch.zeros((B, 2), device=device)
        for t in reversed(range(T)):
            nt = (~buf_dones[t]).float().unsqueeze(-1)
            nv = next_val if t == T - 1 else buf_vals[t + 1]
            delta = buf_rews[t] + cfg.gamma * nv * nt - buf_vals[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * nt * last_gae
            adv[t] = last_gae
        returns = adv + buf_vals

        flat_obs = buf_obs.reshape(T * B * 2, obs_dim)
        flat_cobs = buf_cobs.reshape(T * B * 2, crit_dim)
        flat_acts = buf_acts.reshape(T * B * 2)
        flat_logp = buf_logp.reshape(T * B * 2)
        flat_adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(T * B * 2)
        flat_ret = returns.reshape(T * B * 2)

        executor.train()
        for _ in range(cfg.ppo_epochs):
            perm = torch.randperm(T * B * 2, device=device)
            for start in range(0, T * B * 2, mb_size):
                mb = perm[start : start + mb_size]
                _, lp_new, ent = executor.act(flat_obs[mb], action=flat_acts[mb])
                vals_new = executor.value(flat_cobs[mb])
                ratio = (lp_new - flat_logp[mb]).exp()
                pg1 = -flat_adv[mb] * ratio
                pg2 = -flat_adv[mb] * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                loss = (
                    torch.maximum(pg1, pg2).mean()
                    + cfg.vf_coef * ((vals_new - flat_ret[mb]) ** 2).mean()
                    - ent_coef * ent.mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(executor.parameters(), 1.0)
                opt.step()

        if update % 20 == 0 or update == total_updates:
            el = time.time() - t0
            fps = int((update * B * T) / max(el, 1e-6))
            den = max(1, r_eps)
            win_frac = r_win / den
            if env.curriculum_prob == 0.0 and r_eps >= 200 and win_frac > best_win:
                best_win = win_frac
                best_state = {k: v.detach().cpu().clone() for k, v in executor.state_dict().items()}
            a_strs = [
                f"{100.0 * r_aw[k] / r_an[k]:4.0f}%" if r_an[k] > 0 else "   - "
                for k in range(4)
            ]
            print(
                f"{f'{update}/{total_updates}':<9} | {100.0 * win_frac:5.1f}% | "
                f"{a_strs[0]} | {a_strs[1]} | {a_strs[2]} | {a_strs[3]} | "
                f"{100.0 * r_flt / den:4.1f}% | {100.0 * r_red / den:4.1f}% | "
                f"{100.0 * r_pat / den:4.1f}% | {100.0 * r_bat / den:3.1f}% | "
                f"{100.0 * r_to / den:4.1f}% | {env.curriculum_prob:4.2f} | {fps:6d} | {el:5.1f}s"
            )
            r_win = r_flt = r_red = r_pat = r_bat = r_to = r_eps = 0
            r_aw = [0, 0, 0, 0]
            r_an = [0, 0, 0, 0]

    if best_state is not None:
        executor.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"Restored best pure-hardcore snapshot (rolling Win={best_win*100:.1f}%)")

    save_tactical_ckpt(listener, executor, cfg.ckpt_path)
    return executor


@torch.no_grad()
def evaluate_tactical(
    listener: TacticalListener,
    executor: TacticalExecutor,
    vocab: TacticalVocab,
    cfg: TacticalConfig,
    device: torch.device,
    num_envs: int = 128,
    mute_brief: bool = False,
) -> Tuple[Dict[str, float], List[Dict]]:
    # Exactly 1 episode per env to avoid length bias between quick wins and timeouts
    env = TacticalStation20(
        cfg, listener, vocab, device, num_envs=num_envs, mute_brief=mute_brief
    )
    listener.eval()
    executor.eval()
    obs_dim = compute_tactical_obs_dim()

    base_walls = env.walls[0].cpu().tolist()
    chg_list = env.chg_pos.cpu().tolist()
    ep_meta: List[Dict] = []
    init_opos = env.obj_pos.cpu().tolist()
    init_ar = env.arity.cpu().tolist()
    init_haz = env.hazard_bank.cpu().tolist()
    for b in range(num_envs):
        ep_meta.append(
            {
                "arity": init_ar[b],
                "hazard": init_haz[b],
                "obj_pos": init_opos[b],
                "brief": env.brief_texts[b],
                "walls": base_walls,
                "chg": chg_list,
                "bank_cells": env.bank_cells,
            }
        )

    alive = [True] * num_envs
    frames: List[List[Dict]] = [[] for _ in range(num_envs)]
    finished: List[Dict] = []

    for _ in range(cfg.max_steps):
        if not any(alive):
            break

        obs, _ = env.get_obs()
        act_2, _, _ = executor.act(obs.reshape(num_envs * 2, obs_dim), eval_mode=True)
        acts = act_2.view(num_envs, 2)

        snap_pos = env.agent_pos.cpu().tolist()
        snap_en = env.energy.cpu().tolist()
        snap_done_st = env.st_done.cpu().tolist()
        snap_red = env._gate_is_red().cpu().tolist()
        p0, p1 = env._patrol_positions()
        snap_pat = [p0.cpu().tolist(), p1.cpu().tolist()]
        snap_act = acts.cpu().tolist()

        _, done, info = env.step(acts)
        done_c = done.cpu().tolist()
        win_c = info["win"].cpu().tolist()
        flt_c = info["wrong_fault"].cpu().tolist()
        red_c = info["hit_red"].cpu().tolist()
        pat_c = info["hit_patrol"].cpu().tolist()
        bat_c = info["battery_dead"].cpu().tolist()
        to_c = info["timeout"].cpu().tolist()

        for b in range(num_envs):
            if not alive[b]:
                continue
            frames[b].append(
                {
                    "pos": snap_pos[b],
                    "en": snap_en[b],
                    "st_done": snap_done_st[b],
                    "red": snap_red[b],
                    "pat": [snap_pat[0][b], snap_pat[1][b]],
                    "act": snap_act[b],
                }
            )
            if done_c[b]:
                ep = dict(ep_meta[b])
                ep.update(
                    {
                        "frames": frames[b],
                        "win": win_c[b],
                        "fault": flt_c[b],
                        "red": red_c[b],
                        "pat": pat_c[b],
                        "bat": bat_c[b],
                        "to": to_c[b],
                    }
                )
                finished.append(ep)
                alive[b] = False

    n = max(1, len(finished))
    summary = {
        "win": sum(1 for e in finished if e["win"]) / n,
        "fault": sum(1 for e in finished if e["fault"]) / n,
        "red": sum(1 for e in finished if e["red"]) / n,
        "pat": sum(1 for e in finished if e["pat"]) / n,
        "bat": sum(1 for e in finished if e["bat"]) / n,
        "to": sum(1 for e in finished if e["to"]) / n,
        "len": sum(len(e["frames"]) for e in finished) / n,
    }
    return summary, finished


def _print_tactical_report(
    st_on: Dict[str, float],
    st_off: Dict[str, float],
    episodes: List[Dict],
):
    print("\n" + "=" * 78)
    print(
        f"CAUSAL BRIEFING PROOF: WITH-BRIEFING Win={st_on['win']*100:.1f}%  vs  "
        f"MUTED-BRIEFING BLACKOUT Win={st_off['win']*100:.1f}%  "
        f"({(st_on['win'] - st_off['win'])*100:+.1f}%)"
    )
    print("=" * 78)
    print(
        f"  WITH-BRIEFING breakdown: Fault={st_on['fault']*100:.1f}% "
        f"Red={st_on['red']*100:.1f}% Pat={st_on['pat']*100:.1f}% "
        f"Bat={st_on['bat']*100:.1f}% TO={st_on['to']*100:.1f}% "
        f"avgLen={st_on['len']:.1f}"
    )

    print("\nWin rate & failure breakdown by mission dependency arity:")
    for ai_k, lbl in enumerate(ARITY_SHORT):
        sub = [e for e in episodes if e["arity"] == ai_k]
        if not sub:
            continue
        m = len(sub)
        mk = GRAMMAR_MARKERS[ARITY_KEYS[ai_k]][0]
        wr = 100.0 * sum(1 for e in sub if e["win"]) / m
        fl = 100.0 * sum(1 for e in sub if e["fault"]) / m
        rd = 100.0 * sum(1 for e in sub if e["red"]) / m
        pt = 100.0 * sum(1 for e in sub if e["pat"]) / m
        bt = 100.0 * sum(1 for e in sub if e["bat"]) / m
        to = 100.0 * sum(1 for e in sub if e["to"]) / m
        al = sum(len(e["frames"]) for e in sub) / m
        print(
            f"  {lbl:4s} ({mk:3s}): Win={wr:5.1f}% | "
            f"Fault={fl:4.1f}% Red={rd:4.1f}% Pat={pt:4.1f}% "
            f"Bat={bt:4.1f}% TO={to:4.1f}% | len={al:4.1f} (n={m})"
        )


def _render_tactical_replay(ep: Dict):
    walls = ep["walls"]
    G = len(walls)
    outcome = (
        "WIN" if ep["win"]
        else ("FAULT" if ep["fault"] else ("RED" if ep["red"] else ("PATROL" if ep["pat"] else ("BAT" if ep["bat"] else "TIMEOUT"))))
    )
    print("\n" + "=" * 78)
    print(
        f"EPISODE REPLAY | Outcome={outcome} | Arity={ARITY_SHORT[ep['arity']]} "
        f"({GRAMMAR_MARKERS[ARITY_KEYS[ep['arity']]][0]}) | "
        f"Hazard=gate-{GATE_NUM_WORDS[ep['hazard']]} | Steps={len(ep['frames'])}"
    )
    print(f"Briefing: {ep['brief']}")
    print("=" * 78)

    for step_i, fr in enumerate(ep["frames"]):
        grid = [["#" if walls[y][x] else "." for x in range(G)] for y in range(G)]
        for bi, cells in enumerate(ep["bank_cells"]):
            ch = "R" if fr["red"][bi] else "g"
            for gy, gx in cells:
                grid[gy][gx] = ch
        for cy, cx in ep["chg"]:
            grid[cy][cx] = "+"
        for oi, (oy, ox) in enumerate(ep["obj_pos"]):
            if oi == 3:
                grid[oy][ox] = "D"
            else:
                grid[oy][ox] = "v" if fr["st_done"][oi] else str(oi + 1)
        for py, px in fr["pat"]:
            grid[py][px] = "X"
        p0, p1 = fr["pos"]
        grid[p0[0]][p0[1]] = "A"
        grid[p1[0]][p1[1]] = "2" if p0 == p1 else "B"

        print(
            f"\nStep {step_i:02d} | Act A={ACT_SHORT[fr['act'][0]]:3s} (En={fr['en'][0]:.2f}) "
            f"| B={ACT_SHORT[fr['act'][1]]:3s} (En={fr['en'][1]:.2f}) "
            f"| Done={[int(x) for x in fr['st_done'][:3]]}"
        )
        for row in grid:
            print("  " + " ".join(row))
        if step_i < len(ep["frames"]) - 1:
            cmd = input("Enter=next, 'q'=stop replay: ").strip().lower()
            if cmd == "q":
                break


def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 8):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("  AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("  EN: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))


def run_tactical_briefing_lab(vocab: TacticalVocab | None = None):
    if vocab is None:
        vocab = load_tactical_vocab()
    print("\n" + "=" * 78)
    print("HARDCORE: TACTICAL BRIEFING LAB (31-word AlphaLang orders)")
    print("Decode dependency arity, required tool, and hazard gate ('g' gloss, 'b' back).")
    print("=" * 78)

    while True:
        row, al, en, sm = sample_single_briefing(vocab)
        print("\n" + "-" * 78)
        print(f"BRIEFING ({len(al)} words):\n>>> {' '.join(al)} <<<")
        print("-" * 78)
        cmd = input("Enter to quiz, 'g' gloss, 'b' back: ").strip().lower()
        if cmd == "b":
            return
        if cmd == "g":
            _print_interlinear(al, en)
            print(f"  {sm}")
            continue

        # Q1: Arity
        print("\nQ1: Dependency arity?")
        for i, lbl in enumerate(ARITY_SHORT, 1):
            print(f"  [{i}] {lbl}", end="  ")
        print()
        a1 = input("Choice [1-4]: ").strip()
        if a1.isdigit() and 1 <= int(a1) <= 4:
            ok = (int(a1) - 1) == row["arity"]
            print("  [OK]" if ok else f"  [MISS] Correct: {ARITY_SHORT[row['arity']]}")

        # Q2: Tool for a random objective
        oi = random.choice([1, 2, 3])
        true_act = TACTICAL_ACTIONS[row[f"o{oi}_act"]]
        print(f"\nQ2: Required tool for Objective O{oi}?")
        for i, act_w in enumerate(TACTICAL_ACTIONS, 1):
            print(f"  [{i}] {act_w}", end="  ")
        print()
        a2 = input(f"Choice [1-{len(TACTICAL_ACTIONS)}]: ").strip()
        if a2.isdigit() and 1 <= int(a2) <= len(TACTICAL_ACTIONS):
            ok = TACTICAL_ACTIONS[int(a2) - 1] == true_act
            print("  [OK]" if ok else f"  [MISS] Correct: {true_act}")

        # Q3: Hazard gate bank
        true_gw = GATE_NUM_WORDS[row["hazard_bank"]]
        print("\nQ3: Which gate bank is locked down (AVOID)?")
        for i, gw in enumerate(GATE_NUM_WORDS, 1):
            print(f"  [{i}] gate-{gw}", end="  ")
        print()
        a3 = input("Choice [1-3]: ").strip()
        if a3.isdigit() and 1 <= int(a3) <= 3:
            ok = GATE_NUM_WORDS[int(a3) - 1] == true_gw
            print("  [OK]" if ok else f"  [MISS] Correct: gate-{true_gw}")

        print("\nInterlinear gloss:")
        _print_interlinear(al, en)
        print(f"  {sm}")

        if input("\nAnother briefing? [Enter=yes / b=back]: ").strip().lower() == "b":
            return


def run_tactical_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    resume: bool = False,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = TacticalConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    vocab = load_tactical_vocab()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Hardcore Tactical 20x20 on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        listener, executor = load_tactical_ckpt(cfg, device, cfg.ckpt_path)
        y_ev = sample_tactical_missions(cfg.eval_briefings, device)
        x_ev, _ = render_tactical_briefings(vocab, y_ev, cfg.max_seq_len, device)
        ls = evaluate_tactical_listener(listener, x_ev, y_ev, device)
        print(
            f"\nListener check ({cfg.eval_briefings} briefings): Exact17={ls['exact17']*100:.1f}% | "
            f"MeanAcc={ls['mean_acc']*100:.1f}% | ToolAcc={ls['tool_acc']*100:.1f}% | "
            f"ArityMCC={ls['arity_mcc']:.3f} | F1={ls['mean_f1']:.3f}"
        )
    elif resume:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --resume first."
            )
        listener, executor = load_tactical_ckpt(cfg, device, cfg.ckpt_path)
        y_ev = sample_tactical_missions(cfg.eval_briefings, device)
        x_ev, _ = render_tactical_briefings(vocab, y_ev, cfg.max_seq_len, device)
        ls = evaluate_tactical_listener(listener, x_ev, y_ev, device)
        print(
            f"\nListener check ({cfg.eval_briefings} briefings): Exact17={ls['exact17']*100:.1f}% | "
            f"ToolAcc={ls['tool_acc']*100:.1f}% | ArityMCC={ls['arity_mcc']:.3f} | F1={ls['mean_f1']:.3f}"
        )
        executor = train_tactical_ppo(
            listener,
            vocab,
            cfg,
            device,
            init_executor=executor,
            resume=True,
            num_updates=360,
        )
    else:
        listener = _get_or_train_listener(vocab, cfg, device)
        executor = train_tactical_ppo(listener, vocab, cfg, device)

    st_on, eps = evaluate_tactical(listener, executor, vocab, cfg, device, num_envs=128, mute_brief=False)
    st_off, _ = evaluate_tactical(listener, executor, vocab, cfg, device, num_envs=128, mute_brief=True)
    _print_tactical_report(st_on, st_off, eps)

    print("\n" + "=" * 78)
    print("TACTICAL 20x20 INSPECTOR")
    print("1 - Replay a random WIN episode (ASCII 20x20)")
    print("2 - Replay a random FAIL/TIMEOUT episode (ASCII 20x20)")
    print("3 - Hardcore Tactical Briefing Lab (read & quiz 31-word orders)")
    print("4 - Re-run 128-env causal eval (WITH vs MUTED briefing)")
    print("q - Quit")
    print("=" * 78)

    if not no_notif:
        notify_ready(
            title="AlphaLanguage - Tactical Ready",
            message=(
                f"Ready for command input.\n"
                f"WITH-BRIEFING Win: {st_on['win']*100:.1f}%\n"
                f"MUTED-BRIEFING Win: {st_off['win']*100:.1f}%"
            ),
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1-4 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            wins = [e for e in eps if e["win"]]
            _render_tactical_replay(random.choice(wins if wins else eps))
        elif cmd == "2":
            fails = [e for e in eps if not e["win"]]
            _render_tactical_replay(random.choice(fails if fails else eps))
        elif cmd == "3":
            run_tactical_briefing_lab(vocab)
        elif cmd == "4":
            st_on, eps = evaluate_tactical(listener, executor, vocab, cfg, device, num_envs=128, mute_brief=False)
            st_off, _ = evaluate_tactical(listener, executor, vocab, cfg, device, num_envs=128, mute_brief=True)
            _print_tactical_report(st_on, st_off, eps)