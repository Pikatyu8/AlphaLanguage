import time
from typing import Tuple

import torch

from src.v2_grid.agents_2d import CentralCritic2D, Receiver2D, Sender2D
from src.core.config import World2DConfig
from src.v2_grid.env_2d import GridWorld2D


def active_marginal_entropy(probs: torch.Tensor) -> torch.Tensor:
    # Penalize synonyms only across active spoken tokens (1..vocab_size-1), excluding <SILENT> (0)
    active_p = probs[:, 1:]
    speak_w = (1.0 - probs[:, 0]).detach().unsqueeze(-1)
    norm_p = active_p / (active_p.sum(dim=-1, keepdim=True) + 1e-8)
    p_bar = (norm_p * speak_w).sum(dim=0) / (speak_w.sum() + 1e-8)
    return -(p_bar * (p_bar + 1e-8).log()).sum()


def train_2d_world(
    cfg: World2DConfig, device: torch.device
) -> Tuple[Sender2D, Receiver2D]:
    env = GridWorld2D(cfg, device)
    sender = Sender2D(cfg).to(device)
    receiver = Receiver2D(cfg).to(device)
    critic = CentralCritic2D(cfg).to(device)

    all_params = (
        list(sender.parameters())
        + list(receiver.parameters())
        + list(critic.parameters())
    )
    optimizer = torch.optim.AdamW(all_params, lr=cfg.lr)

    B = cfg.num_envs
    T = cfg.max_steps
    mb_envs = B // cfg.num_minibatches

    h_r = torch.zeros((B, cfg.hidden_dim), device=device)
    prev_act = torch.full((B,), 3, dtype=torch.long, device=device)

    print(
        f"Training 2D Egocentric Multi-Agent PPO ({B} parallel envs on {device})\n"
    )
    print(
        f"{'Update':<11} | {'Success':<8} | {'Trap':<7} | {'AvgLen':<6} | "
        f"{'Speech':<7} | {'Vocab':<5} | {'FPS':<7} | {'Time'}"
    )
    print("-" * 80)

    t_start = time.time()
    recent_goals = 0
    recent_traps = 0
    recent_eps = 0
    recent_len_sum = 0

    for update in range(1, cfg.total_updates + 1):
        frac = (update - 1) / max(1, cfg.total_updates - 1)
        ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac

        if frac < cfg.warmup_frac:
            speech_cost = 0.0
            syn_coef = 0.0
        else:
            ramp = min(1.0, (frac - cfg.warmup_frac) / 0.35)
            speech_cost = cfg.speech_cost_max * ramp
            syn_coef = cfg.synonym_coef_max * ramp

        # Buffers: [T, B, ...]
        buf_s_grid = torch.zeros((T, B, 6, 11, 11), device=device)
        buf_s_vec = torch.zeros((T, B, 5), device=device)
        buf_r_grid = torch.zeros((T, B, 4, 5, 5), device=device)
        buf_prev_act = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_toks = torch.zeros((T, B, cfg.msg_len), dtype=torch.long, device=device)
        buf_acts = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_logp = torch.zeros((T, B), device=device)
        buf_vals = torch.zeros((T, B), device=device)
        buf_rews = torch.zeros((T, B), device=device)
        buf_dones = torch.zeros((T, B), dtype=torch.bool, device=device)

        h_init = h_r.detach().clone()

        sender.eval()
        receiver.eval()
        critic.eval()
        with torch.no_grad():
            for t in range(T):
                sg, sv, rg = env.get_observations()
                buf_s_grid[t] = sg
                buf_s_vec[t] = sv
                buf_r_grid[t] = rg
                buf_prev_act[t] = prev_act

                toks, lp_s, _, _ = sender(sg, sv)
                act, lp_r, _, h_next = receiver(rg, toks, prev_act, h_r)
                val = critic(sg, sv)

                spoken_cnt = (toks != 0).sum(dim=-1)
                rew, done, info = env.step(act, spoken_cnt, speech_cost)

                buf_toks[t] = toks
                buf_acts[t] = act
                buf_logp[t] = lp_s + lp_r
                buf_vals[t] = val
                buf_rews[t] = rew
                buf_dones[t] = done

                if done.any():
                    recent_goals += int(info["reached_goal"].sum().item())
                    recent_traps += int(info["hit_trap"].sum().item())
                    recent_eps += int(done.sum().item())
                    recent_len_sum += int(info["ep_len"][done].sum().item())

                prev_act = torch.where(done, torch.full_like(act, 3), act)
                h_r = torch.where(done.unsqueeze(-1), torch.zeros_like(h_next), h_next)

            sg_last, sv_last, _ = env.get_observations()
            next_val = critic(sg_last, sv_last)

        # Compute GAE
        adv = torch.zeros((T, B), device=device)
        last_gae = torch.zeros((B,), device=device)
        for t in reversed(range(T)):
            non_term = (~buf_dones[t]).float()
            nv = next_val if t == T - 1 else buf_vals[t + 1]
            delta = buf_rews[t] + cfg.gamma * nv * non_term - buf_vals[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_vals

        # PPO epochs over environment minibatches (keeps sequence order intact for GRU)
        sender.train()
        receiver.train()
        critic.train()

        for _ in range(cfg.ppo_epochs):
            perm_b = torch.randperm(B, device=device)
            for start in range(0, B, mb_envs):
                mb = perm_b[start : start + mb_envs]
                mb_sz = mb.numel()

                # Evaluate Sender + Critic in parallel across [T * mb_sz]
                sg_mb = buf_s_grid[:, mb].reshape(T * mb_sz, 6, 11, 11)
                sv_mb = buf_s_vec[:, mb].reshape(T * mb_sz, 5)
                tok_mb = buf_toks[:, mb].reshape(T * mb_sz, cfg.msg_len)

                _, lp_s_new, ent_s, (p0, p1) = sender(sg_mb, sv_mb, actions_tok=tok_mb)
                vals_new = critic(sg_mb, sv_mb).view(T, mb_sz)

                # Unroll Receiver GRU over time T
                h_curr = h_init[mb]
                lp_r_list = []
                ent_r_list = []
                for t in range(T):
                    _, lp_r_t, ent_r_t, h_next_t = receiver(
                        buf_r_grid[t, mb],
                        buf_toks[t, mb],
                        buf_prev_act[t, mb],
                        h_curr,
                        action=buf_acts[t, mb],
                    )
                    lp_r_list.append(lp_r_t)
                    ent_r_list.append(ent_r_t)
                    h_curr = torch.where(
                        buf_dones[t, mb].unsqueeze(-1),
                        torch.zeros_like(h_next_t),
                        h_next_t,
                    )

                lp_new = lp_s_new.view(T, mb_sz) + torch.stack(lp_r_list, dim=0)
                ent_total = ent_s.view(T, mb_sz) + torch.stack(ent_r_list, dim=0)

                adv_mb = adv[:, mb]
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)

                ratio = (lp_new - buf_logp[:, mb]).exp()
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()

                vf_loss = ((vals_new - returns[:, mb]) ** 2).mean()
                syn_loss = active_marginal_entropy(p0) + active_marginal_entropy(p1)

                loss = (
                    pg_loss
                    + cfg.vf_coef * vf_loss
                    - ent_coef * ent_total.mean()
                    + syn_coef * syn_loss
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step()

        if update % 20 == 0 or update == cfg.total_updates:
            elapsed = time.time() - t_start
            fps = int((update * B * T) / max(elapsed, 1e-6))
            succ_rate = (100.0 * recent_goals / max(1, recent_eps))
            trap_rate = (100.0 * recent_traps / max(1, recent_eps))
            avg_len = recent_len_sum / max(1, recent_eps)
            speech_pct = 100.0 * (buf_toks != 0).any(dim=-1).float().mean().item()
            active_toks = set(buf_toks[buf_toks != 0].cpu().tolist())

            print(
                f"{f'{update}/{cfg.total_updates}':<11} | {succ_rate:6.1f}%  | "
                f"{trap_rate:5.1f}%  | {avg_len:6.2f} | {speech_pct:5.1f}%  | "
                f"{len(active_toks):5d} | {fps:7d} | {elapsed:5.1f}s"
            )
            recent_goals = 0
            recent_traps = 0
            recent_eps = 0
            recent_len_sum = 0

    return sender, receiver