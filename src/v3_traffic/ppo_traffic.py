import os
import time
from typing import Tuple

import torch

from src.core.config import TrafficWorldConfig
from src.v2_grid.ppo_train import active_marginal_entropy
from src.v3_traffic.agents_traffic import TrafficCritic, TrafficReceiver, TrafficSender
from src.v3_traffic.env_traffic import TrafficGridWorld


def save_traffic_checkpoint(
    sender: TrafficSender,
    receiver: TrafficReceiver,
    path: str,
):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "traffic",
            "sender": sender.state_dict(),
            "receiver": receiver.state_dict(),
        },
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_traffic_checkpoint(
    cfg: TrafficWorldConfig, device: torch.device, path: str
) -> Tuple[TrafficSender, TrafficReceiver]:
    payload = torch.load(path, map_location=device, weights_only=True)
    sender = TrafficSender(cfg).to(device)
    receiver = TrafficReceiver(cfg).to(device)
    sender.load_state_dict(payload["sender"])
    receiver.load_state_dict(payload["receiver"])
    print(f"Loaded model binary from '{path}'")
    return sender, receiver


def train_traffic_world(
    cfg: TrafficWorldConfig, device: torch.device
) -> Tuple[TrafficSender, TrafficReceiver]:
    env = TrafficGridWorld(cfg, device)
    sender = TrafficSender(cfg).to(device)
    receiver = TrafficReceiver(cfg).to(device)
    critic = TrafficCritic(cfg).to(device)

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
    prev_act = torch.full((B,), 4, dtype=torch.long, device=device)

    print(
        f"Training Two-Way Traffic & Dispatch PPO ({B} parallel envs on {device})\n"
    )
    print(
        f"{'Update':<10} | {'Success':<8} | {'RedHit':<7} | {'WrongSt':<7} | "
        f"{'S-Talk':<7} | {'R-Talk':<7} | {'Vocab':<5} | {'FPS':<6} | {'Time'}"
    )
    print("-" * 88)

    t_start = time.time()
    recent_goals = 0
    recent_reds = 0
    recent_wrongs = 0
    recent_eps = 0

    ema_success = 0.0
    compress_active = False
    compress_steps = 0

    for update in range(1, cfg.total_updates + 1):
        frac = (update - 1) / max(1, cfg.total_updates - 1)
        ent_s_coef = cfg.ent_coef_s_start + (cfg.ent_coef_s_end - cfg.ent_coef_s_start) * frac
        ent_r_coef = cfg.ent_coef_r_start + (cfg.ent_coef_r_end - cfg.ent_coef_r_start) * frac

        # Thermostat: compress speech & synonyms ONLY once task success exceeds gate
        if not compress_active and ema_success >= cfg.compress_success_gate:
            compress_active = True
        elif compress_active and ema_success < cfg.compress_disable_gate:
            compress_active = False

        if compress_active:
            compress_steps += 1
            ramp = min(1.0, compress_steps / 100.0)
            speech_cost = cfg.speech_cost_max * ramp
            syn_coef = cfg.synonym_coef_max * ramp
        else:
            speech_cost = 0.0
            syn_coef = 0.0

        buf_s_vec = torch.zeros((T, B, 10), device=device)
        buf_r_grid = torch.zeros((T, B, 8, 5, 5), device=device)
        buf_r_vec = torch.zeros((T, B, 18), device=device)
        buf_prev_act = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_r2s = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_s2r = torch.zeros((T, B, cfg.msg_len_s2r), dtype=torch.long, device=device)
        buf_s2r_heard = torch.zeros((T, B, cfg.msg_len_s2r), dtype=torch.long, device=device)
        buf_acts = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_logp = torch.zeros((T, B), device=device)
        buf_vals = torch.zeros((T, B), device=device)
        buf_rews = torch.zeros((T, B), device=device)
        buf_dones = torch.zeros((T, B), dtype=torch.bool, device=device)

        h_init = h_r.detach().clone()
        upd_goals = 0
        upd_eps = 0

        sender.eval()
        receiver.eval()
        critic.eval()
        with torch.no_grad():
            for t in range(T):
                sv, rg, rv = env.get_observations()
                buf_s_vec[t] = sv
                buf_r_grid[t] = rg
                buf_r_vec[t] = rv
                buf_prev_act[t] = prev_act

                vis = receiver.encode_vision(rg, rv)
                tok_r2s, lp_q, _, _ = receiver.query(vis, h_r)
                tok_s2r, lp_s, _, _ = sender(sv, tok_r2s)

                drop_mask = torch.rand((B,), device=device) < cfg.channel_dropout
                heard_s2r = torch.where(
                    drop_mask.unsqueeze(-1), torch.zeros_like(tok_s2r), tok_s2r
                )

                act, lp_a, _, h_next = receiver.act(vis, heard_s2r, tok_r2s, prev_act, h_r)
                val = critic(rg, rv, sv)

                spoken_cnt = (tok_s2r != 0).sum(dim=-1) + (tok_r2s != 0).long()
                rew, done, info = env.step(act, spoken_cnt, speech_cost)

                buf_r2s[t] = tok_r2s
                buf_s2r[t] = tok_s2r
                buf_s2r_heard[t] = heard_s2r
                buf_acts[t] = act
                buf_logp[t] = lp_q + lp_s + lp_a
                buf_vals[t] = val
                buf_rews[t] = rew
                buf_dones[t] = done

                if done.any():
                    g_cnt = int(info["reached_goal"].sum().item())
                    d_cnt = int(done.sum().item())
                    upd_goals += g_cnt
                    upd_eps += d_cnt
                    recent_goals += g_cnt
                    recent_reds += int(info["hit_red"].sum().item())
                    recent_wrongs += int(info["hit_wrong"].sum().item())
                    recent_eps += d_cnt

                prev_act = torch.where(done, torch.full_like(act, 4), act)
                h_r = torch.where(done.unsqueeze(-1), torch.zeros_like(h_next), h_next)

            sv_last, rg_last, rv_last = env.get_observations()
            next_val = critic(rg_last, rv_last, sv_last)

        if upd_eps > 0:
            ema_success = 0.8 * ema_success + 0.2 * (upd_goals / upd_eps)

        adv = torch.zeros((T, B), device=device)
        last_gae = torch.zeros((B,), device=device)
        for t in reversed(range(T)):
            non_term = (~buf_dones[t]).float()
            nv = next_val if t == T - 1 else buf_vals[t + 1]
            delta = buf_rews[t] + cfg.gamma * nv * non_term - buf_vals[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_vals

        sender.train()
        receiver.train()
        critic.train()

        for _ in range(cfg.ppo_epochs):
            perm_b = torch.randperm(B, device=device)
            for start in range(0, B, mb_envs):
                mb = perm_b[start : start + mb_envs]
                mb_sz = mb.numel()

                sv_mb = buf_s_vec[:, mb].reshape(T * mb_sz, 10)
                rg_mb = buf_r_grid[:, mb].reshape(T * mb_sz, 8, 5, 5)
                rv_mb = buf_r_vec[:, mb].reshape(T * mb_sz, 18)
                r2s_mb = buf_r2s[:, mb].reshape(T * mb_sz)
                s2r_mb = buf_s2r[:, mb].reshape(T * mb_sz, cfg.msg_len_s2r)

                _, lp_s_new, ent_s, (ps0, ps1) = sender(sv_mb, r2s_mb, actions_tok=s2r_mb)
                vals_new = critic(rg_mb, rv_mb, sv_mb).view(T, mb_sz)
                vis_all = receiver.encode_vision(rg_mb, rv_mb).view(T, mb_sz, 96)

                h_curr = h_init[mb]
                lp_r_list = []
                ent_r_list = []
                pq_list = []
                for t in range(T):
                    vis_t = vis_all[t]
                    _, lp_q_t, ent_q_t, pq_t = receiver.query(
                        vis_t, h_curr, query_tok=buf_r2s[t, mb]
                    )
                    _, lp_a_t, ent_a_t, h_next_t = receiver.act(
                        vis_t,
                        buf_s2r_heard[t, mb],
                        buf_r2s[t, mb],
                        buf_prev_act[t, mb],
                        h_curr,
                        action=buf_acts[t, mb],
                    )
                    lp_r_list.append(lp_q_t + lp_a_t)
                    ent_r_list.append(ent_q_t + ent_a_t)
                    pq_list.append(pq_t)
                    h_curr = torch.where(
                        buf_dones[t, mb].unsqueeze(-1),
                        torch.zeros_like(h_next_t),
                        h_next_t,
                    )

                lp_new = lp_s_new.view(T, mb_sz) + torch.stack(lp_r_list, dim=0)
                ent_r_tensor = torch.stack(ent_r_list, dim=0)

                adv_mb = adv[:, mb]
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)

                ratio = (lp_new - buf_logp[:, mb]).exp()
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()

                vf_loss = ((vals_new - returns[:, mb]) ** 2).mean()

                pq_all = torch.cat(pq_list, dim=0)
                syn_loss = (
                    active_marginal_entropy(ps0)
                    + active_marginal_entropy(ps1)
                    + active_marginal_entropy(pq_all)
                )

                loss = (
                    pg_loss
                    + cfg.vf_coef * vf_loss
                    - ent_s_coef * ent_s.mean()
                    - ent_r_coef * ent_r_tensor.mean()
                    + syn_coef * syn_loss
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optimizer.step()

        if update % 20 == 0 or update == cfg.total_updates:
            elapsed = time.time() - t_start
            fps = int((update * B * T) / max(elapsed, 1e-6))
            succ_rate = 100.0 * recent_goals / max(1, recent_eps)
            red_rate = 100.0 * recent_reds / max(1, recent_eps)
            wrong_rate = 100.0 * recent_wrongs / max(1, recent_eps)
            s_talk = 100.0 * (buf_s2r != 0).any(dim=-1).float().mean().item()
            r_talk = 100.0 * (buf_r2s != 0).float().mean().item()
            vocab_cnt = len(set(buf_s2r[buf_s2r != 0].cpu().tolist()))

            print(
                f"{f'{update}/{cfg.total_updates}':<10} | {succ_rate:6.1f}%  | "
                f"{red_rate:5.1f}%  | {wrong_rate:5.1f}%  | {s_talk:5.1f}%  | "
                f"{r_talk:5.1f}%  | {vocab_cnt:5d} | {fps:6d} | {elapsed:5.1f}s"
            )
            recent_goals = 0
            recent_reds = 0
            recent_wrongs = 0
            recent_eps = 0

    save_traffic_checkpoint(sender, receiver, cfg.ckpt_path)
    return sender, receiver