import os
import time
from typing import Tuple

import torch
import torch.nn.functional as F

from src.core.config import MultiAgent16Config
from src.v2_grid.ppo_train import active_marginal_entropy
from src.v10_multiagent.agents_ma16 import (
    CRITIC_OBS_DIM,
    ENG_OBS_DIM,
    SCOUT_OBS_DIM,
    CentralCriticMA16,
    EngineerAgent,
    ScoutAgent,
)
from src.v10_multiagent.env_ma16 import MultiAgentStation16


def save_ma16_ckpt(scout: ScoutAgent, engineer: EngineerAgent, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "ma16",
            "scout": scout.state_dict(),
            "engineer": engineer.state_dict(),
        },
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_ma16_ckpt(
    cfg: MultiAgent16Config, device: torch.device, path: str
) -> Tuple[ScoutAgent, EngineerAgent]:
    payload = torch.load(path, map_location=device, weights_only=True)
    scout = ScoutAgent(cfg).to(device)
    engineer = EngineerAgent(cfg).to(device)
    scout.load_state_dict(payload["scout"])
    engineer.load_state_dict(payload["engineer"])
    print(f"Loaded model binary from '{path}'")
    return scout, engineer


def train_ma16(
    cfg: MultiAgent16Config, device: torch.device
) -> Tuple[ScoutAgent, EngineerAgent]:
    env = MultiAgentStation16(cfg, device)
    scout = ScoutAgent(cfg).to(device)
    engineer = EngineerAgent(cfg).to(device)
    critic = CentralCriticMA16(cfg).to(device)

    all_params = (
        list(scout.parameters()) + list(engineer.parameters()) + list(critic.parameters())
    )
    opt = torch.optim.AdamW(all_params, lr=cfg.lr)

    B = cfg.num_envs
    T = cfg.max_steps
    mb_envs = B // cfg.num_minibatches

    h_e = torch.zeros((B, 2, cfg.hidden_dim), device=device)
    prev_act = torch.full((B, 2), 4, dtype=torch.long, device=device)
    prev_emsg = torch.zeros((B, 2), dtype=torch.long, device=device)

    mode_str = "ANCHORED (una/ura/usa/uta)" if cfg.anchor_wiki_arity else "PURE EMERGENT"
    print(f"Training Multi-Agent 16x16 Survival PPO ({B} envs on {device}, {mode_str})\n")
    print(
        f"{'Update':<10} | {'Win':<7} | {'ShortC':<7} | {'WrongC':<7} | "
        f"{'RedHit':<7} | {'NoBat':<6} | {'Talk%':<6} | {'FPS':<6} | {'Time'}"
    )
    print("-" * 86)

    t0 = time.time()
    r_win = r_sc = r_wc = r_red = r_bat = r_eps = 0
    ema_win = 0.0
    compress_on = False

    for update in range(1, cfg.total_updates + 1):
        frac = (update - 1) / max(1, cfg.total_updates - 1)
        ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac

        if not compress_on and ema_win >= cfg.compress_success_gate:
            compress_on = True
        elif compress_on and ema_win < cfg.compress_success_gate - 0.06:
            compress_on = False
        speech_cost = cfg.speech_cost_max if compress_on else 0.0

        buf_sobs = torch.zeros((T, B, SCOUT_OBS_DIM), device=device)
        buf_eobs = torch.zeros((T, B, 2, ENG_OBS_DIM), device=device)
        buf_cobs = torch.zeros((T, B, CRITIC_OBS_DIM), device=device)
        buf_topo = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_pa = torch.zeros((T, B, 2), dtype=torch.long, device=device)
        buf_stok = torch.zeros((T, B, cfg.scout_msg_len), dtype=torch.long, device=device)
        buf_acts = torch.zeros((T, B, 2), dtype=torch.long, device=device)
        buf_emsg = torch.zeros((T, B, 2), dtype=torch.long, device=device)
        buf_logp = torch.zeros((T, B), device=device)
        buf_vals = torch.zeros((T, B), device=device)
        buf_rews = torch.zeros((T, B), device=device)
        buf_dones = torch.zeros((T, B), dtype=torch.bool, device=device)

        h_init = h_e.detach().clone()
        u_win = u_eps = 0

        scout.eval()
        engineer.eval()
        critic.eval()
        with torch.no_grad():
            for t in range(T):
                s_obs = env.get_scout_obs(prev_emsg)
                e0_obs = env.get_engineer_obs(0)
                e1_obs = env.get_engineer_obs(1)
                c_obs = env.get_critic_obs(s_obs)

                s_toks, lp_s, _, _, _ = scout(s_obs)
                a0, m0, lp0, _, _, h0_n = engineer(e0_obs, s_toks, prev_act[:, 0], h_e[:, 0])
                a1, m1, lp1, _, _, h1_n = engineer(e1_obs, s_toks, prev_act[:, 1], h_e[:, 1])
                val = critic(c_obs)

                acts = torch.stack([a0, a1], dim=-1)
                emsgs = torch.stack([m0, m1], dim=-1)
                spoken = (s_toks != 0).sum(dim=-1) + (emsgs != 0).sum(dim=-1)
                rew, done, info = env.step(acts, spoken, speech_cost)

                buf_sobs[t] = s_obs
                buf_eobs[t, :, 0] = e0_obs
                buf_eobs[t, :, 1] = e1_obs
                buf_cobs[t] = c_obs
                buf_topo[t] = info["topo"]
                buf_pa[t] = prev_act
                buf_stok[t] = s_toks
                buf_acts[t] = acts
                buf_emsg[t] = emsgs
                buf_logp[t] = lp_s + lp0 + lp1
                buf_vals[t] = val
                buf_rews[t] = rew
                buf_dones[t] = done

                if done.any():
                    wc = int(info["win"].sum().item())
                    dc = int(done.sum().item())
                    u_win += wc
                    u_eps += dc
                    r_win += wc
                    r_sc += int(info["short_circuit"].sum().item())
                    r_wc += int(info["wrong_core"].sum().item())
                    r_red += int(info["hit_red"].sum().item())
                    r_bat += int(info["battery_dead"].sum().item())
                    r_eps += dc

                h_next = torch.stack([h0_n, h1_n], dim=1)
                d_mask = done.view(B, 1, 1)
                h_e = torch.where(d_mask, torch.zeros_like(h_next), h_next)
                prev_act = torch.where(done.unsqueeze(-1), torch.full_like(acts, 4), acts)
                prev_emsg = torch.where(done.unsqueeze(-1), torch.zeros_like(emsgs), emsgs)

            next_val = critic(env.get_critic_obs(env.get_scout_obs(prev_emsg)))

        if u_eps > 0:
            ema_win = 0.8 * ema_win + 0.2 * (u_win / u_eps)

        adv = torch.zeros((T, B), device=device)
        last_gae = torch.zeros((B,), device=device)
        for t in reversed(range(T)):
            non_term = (~buf_dones[t]).float()
            nv = next_val if t == T - 1 else buf_vals[t + 1]
            delta = buf_rews[t] + cfg.gamma * nv * non_term - buf_vals[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_vals

        scout.train()
        engineer.train()
        critic.train()
        for _ in range(cfg.ppo_epochs):
            perm_b = torch.randperm(B, device=device)
            for start in range(0, B, mb_envs):
                mb = perm_b[start : start + mb_envs]
                mb_sz = mb.numel()

                sobs_mb = buf_sobs[:, mb].reshape(T * mb_sz, SCOUT_OBS_DIM)
                cobs_mb = buf_cobs[:, mb].reshape(T * mb_sz, CRITIC_OBS_DIM)
                stok_mb = buf_stok[:, mb].reshape(T * mb_sz, cfg.scout_msg_len)
                topo_mb = buf_topo[:, mb].reshape(T * mb_sz)

                _, lp_s_new, ent_s, logits0, (ps0, ps1) = scout(sobs_mb, actions_tok=stok_mb)
                vals_new = critic(cobs_mb).view(T, mb_sz)

                h_c0 = h_init[mb, 0]
                h_c1 = h_init[mb, 1]
                lp_e_list = []
                ent_e_list = []
                for t in range(T):
                    _, _, lp0_t, e0_t, _, h0_t = engineer(
                        buf_eobs[t, mb, 0],
                        buf_stok[t, mb],
                        buf_pa[t, mb, 0],
                        h_c0,
                        act_taken=buf_acts[t, mb, 0],
                        msg_taken=buf_emsg[t, mb, 0],
                    )
                    _, _, lp1_t, e1_t, _, h1_t = engineer(
                        buf_eobs[t, mb, 1],
                        buf_stok[t, mb],
                        buf_pa[t, mb, 1],
                        h_c1,
                        act_taken=buf_acts[t, mb, 1],
                        msg_taken=buf_emsg[t, mb, 1],
                    )
                    lp_e_list.append(lp0_t + lp1_t)
                    ent_e_list.append(e0_t + e1_t)
                    dm = buf_dones[t, mb].unsqueeze(-1)
                    h_c0 = torch.where(dm, torch.zeros_like(h0_t), h0_t)
                    h_c1 = torch.where(dm, torch.zeros_like(h1_t), h1_t)

                lp_new = lp_s_new.view(T, mb_sz) + torch.stack(lp_e_list, dim=0)
                ent_tot = ent_s.view(T, mb_sz).mean() + torch.stack(ent_e_list, dim=0).mean()

                adv_mb = adv[:, mb]
                adv_mb = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)

                ratio = (lp_new - buf_logp[:, mb]).exp()
                pg1 = -adv_mb * ratio
                pg2 = -adv_mb * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                pg_loss = torch.maximum(pg1, pg2).mean()
                vf_loss = ((vals_new - returns[:, mb]) ** 2).mean()

                loss = pg_loss + cfg.vf_coef * vf_loss - ent_coef * ent_tot
                if cfg.anchor_wiki_arity:
                    # Slot 0 anchored to lexicon_2k arity markers: 1=una(1:1), 2=ura(1:N), 3=usa(N:1), 4=uta(N:M)
                    loss = loss + cfg.anchor_coef * F.cross_entropy(logits0, topo_mb + 1)
                if compress_on:
                    loss = loss + 0.015 * (active_marginal_entropy(ps0) + active_marginal_entropy(ps1))

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()

        if update % 20 == 0 or update == cfg.total_updates:
            el = time.time() - t0
            fps = int((update * B * T) / max(el, 1e-6))
            talk_pct = 100.0 * (buf_stok != 0).any(dim=-1).float().mean().item()
            den = max(1, r_eps)
            print(
                f"{f'{update}/{cfg.total_updates}':<10} | {100.0*r_win/den:5.1f}%  | "
                f"{100.0*r_sc/den:5.1f}%  | {100.0*r_wc/den:5.1f}%  | "
                f"{100.0*r_red/den:5.1f}%  | {100.0*r_bat/den:4.1f}%  | "
                f"{talk_pct:4.1f}%  | {fps:6d} | {el:5.1f}s"
            )
            r_win = r_sc = r_wc = r_red = r_bat = r_eps = 0

    save_ma16_ckpt(scout, engineer, cfg.ckpt_path)
    return scout, engineer