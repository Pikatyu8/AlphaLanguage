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
        f"{'Update':<9} | {'Win':<6} | {'1:1':<5} | {'1:N':<5} | {'N:1':<5} | {'N:M':<5} | "
        f"{'SC':<5} | {'WC':<5} | {'Red':<5} | {'Bat':<4} | {'Curr':<4} | {'Talk':<5} | {'V2':<2} | {'FPS':<6} | {'Time'}"
    )
    print("-" * 114)

    t0 = time.time()
    r_win = r_sc = r_wc = r_red = r_bat = r_eps = 0
    r_tw = [0, 0, 0, 0]
    r_tn = [0, 0, 0, 0]
    ema_win = 0.0
    compress_on = False
    compress_steps = 0

    for update in range(1, cfg.total_updates + 1):
        frac = (update - 1) / max(1, cfg.total_updates - 1)
        ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac

        # Fixed update-count curriculum so extending total_updates adds pure compression time
        if update <= 120:
            env.curriculum_east_prob = 0.50
        elif update <= 270:
            env.curriculum_east_prob = 0.50 * (1.0 - (update - 120) / 150.0)
        else:
            env.curriculum_east_prob = 0.0

        if env.curriculum_east_prob == 0.0:
            if not compress_on and ema_win >= cfg.compress_success_gate:
                compress_on = True
                print(f"[Thermostat] Compression ON at update {update} (EMA Win={ema_win*100:.1f}%)")
            elif compress_on and ema_win < cfg.compress_success_gate - 0.06:
                compress_on = False
                compress_steps = 0
                print(f"[Thermostat] Compression OFF at update {update} (EMA Win={ema_win*100:.1f}%)")

        if compress_on:
            compress_steps += 1
            ramp = min(1.0, compress_steps / 40.0)
            speech_cost = cfg.speech_cost_max * ramp
            syn_coef = 0.025 * ramp
        else:
            speech_cost = 0.0
            syn_coef = 0.0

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
                e_obs_pair = torch.stack(
                    [env.get_engineer_obs(0), env.get_engineer_obs(1)], dim=1
                )
                c_obs = env.get_critic_obs(s_obs)

                s_toks, lp_s, _, _, _ = scout(s_obs)
                s_toks_pair = s_toks.unsqueeze(1).expand(B, 2, cfg.scout_msg_len)
                acts_2, emsgs_2, lp_e_2, _, _, h_next_2 = engineer(
                    e_obs_pair.reshape(B * 2, ENG_OBS_DIM),
                    s_toks_pair.reshape(B * 2, cfg.scout_msg_len),
                    prev_act.reshape(B * 2),
                    h_e.reshape(B * 2, cfg.hidden_dim),
                )
                val = critic(c_obs)

                acts = acts_2.view(B, 2)
                emsgs = emsgs_2.view(B, 2)
                lp_e = lp_e_2.view(B, 2).sum(dim=-1)
                h_next = h_next_2.view(B, 2, cfg.hidden_dim)

                spoken = (s_toks != 0).sum(dim=-1) + (emsgs != 0).sum(dim=-1)
                rew, done, info = env.step(acts, spoken, speech_cost)

                buf_sobs[t] = s_obs
                buf_eobs[t] = e_obs_pair
                buf_cobs[t] = c_obs
                buf_topo[t] = info["topo"]
                buf_pa[t] = prev_act
                buf_stok[t] = s_toks
                buf_acts[t] = acts
                buf_emsg[t] = emsgs
                buf_logp[t] = lp_s + lp_e
                buf_vals[t] = val
                buf_rews[t] = rew
                buf_dones[t] = done

                if done.any():
                    d_win = info["win"][done]
                    d_topo = info["topo"][done]
                    wc = int(d_win.sum().item())
                    dc = int(done.sum().item())
                    u_win += wc
                    u_eps += dc
                    r_win += wc
                    r_sc += int(info["short_circuit"].sum().item())
                    r_wc += int(info["wrong_core"].sum().item())
                    r_red += int(info["hit_red"].sum().item())
                    r_bat += int(info["battery_dead"].sum().item())
                    r_eps += dc
                    for ti in range(4):
                        tm = d_topo == ti
                        if tm.any():
                            r_tw[ti] += int(d_win[tm].sum().item())
                            r_tn[ti] += int(tm.sum().item())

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
                mb_2 = mb_sz * 2

                sobs_mb = buf_sobs[:, mb].reshape(T * mb_sz, SCOUT_OBS_DIM)
                cobs_mb = buf_cobs[:, mb].reshape(T * mb_sz, CRITIC_OBS_DIM)
                stok_flat = buf_stok[:, mb].reshape(T * mb_sz, cfg.scout_msg_len)
                topo_mb = buf_topo[:, mb].reshape(T * mb_sz)

                _, lp_s_new, ent_s, logits0, (_, ps1) = scout(sobs_mb, actions_tok=stok_flat)
                vals_new = critic(cobs_mb).view(T, mb_sz)

                stok_pair = (
                    buf_stok[:, mb]
                    .unsqueeze(2)
                    .expand(T, mb_sz, 2, cfg.scout_msg_len)
                    .reshape(T, mb_2, cfg.scout_msg_len)
                )
                dones_pair = (
                    buf_dones[:, mb].unsqueeze(-1).expand(T, mb_sz, 2).reshape(T, mb_2)
                )
                lp_e_seq, ent_e_seq = engineer.forward_sequence(
                    buf_eobs[:, mb].reshape(T, mb_2, ENG_OBS_DIM),
                    stok_pair,
                    buf_pa[:, mb].reshape(T, mb_2),
                    h_init[mb].reshape(mb_2, cfg.hidden_dim),
                    dones_pair,
                    buf_acts[:, mb].reshape(T, mb_2),
                    buf_emsg[:, mb].reshape(T, mb_2),
                )

                lp_new = lp_s_new.view(T, mb_sz) + lp_e_seq.view(T, mb_sz, 2).sum(dim=-1)
                ent_tot = ent_s.view(T, mb_sz).mean() + ent_e_seq.view(T, mb_sz, 2).sum(dim=-1).mean()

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
                    # Compress only free Slot 2 so anchored Slot 1 stays untouched
                    loss = loss + syn_coef * active_marginal_entropy(ps1)

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                opt.step()

        if update % 20 == 0 or update == cfg.total_updates:
            el = time.time() - t0
            fps = int((update * B * T) / max(el, 1e-6))
            talk_pct = 100.0 * (buf_stok != 0).any(dim=-1).float().mean().item()
            s2 = buf_stok[:, :, 1]
            s2_sp = s2[s2 != 0]
            v2_cnt = int(s2_sp.unique().numel()) if s2_sp.numel() > 0 else 0
            den = max(1, r_eps)
            t_strs = [
                f"{100.0*r_tw[ti]/r_tn[ti]:4.0f}%" if r_tn[ti] > 0 else "   - "
                for ti in range(4)
            ]
            print(
                f"{f'{update}/{cfg.total_updates}':<9} | {100.0*r_win/den:5.1f}% | "
                f"{t_strs[0]} | {t_strs[1]} | {t_strs[2]} | {t_strs[3]} | "
                f"{100.0*r_sc/den:4.1f}% | {100.0*r_wc/den:4.1f}% | "
                f"{100.0*r_red/den:4.1f}% | {100.0*r_bat/den:3.1f}% | "
                f"{env.curriculum_east_prob:4.2f} | {talk_pct:4.0f}% | {v2_cnt:2d} | {fps:6d} | {el:5.1f}s"
            )
            r_win = r_sc = r_wc = r_red = r_bat = r_eps = 0
            r_tw = [0, 0, 0, 0]
            r_tn = [0, 0, 0, 0]

    save_ma16_ckpt(scout, engineer, cfg.ckpt_path)
    return scout, engineer