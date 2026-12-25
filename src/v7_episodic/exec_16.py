import time
from typing import Dict

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.core.config import EpisodicConfig
from src.v7_episodic.env_16 import StationGrid16
from src.v7_episodic.listener import StoryListener

EXEC16_VEC_DIM = 24 + 4 + 8 + 4 + 3 + 4 + 4 * (2 + 8 + 6 + 6 + 4 + 5)  # 171


class Executor16(nn.Module):
    def __init__(self, hidden_dim: int = 192):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(5, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, padding=0),
            nn.GELU(),
            nn.Flatten(),
        )
        in_dim = 24 * 3 * 3 + EXEC16_VEC_DIM
        self.actor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.critic = nn.Sequential(
            nn.Linear(in_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def act(
        self,
        r_grid: torch.Tensor,
        r_vec: torch.Tensor,
        action: torch.Tensor | None = None,
        eval_mode: bool = False,
    ):
        vis = self.conv(r_grid)
        logits = self.actor(torch.cat([vis, r_vec], dim=-1))
        dist = Categorical(logits=logits)
        if action is not None:
            act = action
        elif eval_mode:
            act = logits.argmax(dim=-1)
        else:
            act = dist.sample()
        return act, dist.log_prob(act), dist.entropy()

    def value(self, r_grid: torch.Tensor, c_vec: torch.Tensor) -> torch.Tensor:
        vis = self.conv(r_grid)
        return self.critic(torch.cat([vis, c_vec], dim=-1)).squeeze(-1)


def train_executor_16(
    listener: StoryListener,
    word_to_id: Dict[str, int],
    cfg: EpisodicConfig,
    device: torch.device,
) -> Executor16:
    env = StationGrid16(cfg, listener, word_to_id, device)
    env.curriculum_same_prob = 0.5
    env.reset_all()

    executor = Executor16(cfg.exec_hidden_dim).to(device)
    opt = torch.optim.AdamW(executor.parameters(), lr=cfg.exec_lr)

    B = cfg.exec_num_envs
    T = cfg.exec_max_steps
    mb_size = (B * T) // 4

    print(
        f"\nStage 2: 16x16 Multi-Room Station PPO "
        f"({B} parallel envs on {device}, max_steps={T})\n"
    )
    print(f"{'Update':<10} | {'Success':<8} | {'RedHit':<7} | {'WrongObj':<8} | {'Curr':<6} | {'FPS':<6} | {'Time'}")
    print("-" * 73)

    t0 = time.time()
    r_succ = r_red = r_wrong = r_eps = 0

    for update in range(1, cfg.exec_updates + 1):
        frac = (update - 1) / max(1, cfg.exec_updates - 1)
        ent_coef = 0.025 + (0.005 - 0.025) * frac

        # Smoothly phase out same-room curriculum by 35% of training
        if frac < 0.25:
            env.curriculum_same_prob = 0.5
        elif frac < 0.45:
            env.curriculum_same_prob = 0.5 * (1.0 - (frac - 0.25) / 0.20)
        else:
            env.curriculum_same_prob = 0.0

        buf_rg = torch.zeros((T, B, 5, 5, 5), device=device)
        buf_rv = torch.zeros((T, B, EXEC16_VEC_DIM), device=device)
        buf_cv = torch.zeros((T, B, EXEC16_VEC_DIM + 4), device=device)
        buf_acts = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_logp = torch.zeros((T, B), device=device)
        buf_vals = torch.zeros((T, B), device=device)
        buf_rews = torch.zeros((T, B), device=device)
        buf_dones = torch.zeros((T, B), dtype=torch.bool, device=device)

        executor.eval()
        with torch.no_grad():
            for t in range(T):
                rg, rv, cv = env.get_obs()
                act, lp, _ = executor.act(rg, rv)
                val = executor.value(rg, cv)
                rew, done, info = env.step(act)

                buf_rg[t] = rg
                buf_rv[t] = rv
                buf_cv[t] = cv
                buf_acts[t] = act
                buf_logp[t] = lp
                buf_vals[t] = val
                buf_rews[t] = rew
                buf_dones[t] = done

                if done.any():
                    r_succ += int(info["reached_target"].sum().item())
                    r_red += int(info["hit_red"].sum().item())
                    r_wrong += int(info["hit_wrong"].sum().item())
                    r_eps += int(done.sum().item())

            next_rg, _, next_cv = env.get_obs()
            next_val = executor.value(next_rg, next_cv)

        adv = torch.zeros((T, B), device=device)
        last_gae = torch.zeros((B,), device=device)
        for t in reversed(range(T)):
            non_term = (~buf_dones[t]).float()
            nv = next_val if t == T - 1 else buf_vals[t + 1]
            delta = buf_rews[t] + 0.985 * nv * non_term - buf_vals[t]
            last_gae = delta + 0.985 * 0.95 * non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_vals

        flat_rg = buf_rg.reshape(T * B, 5, 5, 5)
        flat_rv = buf_rv.reshape(T * B, EXEC16_VEC_DIM)
        flat_cv = buf_cv.reshape(T * B, EXEC16_VEC_DIM + 4)
        flat_acts = buf_acts.reshape(T * B)
        flat_logp = buf_logp.reshape(T * B)
        flat_adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(T * B)
        flat_ret = returns.reshape(T * B)

        executor.train()
        for _ in range(3):
            perm = torch.randperm(T * B, device=device)
            for start in range(0, T * B, mb_size):
                mb = perm[start : start + mb_size]
                _, lp_new, ent = executor.act(flat_rg[mb], flat_rv[mb], action=flat_acts[mb])
                vals_new = executor.value(flat_rg[mb], flat_cv[mb])

                ratio = (lp_new - flat_logp[mb]).exp()
                pg1 = -flat_adv[mb] * ratio
                pg2 = -flat_adv[mb] * ratio.clamp(0.8, 1.2)
                loss = (
                    torch.maximum(pg1, pg2).mean()
                    + 0.5 * ((vals_new - flat_ret[mb]) ** 2).mean()
                    - ent_coef * ent.mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(executor.parameters(), 1.0)
                opt.step()

        if update % 20 == 0 or update == cfg.exec_updates:
            el = time.time() - t0
            fps = int((update * B * T) / max(el, 1e-6))
            print(
                f"{f'{update}/{cfg.exec_updates}':<10} | "
                f"{100.0*r_succ/max(1, r_eps):6.1f}%  | "
                f"{100.0*r_red/max(1, r_eps):5.1f}%  | "
                f"{100.0*r_wrong/max(1, r_eps):6.1f}%  | "
                f"{env.curriculum_same_prob:5.2f}  | {fps:6d} | {el:5.1f}s"
            )
            r_succ = r_red = r_wrong = r_eps = 0

    return executor