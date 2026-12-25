import time
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from src.core.config import MorphologyConfig
from src.v4_morphology.agents_morph import MorphReceiver, MorphSender


class MissionGrid2D:
    fwd_vecs: torch.Tensor
    right_vecs: torch.Tensor
    walls: torch.Tensor
    gate_pos: torch.Tensor
    gate_phase: torch.Tensor
    obj_pos: torch.Tensor
    obj_attrs: torch.Tensor
    obj_perm: torch.Tensor
    target_slot_oh: torch.Tensor
    mission: torch.Tensor
    decoded_probs: torch.Tensor
    agent_pos: torch.Tensor
    agent_dir: torch.Tensor
    steps: torch.Tensor
    dist_map: torch.Tensor
    prev_dist: torch.Tensor

    def __init__(
        self,
        cfg: MorphologyConfig,
        sender: MorphSender,
        receiver: MorphReceiver,
        device: torch.device,
        num_envs: int | None = None,
    ):
        self.cfg = cfg
        self.sender = sender
        self.receiver = receiver
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.exec_num_envs
        self.G = 7

        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )

        self.walls = torch.zeros((self.B, 7, 7), dtype=torch.bool, device=device)
        self.gate_pos = torch.zeros((self.B, 2, 2), dtype=torch.long, device=device)
        self.gate_phase = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.obj_pos = torch.zeros((self.B, 3, 2), dtype=torch.long, device=device)
        self.obj_attrs = torch.zeros((self.B, 3, 5), dtype=torch.long, device=device)
        self.obj_perm = torch.zeros((self.B, 3), dtype=torch.long, device=device)
        self.target_slot_oh = torch.zeros((self.B, 3), device=device)
        self.mission = torch.zeros((self.B, 5), dtype=torch.long, device=device)
        self.decoded_probs = torch.zeros((self.B, cfg.total_input_dim), device=device)
        self.agent_pos = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.dist_map = torch.full((self.B, 7, 7), 99.0, device=device)
        self.prev_dist = torch.zeros((self.B,), device=device)

        self.reset_all()

    @staticmethod
    def _pos_to_sector(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        is_south = y > 3
        is_east = x > 3
        return 1 + is_south.long() * 2 + is_east.long()

    @staticmethod
    def phase_to_light(phase: torch.Tensor) -> torch.Tensor:
        return torch.where(
            phase < 4,
            torch.zeros_like(phase),
            torch.where(phase < 6, torch.ones_like(phase), torch.full_like(phase, 2)),
        )

    def reset_all(self):
        self.reset_envs(torch.ones((self.B,), dtype=torch.bool, device=self.device))

    def _compute_bfs(self, idx: torch.Tensor) -> torch.Tensor:
        K = idx.numel()
        b_k = torch.arange(K, device=self.device)
        blocked = self.walls[idx].clone()
        lights = self.phase_to_light(self.gate_phase[idx])
        for gi in range(2):
            is_red = lights[:, gi] == 2
            if is_red.any():
                blocked[b_k[is_red], self.gate_pos[idx[is_red], gi, 0], self.gate_pos[idx[is_red], gi, 1]] = True
        for oi in (1, 2):
            blocked[b_k, self.obj_pos[idx, oi, 0], self.obj_pos[idx, oi, 1]] = True

        passable = ~blocked
        dist = torch.full((K, 7, 7), 99.0, device=self.device)
        dist[b_k, self.obj_pos[idx, 0, 0], self.obj_pos[idx, 0, 1]] = 0.0
        for _ in range(14):
            up = F.pad(dist[:, :-1, :], (0, 0, 1, 0), value=99.0)
            down = F.pad(dist[:, 1:, :], (0, 0, 0, 1), value=99.0)
            left = F.pad(dist[:, :, :-1], (1, 0, 0, 0), value=99.0)
            right = F.pad(dist[:, :, 1:], (0, 1, 0, 0), value=99.0)
            nbr = torch.minimum(torch.minimum(up, down), torch.minimum(left, right)) + 1.0
            dist = torch.where(passable, torch.minimum(dist, nbr), 99.0)
        return dist

    @torch.no_grad()
    def reset_envs(self, mask: torch.Tensor):
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        K = idx.numel()
        if K == 0:
            return
        b_k = torch.arange(K, device=self.device)

        w = torch.ones((K, 7, 7), dtype=torch.bool, device=self.device)
        w[:, 1:-1, 1:-1] = False
        w[:, 3, 1:-1] = True

        g1_col = torch.randint(1, 3, (K,), device=self.device)
        g2_col = torch.randint(4, 6, (K,), device=self.device)
        w[b_k, 3, g1_col] = False
        w[b_k, 3, g2_col] = False

        gpos = torch.zeros((K, 2, 2), dtype=torch.long, device=self.device)
        gpos[:, 0, 0], gpos[:, 0, 1] = 3, g1_col
        gpos[:, 1, 0], gpos[:, 1, 1] = 3, g2_col

        cand_cells = torch.tensor(
            [[1, 1], [1, 2], [1, 4], [1, 5], [5, 1], [5, 2], [5, 4], [5, 5]],
            dtype=torch.long,
            device=self.device,
        )
        perm = torch.rand((K, 8), device=self.device).argsort(dim=-1)
        opos = cand_cells[perm[:, :3]]
        apos = cand_cells[perm[:, 3]]

        dims = self.cfg.attr_dims
        oattrs = torch.zeros((K, 3, 5), dtype=torch.long, device=self.device)
        for oi in range(3):
            oattrs[:, oi, 0] = torch.randint(0, dims[0], (K,), device=self.device)
            oattrs[:, oi, 1] = torch.randint(0, dims[1], (K,), device=self.device)
            oattrs[:, oi, 2] = torch.randint(1, dims[2], (K,), device=self.device)
            oattrs[:, oi, 4] = self._pos_to_sector(opos[:, oi, 0], opos[:, oi, 1])

        for oi in (1, 2):
            same = (oattrs[:, oi, 0] == oattrs[:, 0, 0]) & (oattrs[:, oi, 1] == oattrs[:, 0, 1])
            oattrs[same, oi, 0] = (oattrs[same, 0, 0] + oi) % dims[0]

        mission = oattrs[:, 0].clone()
        mission[:, 3] = torch.randint(0, dims[3], (K,), device=self.device)
        omit_cond = torch.rand((K,), device=self.device) < 0.25
        omit_sec = torch.rand((K,), device=self.device) < 0.25
        mission[omit_cond, 2] = 0
        mission[omit_sec, 4] = 0

        self.sender.eval()
        self.receiver.eval()
        w_oh, _, w_act, _, _ = self.sender(mission, eval_mode=True)
        logits_list, _ = self.receiver(w_oh, w_act)
        dec_p = torch.cat([F.softmax(lg, dim=-1) for lg in logits_list], dim=-1)

        p1 = torch.randint(0, 10, (K,), device=self.device)
        p2 = (p1 + 5) % 10

        # Shuffle object observation order so Executor cannot cheat by index 0
        operm = torch.rand((K, 3), device=self.device).argsort(dim=-1)
        self.obj_perm[idx] = operm
        self.target_slot_oh[idx] = (operm == 0).float()

        self.walls[idx] = w
        self.gate_pos[idx] = gpos
        self.gate_phase[idx] = torch.stack([p1, p2], dim=-1)
        self.obj_pos[idx] = opos
        self.obj_attrs[idx] = oattrs
        self.mission[idx] = mission
        self.decoded_probs[idx] = dec_p
        self.agent_pos[idx] = apos
        self.agent_dir[idx] = torch.randint(0, 4, (K,), device=self.device)
        self.steps[idx] = 0

        d = self._compute_bfs(idx)
        self.dist_map[idx] = d
        self.prev_dist[idx] = d[b_k, apos[:, 0], apos[:, 1]]

    def _rel_ego_coords(self, pt: torch.Tensor) -> torch.Tensor:
        fwd = self.fwd_vecs[self.agent_dir]
        right = self.right_vecs[self.agent_dir]
        dy = pt[:, 0] - self.agent_pos[:, 0]
        dx = pt[:, 1] - self.agent_pos[:, 1]
        return torch.stack(
            [
                (dy * fwd[:, 0] + dx * fwd[:, 1]).float() / 6.0,
                (dy * right[:, 0] + dx * right[:, 1]).float() / 6.0,
            ],
            dim=-1,
        )

    def get_obs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        b_idx = torch.arange(self.B, device=self.device)
        lights = self.phase_to_light(self.gate_phase)
        fwd = self.fwd_vecs[self.agent_dir]
        front_pos = self.agent_pos + fwd
        fy, fx = front_pos[:, 0], front_pos[:, 1]
        front_wall = self.walls[b_idx, fy, fx].float()

        front_g = torch.zeros((self.B,), device=self.device)
        front_r = torch.zeros((self.B,), device=self.device)
        for gi in range(2):
            is_fg = (fy == self.gate_pos[:, gi, 0]) & (fx == self.gate_pos[:, gi, 1])
            front_g = front_g + (is_fg & (lights[:, gi] != 2)).float()
            front_r = front_r + (is_fg & (lights[:, gi] == 2)).float()

        shuf_pos = self.obj_pos[b_idx.unsqueeze(-1), self.obj_perm]
        shuf_attrs = self.obj_attrs[b_idx.unsqueeze(-1), self.obj_perm]

        dims = self.cfg.attr_dims
        o0 = dims[0]
        o1 = o0 + dims[1]
        o2 = o1 + dims[2]
        o3 = o2 + dims[3]
        dec_ent = self.decoded_probs[:, :o0]
        dec_sig = self.decoded_probs[:, o0:o1]
        dec_cond = self.decoded_probs[:, o1:o2]
        dec_sec = self.decoded_probs[:, o3:]

        obj_feats = []
        for oi in range(3):
            ent_oh = F.one_hot(shuf_attrs[:, oi, 0], dims[0]).float()
            sig_oh = F.one_hot(shuf_attrs[:, oi, 1], dims[1]).float()
            cond_oh = F.one_hot(shuf_attrs[:, oi, 2], dims[2]).float()
            sec_oh = F.one_hot(shuf_attrs[:, oi, 4], dims[4]).float()
            # Explicit match scores between MorphReceiver's decoded language and visible object
            m_ent = (dec_ent * ent_oh).sum(dim=-1, keepdim=True)
            m_sig = (dec_sig * sig_oh).sum(dim=-1, keepdim=True)
            m_cond = (dec_cond * cond_oh).sum(dim=-1, keepdim=True) + dec_cond[:, 0:1]
            m_sec = (dec_sec * sec_oh).sum(dim=-1, keepdim=True) + dec_sec[:, 0:1]
            obj_feats.append(
                torch.cat(
                    [
                        self._rel_ego_coords(shuf_pos[:, oi]),
                        ent_oh,
                        sig_oh,
                        cond_oh,
                        sec_oh,
                        m_ent,
                        m_sig,
                        m_cond,
                        m_sec,
                    ],
                    dim=-1,
                )
            )

        obs = torch.cat(
            [
                self.decoded_probs,
                self._rel_ego_coords(self.gate_pos[:, 0]),
                self._rel_ego_coords(self.gate_pos[:, 1]),
                torch.stack([front_wall, front_g, front_r], dim=-1),
                *obj_feats,
            ],
            dim=-1,
        )
        critic_obs = torch.cat([obs, self.target_slot_oh], dim=-1)
        return obs, critic_obs

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        is_left = actions == 0
        is_fwd = actions == 1
        is_right = actions == 2

        new_dir = torch.where(is_left, (self.agent_dir - 1) % 4, self.agent_dir)
        new_dir = torch.where(is_right, (new_dir + 1) % 4, new_dir)

        fwd = self.fwd_vecs[new_dir]
        cand_pos = torch.where(is_fwd.unsqueeze(-1), self.agent_pos + fwd, self.agent_pos)

        b_idx = torch.arange(self.B, device=self.device)
        hit_wall = is_fwd & self.walls[b_idx, cand_pos[:, 0], cand_pos[:, 1]]
        new_pos = torch.where(hit_wall.unsqueeze(-1), self.agent_pos, cand_pos)

        self.agent_dir = new_dir
        self.agent_pos = new_pos
        self.steps = self.steps + 1

        old_lights = self.phase_to_light(self.gate_phase)
        hit_red = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        for gi in range(2):
            on_g = (new_pos[:, 0] == self.gate_pos[:, gi, 0]) & (new_pos[:, 1] == self.gate_pos[:, gi, 1])
            hit_red = hit_red | (on_g & (old_lights[:, gi] == 2))

        reached_target = (new_pos[:, 0] == self.obj_pos[:, 0, 0]) & (new_pos[:, 1] == self.obj_pos[:, 0, 1])
        hit_wrong = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        for oi in (1, 2):
            hit_wrong = hit_wrong | ((new_pos[:, 0] == self.obj_pos[:, oi, 0]) & (new_pos[:, 1] == self.obj_pos[:, oi, 1]))

        timeout = (
            (self.steps >= self.cfg.exec_max_steps)
            & (~reached_target)
            & (~hit_red)
            & (~hit_wrong)
        )
        done = reached_target | hit_red | hit_wrong | timeout

        curr_dist = self.dist_map[b_idx, new_pos[:, 0], new_pos[:, 1]]
        curr_dist = torch.where(reached_target, torch.zeros_like(curr_dist), curr_dist)
        shaping = torch.where(
            hit_red | hit_wrong | (self.prev_dist > 50.0) | (curr_dist > 50.0),
            torch.zeros_like(curr_dist),
            0.20 * (self.prev_dist - curr_dist),
        )

        reward = (
            -0.02
            - 0.05 * hit_wall.float()
            + shaping
            + 2.5 * reached_target.float()
            - 1.5 * hit_red.float()
            - 1.5 * hit_wrong.float()
        )

        info = {
            "reached_target": reached_target,
            "hit_red": hit_red,
            "hit_wrong": hit_wrong,
            "timeout": timeout,
        }

        self.gate_phase = (self.gate_phase + 1) % 10
        new_lights = self.phase_to_light(self.gate_phase)
        red_changed = ((old_lights == 2) != (new_lights == 2)).any(dim=-1)
        bfs_idx = ((~done) & red_changed).nonzero(as_tuple=False).squeeze(-1)
        if bfs_idx.numel() > 0:
            self.dist_map[bfs_idx] = self._compute_bfs(bfs_idx)

        alive_idx = (~done).nonzero(as_tuple=False).squeeze(-1)
        if alive_idx.numel() > 0:
            self.prev_dist[alive_idx] = self.dist_map[
                alive_idx, self.agent_pos[alive_idx, 0], self.agent_pos[alive_idx, 1]
            ]

        if done.any():
            self.reset_envs(done)

        return reward, done, info


class Executor2D(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def act(self, obs: torch.Tensor, action: torch.Tensor | None = None, eval_mode: bool = False):
        logits = self.actor(obs)
        dist = Categorical(logits=logits)
        if action is not None:
            act = action
        elif eval_mode:
            act = logits.argmax(dim=-1)
        else:
            act = dist.sample()
        return act, dist.log_prob(act), dist.entropy()

    def value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs).squeeze(-1)


def compute_exec_obs_dim(cfg: MorphologyConfig) -> int:
    d = cfg.attr_dims
    per_obj = 2 + d[0] + d[1] + d[2] + d[4] + 4
    return cfg.total_input_dim + 4 + 3 + 3 * per_obj


def train_executor_2d(
    sender: MorphSender,
    receiver: MorphReceiver,
    cfg: MorphologyConfig,
    device: torch.device,
) -> Executor2D:
    env = MissionGrid2D(cfg, sender, receiver, device)
    obs_dim = compute_exec_obs_dim(cfg)
    executor = Executor2D(obs_dim, cfg.hidden_dim).to(device)
    opt = torch.optim.AdamW(executor.parameters(), lr=cfg.exec_lr)

    B = cfg.exec_num_envs
    T = cfg.exec_max_steps
    mb_size = (B * T) // 4

    print(f"\nStage 2: Grounded 2D Mission Execution PPO ({B} parallel envs on {device})\n")
    print(f"{'Update':<10} | {'Success':<8} | {'RedHit':<7} | {'WrongObj':<8} | {'FPS':<6} | {'Time'}")
    print("-" * 64)

    t0 = time.time()
    r_succ, r_red, r_wrong, r_eps = 0, 0, 0, 0

    for update in range(1, cfg.exec_updates + 1):
        buf_obs = torch.zeros((T, B, obs_dim), device=device)
        buf_cobs = torch.zeros((T, B, obs_dim + 3), device=device)
        buf_acts = torch.zeros((T, B), dtype=torch.long, device=device)
        buf_logp = torch.zeros((T, B), device=device)
        buf_vals = torch.zeros((T, B), device=device)
        buf_rews = torch.zeros((T, B), device=device)
        buf_dones = torch.zeros((T, B), dtype=torch.bool, device=device)

        executor.eval()
        with torch.no_grad():
            for t in range(T):
                obs, cobs = env.get_obs()
                act, lp, _ = executor.act(obs)
                val = executor.value(cobs)
                rew, done, info = env.step(act)

                buf_obs[t] = obs
                buf_cobs[t] = cobs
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

            _, next_cobs = env.get_obs()
            next_val = executor.value(next_cobs)

        adv = torch.zeros((T, B), device=device)
        last_gae = torch.zeros((B,), device=device)
        for t in reversed(range(T)):
            non_term = (~buf_dones[t]).float()
            nv = next_val if t == T - 1 else buf_vals[t + 1]
            delta = buf_rews[t] + 0.98 * nv * non_term - buf_vals[t]
            last_gae = delta + 0.98 * 0.95 * non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_vals

        flat_obs = buf_obs.reshape(T * B, obs_dim)
        flat_cobs = buf_cobs.reshape(T * B, obs_dim + 3)
        flat_acts = buf_acts.reshape(T * B)
        flat_logp = buf_logp.reshape(T * B)
        flat_adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(T * B)
        flat_ret = returns.reshape(T * B)

        executor.train()
        for _ in range(4):
            perm = torch.randperm(T * B, device=device)
            for start in range(0, T * B, mb_size):
                mb = perm[start : start + mb_size]
                _, lp_new, ent = executor.act(flat_obs[mb], action=flat_acts[mb])
                vals_new = executor.value(flat_cobs[mb])

                ratio = (lp_new - flat_logp[mb]).exp()
                pg1 = -flat_adv[mb] * ratio
                pg2 = -flat_adv[mb] * ratio.clamp(0.8, 1.2)
                loss = (
                    torch.maximum(pg1, pg2).mean()
                    + 0.5 * ((vals_new - flat_ret[mb]) ** 2).mean()
                    - 0.01 * ent.mean()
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
                f"{100.0*r_wrong/max(1, r_eps):6.1f}%  | {fps:6d} | {el:5.1f}s"
            )
            r_succ = r_red = r_wrong = r_eps = 0

    return executor