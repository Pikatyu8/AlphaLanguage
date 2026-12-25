from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.core.config import EpisodicConfig
from src.v7_episodic.listener import StoryListener
from src.v7_episodic.story_engine import (
    CONDITIONS,
    ENTITIES,
    SIGNALS,
    render_stories_to_ids,
    sample_incidents,
)


class StationGrid16:
    fwd_vecs: torch.Tensor
    right_vecs: torch.Tensor
    gate_coords: torch.Tensor
    room_cells: List[torch.Tensor]
    walls: torch.Tensor
    gate_phase: torch.Tensor
    obj_pos: torch.Tensor
    obj_attrs: torch.Tensor
    obj_perm: torch.Tensor
    target_slot_oh: torch.Tensor
    decoded_probs: torch.Tensor
    story_ids: torch.Tensor
    eng_texts: List[str]
    agent_pos: torch.Tensor
    agent_dir: torch.Tensor
    steps: torch.Tensor
    dist_map: torch.Tensor
    prev_dist: torch.Tensor

    def __init__(
        self,
        cfg: EpisodicConfig,
        listener: StoryListener,
        word_to_id: Dict[str, int],
        device: torch.device,
        num_envs: int | None = None,
    ):
        self.cfg = cfg
        self.listener = listener
        self.word_to_id = word_to_id
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.exec_num_envs
        self.G = cfg.grid_size
        # 0.0 during evaluation (always spawn in a non-target room); raised in early PPO
        self.curriculum_same_prob: float = 0.0

        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )
        self.gate_coords = torch.tensor(
            [[4, 8], [12, 8], [8, 4], [8, 12]], dtype=torch.long, device=device
        )

        self.room_cells = [
            torch.tensor([[y, x] for y in range(2, 7) for x in range(2, 7) if (y, x) != (4, 4)], device=device),
            torch.tensor([[y, x] for y in range(2, 7) for x in range(10, 14) if (y, x) != (4, 11)], device=device),
            torch.tensor([[y, x] for y in range(10, 14) for x in range(2, 7) if (y, x) != (11, 4)], device=device),
            torch.tensor([[y, x] for y in range(10, 14) for x in range(10, 14) if (y, x) != (11, 11)], device=device),
        ]

        self.walls = torch.zeros((self.B, self.G, self.G), dtype=torch.bool, device=device)
        self.gate_phase = torch.zeros((self.B, 4), dtype=torch.long, device=device)
        self.obj_pos = torch.zeros((self.B, 4, 2), dtype=torch.long, device=device)
        self.obj_attrs = torch.zeros((self.B, 4, 4), dtype=torch.long, device=device)
        self.obj_perm = torch.zeros((self.B, 4), dtype=torch.long, device=device)
        self.target_slot_oh = torch.zeros((self.B, 4), device=device)
        self.decoded_probs = torch.zeros((self.B, 24), device=device)
        self.story_ids = torch.zeros((self.B, cfg.max_story_len), dtype=torch.long, device=device)
        self.eng_texts = [""] * self.B
        self.agent_pos = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.dist_map = torch.full((self.B, self.G, self.G), 99.0, device=device)
        self.prev_dist = torch.zeros((self.B,), device=device)

        self.reset_all()

    @staticmethod
    def _pos_to_sector(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return (y > 8).long() * 2 + (x > 8).long()

    @staticmethod
    def phase_to_light(phase: torch.Tensor) -> torch.Tensor:
        return torch.where(
            phase < 5,
            torch.zeros_like(phase),
            torch.where(phase < 7, torch.ones_like(phase), torch.full_like(phase, 2)),
        )

    def reset_all(self):
        self.reset_envs(torch.ones((self.B,), dtype=torch.bool, device=self.device))

    def _compute_bfs(self, idx: torch.Tensor) -> torch.Tensor:
        K = idx.numel()
        b_k = torch.arange(K, device=self.device)
        blocked = self.walls[idx].clone()
        lights = self.phase_to_light(self.gate_phase[idx])

        for gi in range(4):
            is_red = lights[:, gi] == 2
            if is_red.any():
                gy, gx = int(self.gate_coords[gi, 0].item()), int(self.gate_coords[gi, 1].item())
                blocked[b_k[is_red], gy, gx] = True

        for oi in (1, 2, 3):
            blocked[b_k, self.obj_pos[idx, oi, 0], self.obj_pos[idx, oi, 1]] = True

        passable = ~blocked
        dist = torch.full((K, self.G, self.G), 99.0, device=self.device)
        dist[b_k, self.obj_pos[idx, 0, 0], self.obj_pos[idx, 0, 1]] = 0.0
        for _ in range(26):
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

        w = torch.ones((K, self.G, self.G), dtype=torch.bool, device=self.device)
        w[:, 1:-1, 1:-1] = False
        w[:, 8, 1:-1] = True
        w[:, 1:-1, 8] = True
        for gi in range(4):
            w[:, self.gate_coords[gi, 0], self.gate_coords[gi, 1]] = False

        pillars = [(4, 4), (4, 11), (11, 4), (11, 11)]
        for py, px in pillars:
            has_p = torch.rand((K,), device=self.device) < 0.5
            w[b_k[has_p], py, px] = True

        inc = sample_incidents(K, self.device)
        s_ids, e_txts = render_stories_to_ids(inc, self.word_to_id, self.cfg.max_story_len, self.device)
        self.listener.eval()
        dec_p = self.listener.decode_rescue_probs(s_ids)

        tgt_sec = inc["tgt_sec"]
        opos = torch.zeros((K, 4, 2), dtype=torch.long, device=self.device)
        oattrs = torch.zeros((K, 4, 4), dtype=torch.long, device=self.device)

        for r in range(4):
            cells = self.room_cells[r]
            pick = cells[torch.randint(0, cells.size(0), (K,), device=self.device)]
            room_slot = torch.where(
                tgt_sec == r,
                torch.zeros_like(tgt_sec),
                1 + (r - tgt_sec - 1) % 4,
            )
            opos[b_k, room_slot] = pick
            oattrs[b_k, room_slot, 3] = r

        oattrs[:, 0, 0] = inc["tgt_ent"]
        oattrs[:, 0, 1] = inc["tgt_sig"]
        oattrs[:, 0, 2] = inc["tgt_cond"]
        oattrs[:, 0, 3] = tgt_sec

        for oi in (1, 2, 3):
            oattrs[:, oi, 0] = torch.randint(0, len(ENTITIES), (K,), device=self.device)
            oattrs[:, oi, 1] = torch.randint(0, len(SIGNALS), (K,), device=self.device)
            oattrs[:, oi, 2] = torch.randint(0, len(CONDITIONS), (K,), device=self.device)
            same = (oattrs[:, oi, 0] == oattrs[:, 0, 0]) & (oattrs[:, oi, 1] == oattrs[:, 0, 1])
            oattrs[same, oi, 0] = (oattrs[same, 0, 0] + oi) % len(ENTITIES)

        # Curriculum: spawn in target room with probability curriculum_same_prob during early PPO
        spawn_same = torch.rand((K,), device=self.device) < self.curriculum_same_prob
        other_room = (tgt_sec + torch.randint(1, 4, (K,), device=self.device)) % 4
        a_room = torch.where(spawn_same, tgt_sec, other_room)

        apos = torch.zeros((K, 2), dtype=torch.long, device=self.device)
        for r in range(4):
            rm = a_room == r
            if rm.any():
                cells = self.room_cells[r]
                n_c = cells.size(0)
                rn = int(rm.sum().item())
                c_idx = torch.randint(0, n_c, (rn,), device=self.device)
                pick = cells[c_idx]
                for _ in range(4):
                    clash = torch.zeros((rn,), dtype=torch.bool, device=self.device)
                    for oi in range(4):
                        clash = clash | (
                            (pick[:, 0] == opos[rm, oi, 0]) & (pick[:, 1] == opos[rm, oi, 1])
                        )
                    if not clash.any():
                        break
                    c_idx = torch.where(clash, (c_idx + 1) % n_c, c_idx)
                    pick = cells[c_idx]
                apos[rm] = pick

        p0 = torch.randint(0, 12, (K,), device=self.device)
        p_perp = (p0 + 6) % 12
        gphase = torch.stack([p0, p0, p_perp, p_perp], dim=-1)

        operm = torch.rand((K, 4), device=self.device).argsort(dim=-1)
        self.obj_perm[idx] = operm
        self.target_slot_oh[idx] = (operm == 0).float()

        self.walls[idx] = w
        self.gate_phase[idx] = gphase
        self.obj_pos[idx] = opos
        self.obj_attrs[idx] = oattrs
        self.decoded_probs[idx] = dec_p
        self.story_ids[idx] = s_ids
        idx_cpu = idx.cpu().tolist()
        for k_i, env_i in enumerate(idx_cpu):
            self.eng_texts[env_i] = e_txts[k_i]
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
                (dy * fwd[:, 0] + dx * fwd[:, 1]).float() / 15.0,
                (dy * right[:, 0] + dx * right[:, 1]).float() / 15.0,
            ],
            dim=-1,
        )

    def _extract_local_grid(self) -> torch.Tensor:
        world = torch.zeros((self.B, 5, self.G, self.G), device=self.device)
        world[:, 0] = self.walls.float()
        b_idx = torch.arange(self.B, device=self.device)
        lights = self.phase_to_light(self.gate_phase)

        for gi in range(4):
            gy, gx = int(self.gate_coords[gi, 0].item()), int(self.gate_coords[gi, 1].item())
            world[:, 1, gy, gx] = 1.0
            is_red = lights[:, gi] == 2
            world[b_idx[~is_red], 2, gy, gx] = 1.0
            world[b_idx[is_red], 3, gy, gx] = 1.0

        for oi in range(4):
            world[b_idx, 4, self.obj_pos[:, oi, 0], self.obj_pos[:, oi, 1]] = 1.0

        offs = torch.arange(-2, 3, device=self.device)
        ey, ex = torch.meshgrid(offs, offs, indexing="ij")
        fwd = self.fwd_vecs[self.agent_dir]
        right = self.right_vecs[self.agent_dir]

        wy = self.agent_pos[:, 0].view(-1, 1, 1) + (-ey).unsqueeze(0) * fwd[:, 0].view(-1, 1, 1) + ex.unsqueeze(0) * right[:, 0].view(-1, 1, 1)
        wx = self.agent_pos[:, 1].view(-1, 1, 1) + (-ey).unsqueeze(0) * fwd[:, 1].view(-1, 1, 1) + ex.unsqueeze(0) * right[:, 1].view(-1, 1, 1)
        oob = (wy < 0) | (wy >= self.G) | (wx < 0) | (wx >= self.G)
        wy_c = wy.clamp(0, self.G - 1)
        wx_c = wx.clamp(0, self.G - 1)

        b_grid = b_idx.view(-1, 1, 1)
        patch = world.permute(0, 2, 3, 1)[b_grid, wy_c, wx_c].permute(0, 3, 1, 2).contiguous()
        if oob.any():
            fill = torch.zeros_like(patch)
            fill[:, 0] = 1.0
            patch = torch.where(oob.unsqueeze(1).expand(-1, 5, -1, -1), fill, patch)
        return patch

    def get_obs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_idx = torch.arange(self.B, device=self.device)
        lights = self.phase_to_light(self.gate_phase)
        fwd = self.fwd_vecs[self.agent_dir]
        front_pos = self.agent_pos + fwd
        fy, fx = front_pos[:, 0], front_pos[:, 1]
        front_wall = self.walls[b_idx, fy, fx].float()

        front_g = torch.zeros((self.B,), device=self.device)
        front_r = torch.zeros((self.B,), device=self.device)
        rel_gates = []
        for gi in range(4):
            gp = self.gate_coords[gi].unsqueeze(0).expand(self.B, -1)
            rel_gates.append(self._rel_ego_coords(gp))
            is_fg = (fy == gp[:, 0]) & (fx == gp[:, 1])
            front_g = front_g + (is_fg & (lights[:, gi] != 2)).float()
            front_r = front_r + (is_fg & (lights[:, gi] == 2)).float()

        # Station traffic dashboard: which of the 4 airlocks are currently Red (no target leak)
        gate_is_red = (lights == 2).float()

        shuf_pos = self.obj_pos[b_idx.unsqueeze(-1), self.obj_perm]
        shuf_attrs = self.obj_attrs[b_idx.unsqueeze(-1), self.obj_perm]

        front_objs = torch.stack(
            [
                ((fy == shuf_pos[:, oi, 0]) & (fx == shuf_pos[:, oi, 1])).float()
                for oi in range(4)
            ],
            dim=-1,
        )

        dec_ent = self.decoded_probs[:, :8]
        dec_sig = self.decoded_probs[:, 8:14]
        dec_cond = self.decoded_probs[:, 14:20]
        dec_sec = self.decoded_probs[:, 20:24]

        obj_feats = []
        for oi in range(4):
            ent_oh = F.one_hot(shuf_attrs[:, oi, 0], 8).float()
            sig_oh = F.one_hot(shuf_attrs[:, oi, 1], 6).float()
            cond_oh = F.one_hot(shuf_attrs[:, oi, 2], 6).float()
            sec_oh = F.one_hot(shuf_attrs[:, oi, 3], 4).float()
            m_ent = (dec_ent * ent_oh).sum(dim=-1, keepdim=True)
            m_sig = (dec_sig * sig_oh).sum(dim=-1, keepdim=True)
            m_cond = (dec_cond * cond_oh).sum(dim=-1, keepdim=True)
            m_sec = (dec_sec * sec_oh).sum(dim=-1, keepdim=True)
            m_tot = m_ent * m_sig * m_cond * m_sec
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
                        m_tot,
                    ],
                    dim=-1,
                )
            )

        agent_sec_oh = F.one_hot(self._pos_to_sector(self.agent_pos[:, 0], self.agent_pos[:, 1]), 4).float()
        r_vec = torch.cat(
            [
                self.decoded_probs,
                agent_sec_oh,
                *rel_gates,
                gate_is_red,
                torch.stack([front_wall, front_g, front_r], dim=-1),
                front_objs,
                *obj_feats,
            ],
            dim=-1,
        )
        r_grid = self._extract_local_grid()
        c_vec = torch.cat([r_vec, self.target_slot_oh], dim=-1)
        return r_grid, r_vec, c_vec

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
        for gi in range(4):
            gy, gx = int(self.gate_coords[gi, 0].item()), int(self.gate_coords[gi, 1].item())
            on_g = (new_pos[:, 0] == gy) & (new_pos[:, 1] == gx)
            hit_red = hit_red | (on_g & (old_lights[:, gi] == 2))

        reached_target = (new_pos[:, 0] == self.obj_pos[:, 0, 0]) & (new_pos[:, 1] == self.obj_pos[:, 0, 1])
        hit_wrong = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        for oi in (1, 2, 3):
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
            0.30 * (self.prev_dist - curr_dist),
        )

        # Rebalanced penalties so hiding in a corner until timeout (-1.44) is worse than exploring (-0.6)
        reward = (
            -0.03
            - 0.05 * hit_wall.float()
            + shaping
            + 4.0 * reached_target.float()
            - 0.6 * hit_red.float()
            - 0.6 * hit_wrong.float()
        )
        info = {
            "reached_target": reached_target,
            "hit_red": hit_red,
            "hit_wrong": hit_wrong,
            "timeout": timeout,
        }

        self.gate_phase = (self.gate_phase + 1) % 12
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