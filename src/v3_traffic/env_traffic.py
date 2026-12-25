from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from src.core.config import TrafficWorldConfig


class TrafficGridWorld:
    fwd_vecs: torch.Tensor
    right_vecs: torch.Tensor
    walls: torch.Tensor
    gate_pos: torch.Tensor
    gate_phase: torch.Tensor
    station_pos: torch.Tensor
    target_station: torch.Tensor
    agent_pos: torch.Tensor
    agent_dir: torch.Tensor
    steps: torch.Tensor
    dist_map: torch.Tensor
    prev_dist: torch.Tensor

    def __init__(
        self,
        cfg: TrafficWorldConfig,
        device: torch.device,
        num_envs: int | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.num_envs
        self.G = cfg.grid_size

        # Directions: 0=N (-1,0), 1=E (0,1), 2=S (1,0), 3=W (0,-1)
        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )

        self.walls = torch.zeros((self.B, self.G, self.G), dtype=torch.bool, device=device)
        self.gate_pos = torch.zeros((self.B, 2, 2), dtype=torch.long, device=device)
        self.gate_phase = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.station_pos = torch.zeros((self.B, 2, 2), dtype=torch.long, device=device)
        self.target_station = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.agent_pos = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.dist_map = torch.full((self.B, self.G, self.G), 99.0, device=device)
        self.prev_dist = torch.zeros((self.B,), device=device)

        self.reset_all()

    def reset_all(self):
        mask = torch.ones((self.B,), dtype=torch.bool, device=self.device)
        self.reset_envs(mask)

    @staticmethod
    def phase_to_light(phase: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # 10-step cycle: 0..3 Green (0), 4..5 Amber (1), 6..9 Red (2)
        light = torch.where(
            phase < 4,
            torch.zeros_like(phase),
            torch.where(phase < 6, torch.ones_like(phase), torch.full_like(phase, 2)),
        )
        rem = torch.where(
            phase < 4,
            4 - phase,
            torch.where(phase < 6, 6 - phase, 10 - phase),
        ).float() / 4.0
        return light, rem

    def _compute_bfs(self, idx: torch.Tensor) -> torch.Tensor:
        K = idx.numel()
        b_k = torch.arange(K, device=self.device)

        walls_k = self.walls[idx]
        gpos_k = self.gate_pos[idx]
        gphase_k = self.gate_phase[idx]
        spos_k = self.station_pos[idx]
        tstat_k = self.target_station[idx]

        light_k, _ = self.phase_to_light(gphase_k)
        blocked = walls_k.clone()

        for gi in range(2):
            is_red = light_k[:, gi] == 2
            if is_red.any():
                blocked[b_k[is_red], gpos_k[is_red, gi, 0], gpos_k[is_red, gi, 1]] = True

        wrong_idx = 1 - tstat_k
        wy = spos_k[b_k, wrong_idx, 0]
        wx = spos_k[b_k, wrong_idx, 1]
        blocked[b_k, wy, wx] = True

        passable = ~blocked
        dist = torch.full((K, self.G, self.G), 99.0, device=self.device)
        ty = spos_k[b_k, tstat_k, 0]
        tx = spos_k[b_k, tstat_k, 1]
        dist[b_k, ty, tx] = 0.0

        for _ in range(12):
            up = F.pad(dist[:, :-1, :], (0, 0, 1, 0), value=99.0)
            down = F.pad(dist[:, 1:, :], (0, 0, 0, 1), value=99.0)
            left = F.pad(dist[:, :, :-1], (1, 0, 0, 0), value=99.0)
            right = F.pad(dist[:, :, 1:], (0, 1, 0, 0), value=99.0)
            nbr_min = torch.minimum(torch.minimum(up, down), torch.minimum(left, right)) + 1.0
            dist = torch.where(passable, torch.minimum(dist, nbr_min), 99.0)
        return dist

    def reset_envs(self, mask: torch.Tensor):
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        K = idx.numel()
        if K == 0:
            return
        b_k = torch.arange(K, device=self.device)

        w = torch.ones((K, self.G, self.G), dtype=torch.bool, device=self.device)
        w[:, 1:-1, 1:-1] = False
        w[:, 3, 1:-1] = True

        g1_col = torch.randint(1, 3, (K,), device=self.device)
        g2_col = torch.randint(4, 6, (K,), device=self.device)
        w[b_k, 3, g1_col] = False
        w[b_k, 3, g2_col] = False

        has_pillar = torch.rand((K,), device=self.device) < 0.5
        w[b_k[has_pillar], 4, 3] = True

        gpos = torch.zeros((K, 2, 2), dtype=torch.long, device=self.device)
        gpos[:, 0, 0] = 3
        gpos[:, 0, 1] = g1_col
        gpos[:, 1, 0] = 3
        gpos[:, 1, 1] = g2_col

        spos = torch.zeros((K, 2, 2), dtype=torch.long, device=self.device)
        spos[:, 0, 0] = 1
        spos[:, 0, 1] = torch.randint(1, 3, (K,), device=self.device)
        spos[:, 1, 0] = 1
        spos[:, 1, 1] = torch.randint(4, 6, (K,), device=self.device)

        ay = torch.randint(4, 6, (K,), device=self.device)
        ax = torch.randint(1, 6, (K,), device=self.device)
        on_pillar = (ay == 4) & (ax == 3) & has_pillar
        ay = torch.where(on_pillar, torch.full_like(ay, 5), ay)

        p1 = torch.randint(0, 10, (K,), device=self.device)
        p2 = (p1 + 5) % 10

        self.walls[idx] = w
        self.gate_pos[idx] = gpos
        self.gate_phase[idx] = torch.stack([p1, p2], dim=-1)
        self.station_pos[idx] = spos
        self.target_station[idx] = torch.randint(0, 2, (K,), device=self.device)
        self.agent_pos[idx] = torch.stack([ay, ax], dim=-1)
        self.agent_dir[idx] = torch.randint(0, 4, (K,), device=self.device)
        self.steps[idx] = 0

        d = self._compute_bfs(idx)
        self.dist_map[idx] = d
        self.prev_dist[idx] = d[b_k, ay, ax]

    def _build_receiver_world(self) -> torch.Tensor:
        # 8 channels: 0=wall, 1=gate1, 2=gate2, 3=station1, 4=station2, 5=Green, 6=Amber, 7=Red
        grid = torch.zeros((self.B, 8, self.G, self.G), device=self.device)
        grid[:, 0] = self.walls.float()
        b_idx = torch.arange(self.B, device=self.device)

        for si in range(2):
            grid[b_idx, 3 + si, self.station_pos[:, si, 0], self.station_pos[:, si, 1]] = 1.0

        lights, _ = self.phase_to_light(self.gate_phase)
        for gi in range(2):
            gy = self.gate_pos[:, gi, 0]
            gx = self.gate_pos[:, gi, 1]
            grid[b_idx, 1 + gi, gy, gx] = 1.0

            mdist = (self.agent_pos[:, 0] - gy).abs() + (self.agent_pos[:, 1] - gx).abs()
            near = mdist <= 1
            if near.any():
                nb = b_idx[near]
                grid[nb, 5 + lights[near, gi], gy[near], gx[near]] = 1.0

        return grid

    def _extract_egocentric_patch(self, world_grid: torch.Tensor, radius: int = 2) -> torch.Tensor:
        offs = torch.arange(-radius, radius + 1, device=self.device)
        ey, ex = torch.meshgrid(offs, offs, indexing="ij")

        fwd = self.fwd_vecs[self.agent_dir]
        right = self.right_vecs[self.agent_dir]

        wy = self.agent_pos[:, 0].view(-1, 1, 1) + (-ey).unsqueeze(0) * fwd[:, 0].view(-1, 1, 1) + ex.unsqueeze(0) * right[:, 0].view(-1, 1, 1)
        wx = self.agent_pos[:, 1].view(-1, 1, 1) + (-ey).unsqueeze(0) * fwd[:, 1].view(-1, 1, 1) + ex.unsqueeze(0) * right[:, 1].view(-1, 1, 1)

        oob = (wy < 0) | (wy >= self.G) | (wx < 0) | (wx >= self.G)
        wy_c = wy.clamp(0, self.G - 1)
        wx_c = wx.clamp(0, self.G - 1)

        b_idx = torch.arange(self.B, device=self.device).view(-1, 1, 1)
        C = world_grid.size(1)
        patch = world_grid.permute(0, 2, 3, 1)[b_idx, wy_c, wx_c].permute(0, 3, 1, 2).contiguous()

        if oob.any():
            oob_mask = oob.unsqueeze(1).expand(-1, C, -1, -1)
            wall_fill = torch.zeros_like(patch)
            wall_fill[:, 0] = 1.0
            patch = torch.where(oob_mask, wall_fill, patch)
        return patch

    def _rel_ego_coords(self, target_pos: torch.Tensor) -> torch.Tensor:
        fwd = self.fwd_vecs[self.agent_dir]
        right = self.right_vecs[self.agent_dir]
        dy = target_pos[:, 0] - self.agent_pos[:, 0]
        dx = target_pos[:, 1] - self.agent_pos[:, 1]
        rel_fwd = (dy * fwd[:, 0] + dx * fwd[:, 1]).float() / 6.0
        rel_right = (dy * right[:, 0] + dx * right[:, 1]).float() / 6.0
        return torch.stack([rel_fwd, rel_right], dim=-1)

    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lights, rem = self.phase_to_light(self.gate_phase)
        g1_oh = F.one_hot(lights[:, 0], num_classes=3).float()
        g2_oh = F.one_hot(lights[:, 1], num_classes=3).float()
        tgt_oh = F.one_hot(self.target_station, num_classes=2).float()
        sender_vec = torch.cat(
            [g1_oh, rem[:, 0:1], g2_oh, rem[:, 1:2], tgt_oh], dim=-1
        )

        # Receiver local 5x5 egocentric grid (unblurred)
        recv_world = self._build_receiver_world()
        recv_grid = self._extract_egocentric_patch(recv_world, radius=2)

        # Receiver egocentric geometric landmarks + immediate local light sensors (18 floats)
        b_idx = torch.arange(self.B, device=self.device)
        fwd = self.fwd_vecs[self.agent_dir]
        front_pos = self.agent_pos + fwd
        fy, fx = front_pos[:, 0], front_pos[:, 1]
        front_wall = self.walls[b_idx, fy, fx].float()

        front_g = torch.zeros((self.B,), device=self.device)
        front_a = torch.zeros((self.B,), device=self.device)
        front_r = torch.zeros((self.B,), device=self.device)
        near_lights = []
        for gi in range(2):
            gy = self.gate_pos[:, gi, 0]
            gx = self.gate_pos[:, gi, 1]
            is_fg = (fy == gy) & (fx == gx)
            front_g = front_g + (is_fg & (lights[:, gi] == 0)).float()
            front_a = front_a + (is_fg & (lights[:, gi] == 1)).float()
            front_r = front_r + (is_fg & (lights[:, gi] == 2)).float()

            mdist = (self.agent_pos[:, 0] - gy).abs() + (self.agent_pos[:, 1] - gx).abs()
            near = (mdist <= 1).float().unsqueeze(-1)
            near_lights.append(F.one_hot(lights[:, gi], num_classes=3).float() * near)

        recv_vec = torch.cat(
            [
                self._rel_ego_coords(self.gate_pos[:, 0]),
                self._rel_ego_coords(self.gate_pos[:, 1]),
                self._rel_ego_coords(self.station_pos[:, 0]),
                self._rel_ego_coords(self.station_pos[:, 1]),
                torch.stack([front_wall, front_g, front_a, front_r], dim=-1),
                near_lights[0],
                near_lights[1],
            ],
            dim=-1,
        )
        return sender_vec, recv_grid, recv_vec

    def step(
        self,
        actions: torch.Tensor,
        spoken_count: torch.Tensor,
        speech_cost: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # actions: 0=Left, 1=Forward, 2=Right, 3=Wait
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

        old_lights, _ = self.phase_to_light(self.gate_phase)
        hit_red = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        for gi in range(2):
            on_g = (new_pos[:, 0] == self.gate_pos[:, gi, 0]) & (new_pos[:, 1] == self.gate_pos[:, gi, 1])
            hit_red = hit_red | (on_g & (old_lights[:, gi] == 2))

        ty = self.station_pos[b_idx, self.target_station, 0]
        tx = self.station_pos[b_idx, self.target_station, 1]
        reached_goal = (new_pos[:, 0] == ty) & (new_pos[:, 1] == tx)

        wrong_idx = 1 - self.target_station
        wy = self.station_pos[b_idx, wrong_idx, 0]
        wx = self.station_pos[b_idx, wrong_idx, 1]
        hit_wrong = (new_pos[:, 0] == wy) & (new_pos[:, 1] == wx)

        timeout = (
            (self.steps >= self.cfg.max_steps)
            & (~reached_goal)
            & (~hit_red)
            & (~hit_wrong)
        )
        done = reached_goal | hit_red | hit_wrong | timeout

        curr_dist = self.dist_map[b_idx, new_pos[:, 0], new_pos[:, 1]]
        curr_dist = torch.where(reached_goal, torch.zeros_like(curr_dist), curr_dist)
        bad_term = hit_red | hit_wrong
        shaping = torch.where(
            bad_term | (self.prev_dist > 50.0) | (curr_dist > 50.0),
            torch.zeros_like(curr_dist),
            0.20 * (self.prev_dist - curr_dist),
        )

        reward = (
            -0.02
            - 0.05 * hit_wall.float()
            + shaping
            + 2.5 * reached_goal.float()
            - 1.5 * hit_red.float()
            - 1.5 * hit_wrong.float()
            - speech_cost * spoken_count.float()
        )

        info = {
            "reached_goal": reached_goal,
            "hit_red": hit_red,
            "hit_wrong": hit_wrong,
            "timeout": timeout,
            "ep_len": self.steps.clone(),
        }

        self.gate_phase = (self.gate_phase + 1) % 10
        new_lights, _ = self.phase_to_light(self.gate_phase)
        red_changed = ((old_lights == 2) != (new_lights == 2)).any(dim=-1)

        bfs_idx = ((~done) & red_changed).nonzero(as_tuple=False).squeeze(-1)
        if bfs_idx.numel() > 0:
            self.dist_map[bfs_idx] = self._compute_bfs(bfs_idx)

        alive_idx = (~done).nonzero(as_tuple=False).squeeze(-1)
        if alive_idx.numel() > 0:
            self.prev_dist[alive_idx] = self.dist_map[
                alive_idx,
                self.agent_pos[alive_idx, 0],
                self.agent_pos[alive_idx, 1],
            ]

        if done.any():
            self.reset_envs(done)

        return reward, done, info