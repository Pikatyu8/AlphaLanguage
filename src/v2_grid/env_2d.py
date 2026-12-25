from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from src.core.config import World2DConfig


class GridWorld2D:
    fwd_vecs: torch.Tensor
    right_vecs: torch.Tensor
    walls: torch.Tensor
    obj_pos: torch.Tensor
    goal_color: torch.Tensor
    agent_pos: torch.Tensor
    agent_dir: torch.Tensor
    steps: torch.Tensor
    dist_map: torch.Tensor
    prev_dist: torch.Tensor

    def __init__(self, cfg: World2DConfig, device: torch.device, num_envs: int | None = None):
        self.cfg = cfg
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.num_envs
        self.G = cfg.grid_size
        self.interior = self.G - 2  # 5x5 playable interior

        # Directions: 0=N (-1,0), 1=E (0,1), 2=S (1,0), 3=W (0,-1)
        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )

        self.walls = torch.zeros((self.B, self.G, self.G), dtype=torch.bool, device=device)
        self.obj_pos = torch.zeros((self.B, 3, 2), dtype=torch.long, device=device)
        self.goal_color = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.agent_pos = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.dist_map = torch.full((self.B, self.G, self.G), 99.0, device=device)
        self.prev_dist = torch.zeros((self.B,), device=device)

        self.reset_all()

    def reset_all(self):
        mask = torch.ones((self.B,), dtype=torch.bool, device=self.device)
        self.reset_envs(mask)

    def _compute_bfs(self, walls: torch.Tensor, obj_pos: torch.Tensor, goal_color: torch.Tensor):
        K = walls.size(0)
        b_idx = torch.arange(K, device=self.device)

        # Mark traps as blocked so BFS computes shortest SAFE path to goal
        blocked = walls.clone()
        for c in range(3):
            is_trap = goal_color != c
            if is_trap.any():
                ty = obj_pos[is_trap, c, 0]
                tx = obj_pos[is_trap, c, 1]
                blocked[b_idx[is_trap], ty, tx] = True

        passable = ~blocked
        dist = torch.full((K, self.G, self.G), 99.0, device=self.device)
        gy = obj_pos[b_idx, goal_color, 0]
        gx = obj_pos[b_idx, goal_color, 1]
        dist[b_idx, gy, gx] = 0.0

        for _ in range(18):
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

        n_cells = self.interior * self.interior
        need = torch.ones((K,), dtype=torch.bool, device=self.device)

        walls_new = torch.zeros((K, self.G, self.G), dtype=torch.bool, device=self.device)
        obj_new = torch.zeros((K, 3, 2), dtype=torch.long, device=self.device)
        goal_new = torch.zeros((K,), dtype=torch.long, device=self.device)
        pos_new = torch.zeros((K, 2), dtype=torch.long, device=self.device)
        dist_new = torch.full((K, self.G, self.G), 99.0, device=self.device)

        while need.any():
            m = int(need.sum().item())
            perm = torch.rand((m, n_cells), device=self.device).argsort(dim=-1)
            ys = 1 + (perm // self.interior)
            xs = 1 + (perm % self.interior)

            w = torch.ones((m, self.G, self.G), dtype=torch.bool, device=self.device)
            w[:, 1:-1, 1:-1] = False
            b_m = torch.arange(m, device=self.device)
            for wi in range(self.cfg.num_walls):
                w[b_m, ys[:, wi], xs[:, wi]] = True

            o = torch.stack(
                [
                    torch.stack([ys[:, self.cfg.num_walls + c], xs[:, self.cfg.num_walls + c]], dim=-1)
                    for c in range(3)
                ],
                dim=1,
            )
            p = torch.stack(
                [ys[:, self.cfg.num_walls + 3], xs[:, self.cfg.num_walls + 3]], dim=-1
            )
            gc = torch.randint(0, 3, (m,), device=self.device)
            d = self._compute_bfs(w, o, gc)
            ok = d[b_m, p[:, 0], p[:, 1]] < 90.0

            need_idx = need.nonzero(as_tuple=False).squeeze(-1)
            ok_idx = need_idx[ok]
            if ok_idx.numel() > 0:
                walls_new[ok_idx] = w[ok]
                obj_new[ok_idx] = o[ok]
                goal_new[ok_idx] = gc[ok]
                pos_new[ok_idx] = p[ok]
                dist_new[ok_idx] = d[ok]
                need[ok_idx] = False

        self.walls[idx] = walls_new
        self.obj_pos[idx] = obj_new
        self.goal_color[idx] = goal_new
        self.agent_pos[idx] = pos_new
        self.agent_dir[idx] = torch.randint(0, 4, (K,), device=self.device)
        self.steps[idx] = 0
        self.dist_map[idx] = dist_new
        self.prev_dist[idx] = dist_new[torch.arange(K, device=self.device), pos_new[:, 0], pos_new[:, 1]]

    def _build_world_channels(self) -> torch.Tensor:
        # Channels: 0=wall, 1=goal, 2=trap, 3=red, 4=blue, 5=green
        grid = torch.zeros((self.B, 6, self.G, self.G), device=self.device)
        grid[:, 0] = self.walls.float()
        b_idx = torch.arange(self.B, device=self.device)

        for c in range(3):
            cy = self.obj_pos[:, c, 0]
            cx = self.obj_pos[:, c, 1]
            grid[b_idx, 3 + c, cy, cx] = 1.0
            is_goal = self.goal_color == c
            if is_goal.any():
                grid[b_idx[is_goal], 1, cy[is_goal], cx[is_goal]] = 1.0
            is_trap = ~is_goal
            if is_trap.any():
                grid[b_idx[is_trap], 2, cy[is_trap], cx[is_trap]] = 1.0
        return grid

    def _extract_egocentric_patch(self, world_grid: torch.Tensor, radius: int) -> torch.Tensor:
        size = 2 * radius + 1
        offs = torch.arange(-radius, radius + 1, device=self.device)
        ey, ex = torch.meshgrid(offs, offs, indexing="ij")  # ey<0 is ahead, ex>0 is right

        fwd = self.fwd_vecs[self.agent_dir]    # [B, 2]
        right = self.right_vecs[self.agent_dir]

        wy = self.agent_pos[:, 0].view(-1, 1, 1) + (-ey).unsqueeze(0) * fwd[:, 0].view(-1, 1, 1) + ex.unsqueeze(0) * right[:, 0].view(-1, 1, 1)
        wx = self.agent_pos[:, 1].view(-1, 1, 1) + (-ey).unsqueeze(0) * fwd[:, 1].view(-1, 1, 1) + ex.unsqueeze(0) * right[:, 1].view(-1, 1, 1)

        oob = (wy < 0) | (wy >= self.G) | (wx < 0) | (wx >= self.G)
        wy_c = wy.clamp(0, self.G - 1)
        wx_c = wx.clamp(0, self.G - 1)

        b_idx = torch.arange(self.B, device=self.device).view(-1, 1, 1)
        C = world_grid.size(1)
        patch = world_grid.permute(0, 2, 3, 1)[b_idx, wy_c, wx_c].permute(0, 3, 1, 2).contiguous()

        # Out of bounds looks like wall with no objects
        if oob.any():
            oob_mask = oob.unsqueeze(1).expand(-1, C, -1, -1)
            wall_fill = torch.zeros_like(patch)
            wall_fill[:, 0] = 1.0
            patch = torch.where(oob_mask, wall_fill, patch)
        return patch

    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        world_grid = self._build_world_channels()
        # Sender sees 11x11 egocentric crop covering the whole 7x7 map + goal vector
        sender_grid = self._extract_egocentric_patch(world_grid, radius=5)

        b_idx = torch.arange(self.B, device=self.device)
        gy = self.obj_pos[b_idx, self.goal_color, 0]
        gx = self.obj_pos[b_idx, self.goal_color, 1]
        dy = gy - self.agent_pos[:, 0]
        dx = gx - self.agent_pos[:, 1]
        fwd = self.fwd_vecs[self.agent_dir]
        right = self.right_vecs[self.agent_dir]

        rel_fwd = (dy * fwd[:, 0] + dx * fwd[:, 1]).float() / 6.0
        rel_right = (dy * right[:, 0] + dx * right[:, 1]).float() / 6.0
        goal_oh = F.one_hot(self.goal_color, num_classes=3).float()
        sender_vec = torch.cat([rel_fwd.unsqueeze(-1), rel_right.unsqueeze(-1), goal_oh], dim=-1)

        # Receiver sees ONLY local 5x5 walls and unlabeled colors (channels 0, 3, 4, 5)
        recv_full = self._extract_egocentric_patch(world_grid, radius=2)
        recv_grid = recv_full[:, [0, 3, 4, 5], :, :]
        return sender_grid, sender_vec, recv_grid

    def step(
        self, actions: torch.Tensor, spoken_count: torch.Tensor, speech_cost: float
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # actions: 0=Left, 1=Forward, 2=Right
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

        gy = self.obj_pos[b_idx, self.goal_color, 0]
        gx = self.obj_pos[b_idx, self.goal_color, 1]
        reached_goal = (new_pos[:, 0] == gy) & (new_pos[:, 1] == gx)

        on_any_obj = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        for c in range(3):
            on_c = (new_pos[:, 0] == self.obj_pos[:, c, 0]) & (new_pos[:, 1] == self.obj_pos[:, c, 1])
            on_any_obj = on_any_obj | on_c
        hit_trap = on_any_obj & (~reached_goal)
        timeout = (self.steps >= self.cfg.max_steps) & (~reached_goal) & (~hit_trap)
        done = reached_goal | hit_trap | timeout

        curr_dist = self.dist_map[b_idx, new_pos[:, 0], new_pos[:, 1]]
        curr_dist = torch.where(reached_goal, torch.zeros_like(curr_dist), curr_dist)
        shaping = torch.where(
            hit_trap,
            torch.zeros_like(curr_dist),
            0.15 * (self.prev_dist - curr_dist),
        )
        self.prev_dist = curr_dist

        reward = (
            -0.02
            - 0.05 * hit_wall.float()
            + shaping
            + 2.0 * reached_goal.float()
            - 1.5 * hit_trap.float()
            - speech_cost * spoken_count.float()
        )

        info = {
            "reached_goal": reached_goal,
            "hit_trap": hit_trap,
            "timeout": timeout,
            "ep_len": self.steps.clone(),
        }

        if done.any():
            self.reset_envs(done)

        return reward, done, info