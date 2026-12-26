from collections import deque
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.core.config import AlleyPPOConfig
from src.v12_ambient_world.alley_world import (
    ALLEY_H,
    ALLEY_W,
    _compute_visible_set,
    generate_alley_world,
)
from src.v17_alley_ppo.alley_listener import (
    ALLEY_PROB_DIM,
    NUM_AR,
    NUM_COL,
    NUM_DST,
    NUM_LM,
    NUM_NUM,
    NUM_POS,
    NUM_SZ,
    NUM_VB,
    AlleyCompactListener,
    ScoutReportTables,
)

# Scout sees local walls/openings + frontier BFS compass + Specialist reply (NO secret target!)
SCOUT_OBS_DIM = 16
# Specialist sees ONLY decoded Compact v2 probabilities (51) + secret target (35) + belief matches (6)
SPEC_OBS_DIM = ALLEY_PROB_DIM + (NUM_LM + NUM_SZ + NUM_COL + 2) + 6  # 92
CRITIC_OBS_DIM = SCOUT_OBS_DIM + SPEC_OBS_DIM + 2                      # 110


def _build_map_bank(num_maps: int, device: torch.device):
    # Reuse generate_alley_world() directly and precompute exact LOS + corridor BFS on GPU
    maps_walls: List[List[List[bool]]] = []
    maps_lm_yx: List[List[List[int]]] = []
    maps_spawn: List[Tuple[int, int, int]] = []
    maps_cells: List[List[Tuple[int, int]]] = []
    maps_cid_grid: List[List[List[int]]] = []
    max_c = 0

    for _ in range(num_maps):
        aw = generate_alley_world(num_landmarks=8)
        maps_walls.append(aw.walls)
        maps_lm_yx.append([[lm.y, lm.x] for lm in aw.state.landmarks])
        maps_spawn.append((aw.state.obs_y, aw.state.obs_x, aw.state.obs_dir))

        cells: List[Tuple[int, int]] = []
        cid_grid = [[-1] * ALLEY_W for _ in range(ALLEY_H)]
        for y in range(ALLEY_H):
            for x in range(ALLEY_W):
                if not aw.walls[y][x]:
                    cid_grid[y][x] = len(cells)
                    cells.append((y, x))
        maps_cells.append(cells)
        maps_cid_grid.append(cid_grid)
        if len(cells) > max_c:
            max_c = len(cells)

    walls_t = torch.tensor(maps_walls, dtype=torch.bool, device=device)          # [M, H, W]
    lm_yx_t = torch.tensor(maps_lm_yx, dtype=torch.long, device=device)          # [M, 8, 2]
    spawn_t = torch.tensor(maps_spawn, dtype=torch.long, device=device)          # [M, 3]
    cid_map_t = torch.tensor(maps_cid_grid, dtype=torch.long, device=device)     # [M, H, W]

    cell_yx_cpu = torch.zeros((num_maps, max_c, 2), dtype=torch.long)
    cell_valid_cpu = torch.zeros((num_maps, max_c), dtype=torch.bool)
    dist_cpu = torch.full((num_maps, max_c, max_c), 255, dtype=torch.uint8)
    vis_cpu = torch.zeros((num_maps, max_c, 4, ALLEY_H, ALLEY_W), dtype=torch.bool)

    for m in range(num_maps):
        w_m = maps_walls[m]
        cells = maps_cells[m]
        cid_g = maps_cid_grid[m]
        for ci, (cy, cx) in enumerate(cells):
            cell_yx_cpu[m, ci, 0] = cy
            cell_yx_cpu[m, ci, 1] = cx
            cell_valid_cpu[m, ci] = True

            # Exact corridor BFS distances from cell ci
            q: deque[Tuple[int, int, int]] = deque([(cy, cx, 0)])
            dist_cpu[m, ci, ci] = 0
            while q:
                ry, rx, d = q.popleft()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = ry + dy, rx + dx
                    nc = cid_g[ny][nx]
                    if nc >= 0 and dist_cpu[m, ci, nc] == 255:
                        dist_cpu[m, ci, nc] = d + 1
                        q.append((ny, nx, d + 1))

            # Exact Bresenham LOS visibility mask for all 4 facings
            for fd in range(4):
                vset = _compute_visible_set(w_m, cx, cy, fd)
                for vx, vy in vset:
                    vis_cpu[m, ci, fd, vy, vx] = True

    return (
        walls_t,
        lm_yx_t,
        spawn_t,
        cid_map_t,
        cell_yx_cpu.to(device),
        cell_valid_cpu.to(device),
        dist_cpu.to(device),
        vis_cpu.to(device),
    )


class AlleyExplorerEnv:
    def __init__(
        self,
        cfg: AlleyPPOConfig,
        listener: AlleyCompactListener,
        tables: ScoutReportTables,
        device: torch.device,
        num_envs: int | None = None,
        mute_comms: bool = False,
    ):
        self.cfg = cfg
        self.listener = listener
        self.tables = tables
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.num_envs
        self.mute_comms = mute_comms
        self.H = ALLEY_H
        self.W = ALLEY_W

        # Facing 0=N(-1,0), 1=E(0,+1), 2=S(+1,0), 3=W(0,-1)
        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )

        print(f"Precomputing {cfg.num_maps} procedural 41x21 alley maps (exact LOS + BFS on GPU)...")
        (
            self.walls_bank,
            self.lm_yx_bank,
            self.spawn_bank,
            self.cid_bank,
            self.cell_yx_bank,
            self.cell_valid_bank,
            self.dist_bank,
            self.vis_bank,
        ) = _build_map_bank(cfg.num_maps, device)
        self.max_c = self.cell_yx_bank.size(1)

        self.map_id = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.scout_pos = torch.zeros((self.B, 2), dtype=torch.long, device=device)  # [y, x]
        self.scout_dir = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.explored = torch.zeros((self.B, self.H, self.W), dtype=torch.bool, device=device)
        self.visible = torch.zeros((self.B, self.H, self.W), dtype=torch.bool, device=device)
        self.discovered = torch.zeros((self.B, 8), dtype=torch.bool, device=device)

        # [lm, num, sz, col, vb, ar, voice, pol]
        self.lm_attrs = torch.zeros((self.B, 8, 8), dtype=torch.long, device=device)
        self.tgt_idx = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.decoy_idx = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.saw_decoy = torch.zeros((self.B,), dtype=torch.bool, device=device)
        self.spec_reply = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)

        # Cached Scout report state (only invoke AlleyCompactListener when sight/query changes!)
        self.has_sight = torch.zeros((self.B,), dtype=torch.bool, device=device)
        self.sight_idx = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.sight_pos = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.sight_dst = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.q_pos = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.q_dst = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.dec_probs = torch.zeros((self.B, ALLEY_PROB_DIM), device=device)
        self.prev_report_sig = torch.full((self.B,), -1, dtype=torch.long, device=device)
        self.cur_has_unseen = torch.zeros((self.B,), dtype=torch.bool, device=device)
        self.cur_goal_cid = torch.full((self.B,), -1, dtype=torch.long, device=device)
        self.cur_goal_dist = torch.zeros((self.B,), device=device)

        self.reset_all()

    def _rel_pos_dst_batch(
        self, idx: torch.Tensor, ty: torch.Tensor, tx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sy = self.scout_pos[idx, 0]
        sx = self.scout_pos[idx, 1]
        dy = ty - sy
        dx = tx - sx
        dist = torch.sqrt((dy * dy + dx * dx).float())
        fwd = self.fwd_vecs[self.scout_dir[idx]]
        right = self.right_vecs[self.scout_dir[idx]]
        rel_f = dy * fwd[:, 0] + dx * fwd[:, 1]
        rel_r = dy * right[:, 0] + dx * right[:, 1]

        # Ambient position indices: 0=ahead, 1=behind, 2=left, 3=right
        pos_i = torch.where(
            rel_f.abs() >= rel_r.abs(),
            torch.where(rel_f >= 0, torch.zeros_like(rel_f), torch.ones_like(rel_f)),
            torch.where(rel_r >= 0, torch.full_like(rel_f, 3), torch.full_like(rel_f, 2)),
        )
        # Ambient distance indices: 0=here, 1=near, 2=far, 3=remote
        dst_i = torch.where(
            dist <= 2.2,
            torch.zeros_like(rel_f),
            torch.where(
                dist <= 6.2,
                torch.ones_like(rel_f),
                torch.where(dist <= 11.2, torch.full_like(rel_f, 2), torch.full_like(rel_f, 3)),
            ),
        )
        return pos_i, dst_i

    def _compute_frontier_info(
        self, idx: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (nav_ego, has_unseen, q_pos, q_dst, goal_cid, goal_dist) toward nearest unexplored floor."""
        K = idx.numel()
        b_k = torch.arange(K, device=self.device)
        m_k = self.map_id[idx]
        sy = self.scout_pos[idx, 0]
        sx = self.scout_pos[idx, 1]
        cur_cid = self.cid_bank[m_k, sy, sx]

        cy_all = self.cell_yx_bank[m_k, :, 0]  # [K, max_c]
        cx_all = self.cell_yx_bank[m_k, :, 1]
        c_valid = self.cell_valid_bank[m_k]
        c_exp = self.explored[idx.unsqueeze(1), cy_all, cx_all]
        unseen = c_valid & (~c_exp)

        d_cur = self.dist_bank[m_k, cur_cid].float()  # [K, max_c]
        score = torch.where(unseen, d_cur, torch.full_like(d_cur, 999.0))
        goal_cid = score.argmin(dim=-1)
        has_unseen = unseen.any(dim=-1)

        gy = cy_all[b_k, goal_cid]
        gx = cx_all[b_k, goal_cid]
        q_pos, q_dst = self._rel_pos_dst_batch(idx, gy, gx)

        # Exact corridor BFS step direction from 4 neighbors
        n_ys = torch.stack([sy - 1, sy, sy + 1, sy], dim=-1).clamp(0, self.H - 1)
        n_xs = torch.stack([sx, sx + 1, sx, sx - 1], dim=-1).clamp(0, self.W - 1)
        n_cid = self.cid_bank[m_k.unsqueeze(1), n_ys, n_xs]  # [K, 4]
        n_ok = n_cid >= 0
        n_d = self.dist_bank[m_k.unsqueeze(1), goal_cid.unsqueeze(1), n_cid.clamp(min=0)].float()
        n_d = torch.where(n_ok, n_d, torch.full_like(n_d, 999.0))

        step_v = self.fwd_vecs[n_d.argmin(dim=-1)].float()
        fwd_f = self.fwd_vecs[self.scout_dir[idx]].float()
        right_f = self.right_vecs[self.scout_dir[idx]].float()
        nav_ego = torch.stack(
            [(step_v * fwd_f).sum(dim=-1), (step_v * right_f).sum(dim=-1)], dim=-1
        ) * has_unseen.float().unsqueeze(-1)
        goal_dist = torch.where(has_unseen, d_cur[b_k, goal_cid], torch.zeros_like(d_cur[:, 0]))
        return nav_ego, has_unseen, q_pos, q_dst, goal_cid, goal_dist

    @torch.no_grad()
    def _update_sight_and_comms(self, idx: torch.Tensor, force: bool = False):
        K = idx.numel()
        if K == 0:
            return
        b_k = torch.arange(K, device=self.device)
        m_k = self.map_id[idx]
        sy = self.scout_pos[idx, 0]
        sx = self.scout_pos[idx, 1]
        cur_cid = self.cid_bank[m_k, sy, sx]
        vis = self.vis_bank[m_k, cur_cid, self.scout_dir[idx]]  # [K, H, W]

        self.visible[idx] = vis
        self.explored[idx] = self.explored[idx] | vis

        lm_yx = self.lm_yx_bank[m_k]  # [K, 8, 2]
        lm_vis = vis[b_k.unsqueeze(1), lm_yx[:, :, 0], lm_yx[:, :, 1]]  # [K, 8]
        self.discovered[idx] = self.discovered[idx] | lm_vis
        self.saw_decoy[idx] = self.saw_decoy[idx] | lm_vis[b_k, self.decoy_idx[idx]]

        has_s = lm_vis.any(dim=-1)
        dy = lm_yx[:, :, 0] - sy.unsqueeze(1)
        dx = lm_yx[:, :, 1] - sx.unsqueeze(1)
        d2 = (dy * dy + dx * dx).float()
        s_idx = torch.where(lm_vis, d2, torch.full_like(d2, 9999.0)).argmin(dim=-1)

        s_ty = lm_yx[b_k, s_idx, 0]
        s_tx = lm_yx[b_k, s_idx, 1]
        s_pos, s_dst = self._rel_pos_dst_batch(idx, s_ty, s_tx)
        _, has_u, qp, qd, gc, gd = self._compute_frontier_info(idx)

        self.has_sight[idx] = has_s
        self.sight_idx[idx] = s_idx
        self.sight_pos[idx] = s_pos
        self.sight_dst[idx] = s_dst
        self.q_pos[idx] = qp
        self.q_dst[idx] = qd
        self.cur_has_unseen[idx] = has_u
        self.cur_goal_cid[idx] = gc
        self.cur_goal_dist[idx] = gd

        sig = (
            has_s.long() * 10000
            + s_idx * 1000
            + s_pos * 100
            + s_dst * 25
            + qp * 5
            + qd
        )
        dirty = (sig != self.prev_report_sig[idx]) | force
        if dirty.any():
            d_env = idx[dirty]
            self.prev_report_sig[d_env] = sig[dirty]
            if self.mute_comms:
                zero_ids = torch.zeros((d_env.numel(), self.cfg.max_seq_len), dtype=torch.long, device=self.device)
                self.listener.eval()
                self.dec_probs[d_env] = self.listener.decode_flat_probs(zero_ids)
            else:
                at = self.lm_attrs[d_env, self.sight_idx[d_env]]  # [D, 8]
                ids = self.tables.encode_batch(
                    self.has_sight[d_env],
                    at[:, 0], at[:, 1], at[:, 2], at[:, 3],
                    at[:, 4], at[:, 5], at[:, 6], at[:, 7],
                    self.sight_pos[d_env], self.sight_dst[d_env],
                    self.q_pos[d_env], self.q_dst[d_env],
                )
                self.listener.eval()
                self.dec_probs[d_env] = self.listener.decode_flat_probs(ids)

    def reset_all(self):
        self.reset_envs(torch.ones((self.B,), dtype=torch.bool, device=self.device))

    @torch.no_grad()
    def reset_envs(self, mask: torch.Tensor):
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        K = idx.numel()
        if K == 0:
            return
        b_k = torch.arange(K, device=self.device)

        mid = torch.randint(0, self.cfg.num_maps, (K,), device=self.device)
        sp = self.spawn_bank[mid]
        self.map_id[idx] = mid
        self.scout_pos[idx] = sp[:, :2]
        self.scout_dir[idx] = torch.randint(0, 4, (K,), device=self.device)
        self.explored[idx] = False
        self.discovered[idx] = False
        self.saw_decoy[idx] = False
        self.spec_reply[idx] = 0
        self.steps[idx] = 0
        self.prev_report_sig[idx] = -1

        # 8 distinct landmark kinds, then force 1 duplicate-kind decoy differing on size/color/pol!
        lm_perm = torch.rand((K, NUM_LM), device=self.device).argsort(dim=-1)[:, :8]
        attrs = torch.zeros((K, 8, 8), dtype=torch.long, device=self.device)
        attrs[:, :, 0] = lm_perm
        attrs[:, :, 1] = torch.randint(0, NUM_NUM, (K, 8), device=self.device)
        attrs[:, :, 2] = torch.randint(0, NUM_SZ, (K, 8), device=self.device)
        col_r = torch.randint(1, NUM_COL, (K, 8), device=self.device)
        attrs[:, :, 3] = torch.where(torch.rand((K, 8), device=self.device) < 0.15, 0, col_r)
        attrs[:, :, 4] = torch.randint(0, NUM_VB, (K, 8), device=self.device)
        attrs[:, :, 5] = torch.randint(0, NUM_AR, (K, 8), device=self.device)
        attrs[:, :, 6] = torch.randint(0, 2, (K, 8), device=self.device)
        attrs[:, :, 7] = torch.randint(0, 2, (K, 8), device=self.device)

        t_idx = torch.randint(0, 8, (K,), device=self.device)
        d_idx = (t_idx + torch.randint(1, 8, (K,), device=self.device)) % 8
        # Copy target's noun onto decoy, guarantee size/color/pol differs
        attrs[b_k, d_idx, 0] = attrs[b_k, t_idx, 0]
        same_sc = (
            (attrs[b_k, d_idx, 2] == attrs[b_k, t_idx, 2])
            & (attrs[b_k, d_idx, 3] == attrs[b_k, t_idx, 3])
            & (attrs[b_k, d_idx, 7] == attrs[b_k, t_idx, 7])
        )
        if same_sc.any():
            sb = b_k[same_sc]
            attrs[sb, d_idx[sb], 2] = (attrs[sb, t_idx[sb], 2] + 1) % NUM_SZ

        self.lm_attrs[idx] = attrs
        self.tgt_idx[idx] = t_idx
        self.decoy_idx[idx] = d_idx
        self._update_sight_and_comms(idx, force=True)

    def _compute_belief_matches(self) -> Tuple[torch.Tensor, torch.Tensor]:
        b_idx = torch.arange(self.B, device=self.device)
        t_at = self.lm_attrs[b_idx, self.tgt_idx]  # [B, 8]
        t_lm = F.one_hot(t_at[:, 0], NUM_LM).float()
        t_sz = F.one_hot(t_at[:, 2], NUM_SZ).float()
        t_col = F.one_hot(t_at[:, 3], NUM_COL).float()
        t_pol = F.one_hot(t_at[:, 7], 2).float()
        tgt_oh = torch.cat([t_lm, t_sz, t_col, t_pol], dim=-1)  # 35

        dp = self.dec_probs
        # Slices match ALLEY_HEAD_SPECS: has(2), lm(16), sz(8), col(9), vb(6), pol(2), pos(8)
        m_has = dp[:, 1:2]
        m_lm = (dp[:, 2:18] * t_lm).sum(-1, keepdim=True)
        m_sz = (dp[:, 18:26] * t_sz).sum(-1, keepdim=True)
        m_col = (dp[:, 26:35] * t_col).sum(-1, keepdim=True)
        m_pol = (dp[:, 41:43] * t_pol).sum(-1, keepdim=True)
        m_all = m_has * m_lm * m_sz * m_col * m_pol
        matches = torch.cat([m_has, m_lm, m_sz, m_col, m_pol, m_all], dim=-1)  # 6
        return tgt_oh, matches

    def get_obs(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_idx = torch.arange(self.B, device=self.device)
        all_idx = b_idx
        sy = self.scout_pos[:, 0]
        sx = self.scout_pos[:, 1]
        fwd = self.fwd_vecs[self.scout_dir]
        rv = self.right_vecs[self.scout_dir]
        fy, fx = (sy + fwd[:, 0]).clamp(0, self.H - 1), (sx + fwd[:, 1]).clamp(0, self.W - 1)
        ry, rx = (sy + rv[:, 0]).clamp(0, self.H - 1), (sx + rv[:, 1]).clamp(0, self.W - 1)
        ly, lx = (sy - rv[:, 0]).clamp(0, self.H - 1), (sx - rv[:, 1]).clamp(0, self.W - 1)

        w_f = self.walls_bank[self.map_id, fy, fx].float().unsqueeze(-1)
        w_l = self.walls_bank[self.map_id, ly, lx].float().unsqueeze(-1)
        w_r = self.walls_bank[self.map_id, ry, rx].float().unsqueeze(-1)
        nav_ego, has_unseen, _, _, _, _ = self._compute_frontier_info(all_idx)
        disc_frac = self.discovered.float().mean(dim=-1, keepdim=True)
        reply_oh = F.one_hot(self.spec_reply, num_classes=4).float()

        s_obs = torch.cat(
            [
                sy.float().unsqueeze(-1) / (self.H - 1),
                sx.float().unsqueeze(-1) / (self.W - 1),
                w_f,
                w_l,
                w_r,
                nav_ego,
                has_unseen.float().unsqueeze(-1),
                self.has_sight.float().unsqueeze(-1),
                disc_frac,
                self.steps.float().unsqueeze(-1) / self.cfg.max_steps,
                reply_oh,
                torch.zeros((self.B, 1), device=self.device),  # reserve for future neologism flag
            ],
            dim=-1,
        )  # 16 floats

        tgt_oh, matches = self._compute_belief_matches()
        p_obs = torch.cat([self.dec_probs, tgt_oh, matches], dim=-1)  # 92 floats

        gt_match = (self.has_sight & (self.sight_idx == self.tgt_idx)).float().unsqueeze(-1)
        gt_decoy = (self.has_sight & (self.sight_idx == self.decoy_idx)).float().unsqueeze(-1)
        c_obs = torch.cat([s_obs, p_obs, gt_match, gt_decoy], dim=-1)  # 110 floats
        return s_obs, p_obs, c_obs

    def step(
        self,
        scout_act: torch.Tensor,
        spec_act: torch.Tensor,
        spec_reply: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # scout_act: 0=L, 1=F, 2=R, 3=W | spec_act: 0=WAIT, 1=CONFIRM_TARGET
        prev_exp_cnt = self.explored.sum(dim=(1, 2))
        prev_disc_cnt = self.discovered.sum(dim=-1)
        prev_gc = self.cur_goal_cid.clone()
        prev_gd = self.cur_goal_dist.clone()

        is_l = scout_act == 0
        is_f = scout_act == 1
        is_r = scout_act == 2
        nd = torch.where(is_l, (self.scout_dir - 1) % 4, self.scout_dir)
        nd = torch.where(is_r, (nd + 1) % 4, nd)
        fwd = self.fwd_vecs[nd]
        cpos = torch.where(is_f.unsqueeze(-1), self.scout_pos + fwd, self.scout_pos)
        cy = cpos[:, 0].clamp(0, self.H - 1)
        cx = cpos[:, 1].clamp(0, self.W - 1)
        hw = is_f & self.walls_bank[self.map_id, cy, cx]
        self.scout_dir = nd
        self.scout_pos = torch.where(hw.unsqueeze(-1), self.scout_pos, torch.stack([cy, cx], dim=-1))

        # Evaluate Specialist CONFIRM decision against what Scout is CURRENTLY illuminating
        confirm = spec_act == 1
        is_true_tgt = self.has_sight & (self.sight_idx == self.tgt_idx)
        win = confirm & is_true_tgt
        wrong_lock = confirm & (~is_true_tgt)

        # Move visibility forward ONLY for non-terminating envs
        self.steps = self.steps + 1
        timeout = (self.steps >= self.cfg.max_steps) & (~win) & (~wrong_lock)
        done = win | wrong_lock | timeout

        alive = (~done).nonzero(as_tuple=False).squeeze(-1)
        if alive.numel() > 0:
            self._update_sight_and_comms(alive)

        newly_exp = (self.explored.sum(dim=(1, 2)) - prev_exp_cnt).clamp(min=0, max=10).float()
        newly_lm = (self.discovered.sum(dim=-1) - prev_disc_cnt).clamp(min=0).float()

        same_goal = (self.cur_goal_cid == prev_gc) & (~done) & self.cur_has_unseen
        nav_shaping = torch.where(
            same_goal,
            0.08 * (prev_gd - self.cur_goal_dist).clamp(-2.0, 2.0),
            torch.zeros_like(prev_gd),
        )
        r_scout = (
            -0.005
            - 0.04 * hw.float()
            + nav_shaping
            + 0.08 * newly_exp
            + 0.60 * newly_lm
            + 6.0 * win.float()
        )
        # Immediate per-report decision reward for Specialist (paired with gamma_spec=0.0):
        # target seen -> CONFIRM=+5.0, WAIT=-2.0 | non-target/empty -> CONFIRM=-5.0, WAIT=+0.1
        r_spec = torch.where(
            is_true_tgt,
            torch.where(confirm, torch.full_like(r_scout, 5.0), torch.full_like(r_scout, -2.0)),
            torch.where(confirm, torch.full_like(r_scout, -5.0), torch.full_like(r_scout, 0.1)),
        )
        reward = torch.stack([r_scout, r_spec], dim=-1)

        info = {
            "win": win,
            "wrong_lock": wrong_lock,
            "timeout": timeout,
            "saw_decoy": self.saw_decoy.clone(),
            "found_cnt": self.discovered.sum(dim=-1).float(),
            "ep_len": self.steps.float(),
        }

        self.spec_reply = spec_reply
        if done.any():
            self.reset_envs(done)
        return reward, done, info