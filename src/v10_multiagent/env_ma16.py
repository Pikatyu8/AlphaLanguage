import os
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.core.config import Lexicon2KConfig, MultiAgent16Config
from src.v9_lexicon2k.build_lexicon import load_lexicon_2k
from src.v9_lexicon2k.grammar import GRAMMAR_MARKERS

TOPO_NAMES = ["1:1", "1:N", "N:1", "N:M"]

def build_ma16_vocab() -> Tuple[List[str], List[str]]:
    # Pull actual words for core/gate/repair from agent_wiki/lexicon_2k.json if available
    lcfg = Lexicon2KConfig()
    core_w, gate_w, rep_w = "anata", "gate", "repair"
    if os.path.exists(lcfg.wiki_json):
        eng_map = {e.english: e.word for e in load_lexicon_2k(lcfg)}
        core_w = eng_map.get("core", core_w)
        gate_w = eng_map.get("gate", gate_w)
        rep_w = eng_map.get("repair", rep_w)

    scout_vocab = [
        ".",                             # 0: silent
        GRAMMAR_MARKERS["REL_1_1"][0],   # 1: una (1:1)
        GRAMMAR_MARKERS["REL_1_N"][0],   # 2: ura (1:N)
        GRAMMAR_MARKERS["REL_N_1"][0],   # 3: usa (N:1)
        GRAMMAR_MARKERS["REL_N_M"][0],   # 4: uta (N:M)
        GRAMMAR_MARKERS["SG"][0],        # 5: ula (1 / first)
        GRAMMAR_MARKERS["PL"][0],        # 6: uli (2 / second)
        GRAMMAR_MARKERS["ALL"][0],       # 7: ulo (both / all)
        GRAMMAR_MARKERS["NEG"][0],       # 8: u   (not / danger / low)
        core_w,                          # 9: core
        gate_w,                          # 10: gate
        rep_w,                           # 11: repair
    ]
    eng_vocab = [
        ".",                             # 0: silent
        GRAMMAR_MARKERS["NEG"][0],       # 1: u   (low energy / alert)
        GRAMMAR_MARKERS["PERF"][0],      # 2: uma (done)
        GRAMMAR_MARKERS["FUT"][0],       # 3: uki (heading to target)
        GRAMMAR_MARKERS["IMP"][0],       # 4: uni (need help)
    ]
    return scout_vocab, eng_vocab

class MultiAgentStation16:
    fwd_vecs: torch.Tensor
    right_vecs: torch.Tensor
    sw_pos: torch.Tensor
    core_pos: torch.Tensor
    chg_pos: torch.Tensor
    walls: torch.Tensor
    target_bfs: torch.Tensor
    gate_phase: torch.Tensor
    topo: torch.Tensor          # 0=1:1, 1=1:N, 2=N:1, 3=N:M
    adj: torch.Tensor           # [B, 2, 2] wiring matrix (Switches x Cores)
    master_sw: torch.Tensor     # 0 or 1 (relevant in 1:N)
    target_core: torch.Tensor   # 0 or 1 (relevant in N:1)
    sw_on: torch.Tensor         # [B, 2] bool
    core_on: torch.Tensor       # [B, 2] bool
    agent_pos: torch.Tensor     # [B, 2, 2] (Eng A, Eng B)
    agent_dir: torch.Tensor     # [B, 2]
    energy: torch.Tensor        # [B, 2]
    steps: torch.Tensor
    prev_team_dist: torch.Tensor
    curriculum_east_prob: float

    def __init__(
        self,
        cfg: MultiAgent16Config,
        device: torch.device,
        num_envs: int | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.num_envs
        self.G = cfg.grid_size  # 16

        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )

        # Fixed station equipment: West switches, East cores, central chargers
        self.sw_pos = torch.tensor([[3, 3], [12, 3]], dtype=torch.long, device=device)
        self.core_pos = torch.tensor([[3, 12], [12, 12]], dtype=torch.long, device=device)
        self.chg_pos = torch.tensor([[6, 6], [10, 6]], dtype=torch.long, device=device)

        # 2-cell-wide airlock gates so both engineers pass cleanly without traffic jams
        base_w = torch.ones((self.G, self.G), dtype=torch.bool, device=device)
        base_w[1:-1, 1:-1] = False
        base_w[8, 1:-1] = True
        base_w[1:-1, 8] = True
        for gy, gx in [(3, 8), (4, 8), (11, 8), (12, 8), (8, 3), (8, 4), (8, 11), (8, 12)]:
            base_w[gy, gx] = False
        self.walls = base_w.unsqueeze(0).expand(self.B, -1, -1).contiguous()
        self.target_bfs = self._build_static_target_bfs(base_w)

        self.gate_phase = torch.zeros((self.B, 2), dtype=torch.long, device=device)  # 0=N/S, 1=W/E
        self.topo = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.adj = torch.zeros((self.B, 2, 2), device=device)
        self.master_sw = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.target_core = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.sw_on = torch.zeros((self.B, 2), dtype=torch.bool, device=device)
        self.core_on = torch.zeros((self.B, 2), dtype=torch.bool, device=device)
        self.agent_pos = torch.zeros((self.B, 2, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.energy = torch.ones((self.B, 2), device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.prev_team_dist = torch.zeros((self.B,), device=device)
        # 0.0 during evaluation; raised early in PPO to teach N:1 / N:M East core phase
        self.curriculum_east_prob = 0.0

        self.reset_all()

    def _build_static_target_bfs(self, base_w: torch.Tensor) -> torch.Tensor:
        # Precompute exact wall- and airlock-aware shortest distances to [S0, S1, C0, C1]
        passable = (~base_w).unsqueeze(0)
        dist = torch.full((4, self.G, self.G), 99.0, device=self.device)
        pts = torch.cat([self.sw_pos, self.core_pos], dim=0)
        for k in range(4):
            dist[k, pts[k, 0], pts[k, 1]] = 0.0
        for _ in range(32):
            up = F.pad(dist[:, :-1, :], (0, 0, 1, 0), value=99.0)
            down = F.pad(dist[:, 1:, :], (0, 0, 0, 1), value=99.0)
            left = F.pad(dist[:, :, :-1], (1, 0, 0, 0), value=99.0)
            right = F.pad(dist[:, :, 1:], (0, 1, 0, 0), value=99.0)
            nbr = torch.minimum(torch.minimum(up, down), torch.minimum(left, right)) + 1.0
            dist = torch.where(passable, torch.minimum(dist, nbr), 99.0)
        return dist

    @staticmethod
    def phase_to_is_red(phase: torch.Tensor) -> torch.Tensor:
        # 12-step cycle: 0..6 open (7 steps), 7..11 Red (5 steps)
        return phase >= 7

    def reset_all(self):
        self.reset_envs(torch.ones((self.B,), dtype=torch.bool, device=self.device))

    def _compute_team_dist(self) -> torch.Tensor:
        # Exact room/airlock-aware BFS distance from nearest engineer to remaining objectives
        p0y, p0x = self.agent_pos[:, 0, 0], self.agent_pos[:, 0, 1]
        p1y, p1x = self.agent_pos[:, 1, 0], self.agent_pos[:, 1, 1]

        def d_min(target_idx: int) -> torch.Tensor:
            dm = self.target_bfs[target_idx]
            return torch.minimum(dm[p0y, p0x], dm[p1y, p1x])

        ds0 = d_min(0)
        ds1 = d_min(1)
        dc0 = d_min(2)
        dc1 = d_min(3)

        sw_need0 = (
            ((self.topo == 0) | (self.topo == 2) | (self.topo == 3)) & (~self.sw_on[:, 0])
        ) | ((self.topo == 1) & (self.master_sw == 0) & (~self.sw_on[:, 0]))
        sw_need1 = (
            ((self.topo == 0) | (self.topo == 2) | (self.topo == 3)) & (~self.sw_on[:, 1])
        ) | ((self.topo == 1) & (self.master_sw == 1) & (~self.sw_on[:, 1]))

        both_sw = self.sw_on[:, 0] & self.sw_on[:, 1]
        c_need0 = both_sw & (
            ((self.topo == 2) & (self.target_core == 0) & (~self.core_on[:, 0]))
            | ((self.topo == 3) & (~self.core_on[:, 0]))
        )
        c_need1 = both_sw & (
            ((self.topo == 2) & (self.target_core == 1) & (~self.core_on[:, 1]))
            | ((self.topo == 3) & (~self.core_on[:, 1]))
        )

        total = (
            sw_need0.float() * ds0
            + sw_need1.float() * ds1
            + c_need0.float() * dc0
            + c_need1.float() * dc1
        )
        return total

    def reset_envs(self, mask: torch.Tensor):
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        K = idx.numel()
        if K == 0:
            return

        topo = torch.randint(0, 4, (K,), device=self.device)
        master = torch.randint(0, 2, (K,), device=self.device)
        tgt_c = torch.randint(0, 2, (K,), device=self.device)

        adj = torch.zeros((K, 2, 2), device=self.device)
        # 1:1 -> [[1,0],[0,1]]
        m0 = topo == 0
        adj[m0, 0, 0] = 1.0
        adj[m0, 1, 1] = 1.0
        # 1:N -> one master row all 1s
        m1 = topo == 1
        if m1.any():
            b1 = m1.nonzero(as_tuple=False).squeeze(-1)
            adj[b1, master[m1], 0] = 1.0
            adj[b1, master[m1], 1] = 1.0
        # N:1 -> one target col all 1s
        m2 = topo == 2
        if m2.any():
            b2 = m2.nonzero(as_tuple=False).squeeze(-1)
            adj[b2, 0, tgt_c[m2]] = 1.0
            adj[b2, 1, tgt_c[m2]] = 1.0
        # N:M -> full 2x2 mesh
        m3 = topo == 3
        adj[m3] = 1.0

        # Spawn Eng A and Eng B in NW / SW starting areas (randomized swap)
        swap = torch.rand((K,), device=self.device) < 0.5
        ay0 = torch.randint(5, 7, (K,), device=self.device)
        ax0 = torch.randint(1, 5, (K,), device=self.device)
        ay1 = torch.randint(9, 11, (K,), device=self.device)
        ax1 = torch.randint(1, 5, (K,), device=self.device)

        apos = torch.zeros((K, 2, 2), dtype=torch.long, device=self.device)
        apos[:, 0, 0] = torch.where(swap, ay1, ay0)
        apos[:, 0, 1] = torch.where(swap, ax1, ax0)
        apos[:, 1, 0] = torch.where(swap, ay0, ay1)
        apos[:, 1, 1] = torch.where(swap, ax0, ax1)

        p0 = torch.randint(0, 12, (K,), device=self.device)
        p1 = (p0 + 6) % 12  # N/S and W/E in opposite phase -> always traversable

        self.topo[idx] = topo
        self.adj[idx] = adj
        self.master_sw[idx] = master
        self.target_core[idx] = tgt_c
        self.sw_on[idx] = False
        self.core_on[idx] = False

        if self.curriculum_east_prob > 0.0:
            use_east = ((topo == 2) | (topo == 3)) & (
                torch.rand((K,), device=self.device) < self.curriculum_east_prob
            )
            if use_east.any():
                # Warm-start N:1 / N:M on the East side (past airlocks) with switches already ON
                ey0 = torch.randint(3, 5, (K,), device=self.device)
                ex0 = torch.randint(9, 11, (K,), device=self.device)
                ey1 = torch.randint(11, 13, (K,), device=self.device)
                ex1 = torch.randint(9, 11, (K,), device=self.device)
                e_pos = torch.zeros_like(apos)
                e_pos[:, 0, 0] = torch.where(swap, ey1, ey0)
                e_pos[:, 0, 1] = torch.where(swap, ex1, ex0)
                e_pos[:, 1, 0] = torch.where(swap, ey0, ey1)
                e_pos[:, 1, 1] = torch.where(swap, ex0, ex1)
                apos = torch.where(use_east.view(K, 1, 1), e_pos, apos)
                self.sw_on[idx[use_east]] = True

        self.agent_pos[idx] = apos
        self.agent_dir[idx] = torch.randint(0, 4, (K, 2), device=self.device)
        self.energy[idx] = 1.0
        self.steps[idx] = 0
        self.gate_phase[idx] = torch.stack([p0, p1], dim=-1)
        self.prev_team_dist[idx] = self._compute_team_dist()[idx]

    def _rel_ego(self, ai: int, pt: torch.Tensor) -> torch.Tensor:
        fwd = self.fwd_vecs[self.agent_dir[:, ai]]
        right = self.right_vecs[self.agent_dir[:, ai]]
        p = pt.unsqueeze(0) if pt.dim() == 1 else pt
        dy = p[:, 0] - self.agent_pos[:, ai, 0]
        dx = p[:, 1] - self.agent_pos[:, ai, 1]
        return torch.stack(
            [
                (dy * fwd[:, 0] + dx * fwd[:, 1]).float() / 15.0,
                (dy * right[:, 0] + dx * right[:, 1]).float() / 15.0,
            ],
            dim=-1,
        )

    def get_scout_obs(self, eng_msgs: torch.Tensor) -> torch.Tensor:
        # Scout sees raw 2x2 wiring adj + switch/core states + batteries + gate lights + engineer pings
        adj_flat = self.adj.reshape(self.B, 4)
        sw_f = self.sw_on.float()
        core_f = self.core_on.float()
        gate_red = self.phase_to_is_red(self.gate_phase).float()
        pos_norm = self.agent_pos.float().reshape(self.B, 4) / 15.0
        eng_m_oh = F.one_hot(eng_msgs, num_classes=self.cfg.eng_vocab_size).float().reshape(self.B, -1)
        return torch.cat(
            [adj_flat, sw_f, core_f, self.energy, gate_red, pos_norm, eng_m_oh],
            dim=-1,
        )  # 4 + 2 + 2 + 2 + 2 + 4 + 10 = 26 floats

    def get_engineer_obs(self, ai: int) -> torch.Tensor:
        # Engineers DO NOT see topo / adj / master_sw / target_core!
        other = 1 - ai
        role_oh = torch.zeros((self.B, 2), device=self.device)
        role_oh[:, ai] = 1.0

        b_idx = torch.arange(self.B, device=self.device)
        fwd = self.fwd_vecs[self.agent_dir[:, ai]]
        fpos = self.agent_pos[:, ai] + fwd
        fy, fx = fpos[:, 0], fpos[:, 1]
        front_wall = self.walls[b_idx, fy, fx].float().unsqueeze(-1)

        gate_red = self.phase_to_is_red(self.gate_phase)
        ns_gate = ((fy == 3) | (fy == 4) | (fy == 11) | (fy == 12)) & (fx == 8)
        we_gate = (fy == 8) & ((fx == 3) | (fx == 4) | (fx == 11) | (fx == 12))
        front_red = ((ns_gate & gate_red[:, 0]) | (we_gate & gate_red[:, 1])).float().unsqueeze(-1)

        return torch.cat(
            [
                role_oh,
                self.energy[:, ai : ai + 1],
                self.sw_on.float(),
                self.core_on.float(),
                gate_red.float(),
                self._rel_ego(ai, self.sw_pos[0]),
                self._rel_ego(ai, self.sw_pos[1]),
                self._rel_ego(ai, self.core_pos[0]),
                self._rel_ego(ai, self.core_pos[1]),
                self._rel_ego(ai, self.chg_pos[0]),
                self._rel_ego(ai, self.chg_pos[1]),
                self._rel_ego(ai, self.agent_pos[:, other]),
                front_wall,
                front_red,
                self.agent_pos[:, ai].float() / 15.0,
            ],
            dim=-1,
        )  # 2+1+2+2+2+14+1+1+2 = 27 floats

    def get_critic_obs(self, scout_obs: torch.Tensor) -> torch.Tensor:
        topo_oh = F.one_hot(self.topo, num_classes=4).float()
        master_oh = F.one_hot(self.master_sw, num_classes=2).float()
        tgt_oh = F.one_hot(self.target_core, num_classes=2).float()
        return torch.cat([scout_obs, topo_oh, master_oh, tgt_oh], dim=-1)  # 26+8 = 34 floats

    def step(
        self, actions: torch.Tensor, spoken_count: torch.Tensor, speech_cost: float
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # actions: [B, 2] -> 0=Left, 1=Forward, 2=Right, 3=Wait
        b_idx = torch.arange(self.B, device=self.device)
        gate_red = self.phase_to_is_red(self.gate_phase)
        prev_both_sw = self.sw_on[:, 0] & self.sw_on[:, 1]

        hit_wall_cnt = torch.zeros((self.B,), device=self.device)
        hit_red = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        short_circuit = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        wrong_core = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        progress_bonus = torch.zeros((self.B,), device=self.device)

        for ai in range(2):
            act = actions[:, ai]
            is_left = act == 0
            is_fwd = act == 1
            is_right = act == 2

            nd = torch.where(is_left, (self.agent_dir[:, ai] - 1) % 4, self.agent_dir[:, ai])
            nd = torch.where(is_right, (nd + 1) % 4, nd)
            fwd = self.fwd_vecs[nd]
            cpos = torch.where(is_fwd.unsqueeze(-1), self.agent_pos[:, ai] + fwd, self.agent_pos[:, ai])

            hw = is_fwd & self.walls[b_idx, cpos[:, 0], cpos[:, 1]]
            npos = torch.where(hw.unsqueeze(-1), self.agent_pos[:, ai], cpos)
            self.agent_dir[:, ai] = nd
            self.agent_pos[:, ai] = npos
            hit_wall_cnt = hit_wall_cnt + hw.float()

            drain = torch.where(
                is_fwd,
                torch.full((self.B,), self.cfg.energy_drain_fwd, device=self.device),
                torch.where(
                    is_left | is_right,
                    torch.full((self.B,), self.cfg.energy_drain_turn, device=self.device),
                    torch.full((self.B,), self.cfg.energy_drain_wait, device=self.device),
                ),
            )
            self.energy[:, ai] = (self.energy[:, ai] - drain).clamp(min=0.0)

            # Chargers
            for ci in range(2):
                on_ch = (npos[:, 0] == self.chg_pos[ci, 0]) & (npos[:, 1] == self.chg_pos[ci, 1])
                low_refill = on_ch & (self.energy[:, ai] < 0.45)
                progress_bonus = progress_bonus + 0.15 * low_refill.float()
                self.energy[:, ai] = torch.where(on_ch, torch.ones_like(self.energy[:, ai]), self.energy[:, ai])

            # Red airlocks
            ns_g = ((npos[:, 0] == 3) | (npos[:, 0] == 4) | (npos[:, 0] == 11) | (npos[:, 0] == 12)) & (npos[:, 1] == 8)
            we_g = (npos[:, 0] == 8) & ((npos[:, 1] == 3) | (npos[:, 1] == 4) | (npos[:, 1] == 11) | (npos[:, 1] == 12))
            hit_red = hit_red | (ns_g & gate_red[:, 0]) | (we_g & gate_red[:, 1])

            # Switches (S0, S1)
            for si in range(2):
                on_s = (npos[:, 0] == self.sw_pos[si, 0]) & (npos[:, 1] == self.sw_pos[si, 1])
                bad_1n = on_s & (self.topo == 1) & (self.master_sw != si)
                short_circuit = short_circuit | bad_1n

                valid_flip = on_s & (~bad_1n) & (~self.sw_on[:, si])
                progress_bonus = progress_bonus + 0.8 * valid_flip.float()
                self.sw_on[:, si] = self.sw_on[:, si] | (on_s & (~bad_1n))

            # Cores (C0, C1)
            both_sw = self.sw_on[:, 0] & self.sw_on[:, 1]
            for ci in range(2):
                on_c = (npos[:, 0] == self.core_pos[ci, 0]) & (npos[:, 1] == self.core_pos[ci, 1])
                bad_n1 = on_c & both_sw & (self.topo == 2) & (self.target_core != ci)
                wrong_core = wrong_core | bad_n1

                good_c = on_c & both_sw & (
                    ((self.topo == 2) & (self.target_core == ci)) | (self.topo == 3)
                )
                first_c = good_c & (~self.core_on[:, ci])
                progress_bonus = progress_bonus + 0.9 * first_c.float()
                self.core_on[:, ci] = self.core_on[:, ci] | good_c

        self.steps = self.steps + 1
        battery_dead = (self.energy[:, 0] <= 0.0) | (self.energy[:, 1] <= 0.0)

        now_both_sw = self.sw_on[:, 0] & self.sw_on[:, 1]
        # Avoid discontinuous negative shaping jump when core objectives unlock in N:1 / N:M
        phase_flip = (~prev_both_sw) & now_both_sw & ((self.topo == 2) | (self.topo == 3))

        win_0 = (self.topo == 0) & self.sw_on[:, 0] & self.sw_on[:, 1]
        win_1 = (self.topo == 1) & self.sw_on[b_idx, self.master_sw] & (~short_circuit)
        win_2 = (self.topo == 2) & self.sw_on[:, 0] & self.sw_on[:, 1] & self.core_on[b_idx, self.target_core]
        win_3 = (self.topo == 3) & self.sw_on[:, 0] & self.sw_on[:, 1] & self.core_on[:, 0] & self.core_on[:, 1]
        win = (win_0 | win_1 | win_2 | win_3) & (~short_circuit) & (~wrong_core) & (~hit_red) & (~battery_dead)

        fail = short_circuit | wrong_core | hit_red | battery_dead
        timeout = (self.steps >= self.cfg.max_steps) & (~win) & (~fail)
        done = win | fail | timeout

        curr_dist = self._compute_team_dist()
        shaping = torch.where(
            done | phase_flip,
            torch.zeros_like(curr_dist),
            0.14 * (self.prev_team_dist - curr_dist),
        )
        self.prev_team_dist = curr_dist

        reward = (
            -0.02
            - 0.04 * hit_wall_cnt
            + shaping
            + progress_bonus
            + 4.0 * win.float()
            - 2.0 * short_circuit.float()
            - 2.0 * wrong_core.float()
            - 0.8 * hit_red.float()
            - 1.2 * battery_dead.float()
            - speech_cost * spoken_count.float()
        )

        info = {
            "win": win,
            "short_circuit": short_circuit,
            "wrong_core": wrong_core,
            "hit_red": hit_red,
            "battery_dead": battery_dead,
            "timeout": timeout,
            "both_sw": now_both_sw,
            "topo": self.topo.clone(),
        }

        self.gate_phase = (self.gate_phase + 1) % 12
        if done.any():
            self.reset_envs(done)
        return reward, done, info