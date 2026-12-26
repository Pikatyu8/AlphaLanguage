from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.core.config import TacticalConfig
from src.v14_ma_tactical.listener_tac import TacticalListener
from src.v14_ma_tactical.tactical_vocab import (
    TACTICAL_ACTIONS,
    TACTICAL_CONDS,
    TACTICAL_ENTITIES,
    TACTICAL_ROOMS,
    TACTICAL_SIGNALS,
    TacticalVocab,
    render_tactical_briefings,
    sample_tactical_missions,
)

NUM_TAC_ACTIONS = 4 + len(TACTICAL_ACTIONS)  # 0..3 move/wait, 4..9 tool actions

def compute_tactical_obs_dim() -> int:
    # decoded: arity(4)+haz(3) + 3*(6+6+6+6+6) = 97
    # self: role(2)+en(1)+pos(2)+gates(3)+front(3) + rel(patrols=4,chg=4,other=2) = 21
    # per shuffled station (4): rel(2)+ent(6)+sig(6)+cond(6)+room(6)+on(1)+done(1) + 3*5 matches = 43 -> 172
    return 97 + 21 + 4 * 43  # 290

def compute_tactical_critic_dim() -> int:
    # obs + arity(4) + haz(3) + obj_slot_map(16) + obj_unlocked(4)
    return compute_tactical_obs_dim() + 27  # 317

class TacticalStation20:
    fwd_vecs: torch.Tensor
    right_vecs: torch.Tensor
    walls: torch.Tensor
    all_pairs_bfs: torch.Tensor
    chg_pos: torch.Tensor
    room_cells: List[torch.Tensor]
    bank_cells: List[List[Tuple[int, int]]]
    gate_phase: torch.Tensor
    arity: torch.Tensor
    hazard_bank: torch.Tensor
    obj_pos: torch.Tensor          # [B, 4, 2] -> 0=O1, 1=O2, 2=O3, 3=Decoy
    obj_attrs: torch.Tensor        # [B, 4, 5] -> ent, sig, cond, act, room
    obj_perm: torch.Tensor         # [B, 4] shuffled order for Engineers
    st_done: torch.Tensor          # [B, 4] bool
    decoded_probs: torch.Tensor    # [B, 97]
    decoded_dict: Dict[str, torch.Tensor]
    brief_ids: torch.Tensor        # [B, max_seq_len]
    brief_texts: List[str]
    agent_pos: torch.Tensor        # [B, 2, 2]
    agent_dir: torch.Tensor        # [B, 2]
    energy: torch.Tensor           # [B, 2]
    patrol_x: torch.Tensor         # [B, 2]
    patrol_dx: torch.Tensor        # [B, 2]
    steps: torch.Tensor
    prev_team_dist: torch.Tensor
    curriculum_prob: float
    mute_brief: bool

    def __init__(
        self,
        cfg: TacticalConfig,
        listener: TacticalListener,
        vocab: TacticalVocab,
        device: torch.device,
        num_envs: int | None = None,
        mute_brief: bool = False,
    ):
        self.cfg = cfg
        self.listener = listener
        self.vocab = vocab
        self.device = device
        self.B = num_envs if num_envs is not None else cfg.num_envs
        self.G = cfg.grid_size  # 20
        self.curriculum_prob = 0.0
        self.mute_brief = mute_brief

        self.fwd_vecs = torch.tensor(
            [[-1, 0], [0, 1], [1, 0], [0, -1]], dtype=torch.long, device=device
        )
        self.right_vecs = torch.tensor(
            [[0, 1], [1, 0], [0, -1], [-1, 0]], dtype=torch.long, device=device
        )
        self.chg_pos = torch.tensor([[5, 5], [14, 10]], dtype=torch.long, device=device)

        # 6-room 20x20 station: vertical walls x=7, x=13; horizontal wall y=10
        base_w = torch.ones((self.G, self.G), dtype=torch.bool, device=device)
        base_w[1:-1, 1:-1] = False
        base_w[1:-1, 7] = True
        base_w[1:-1, 13] = True
        base_w[10, 1:-1] = True

        self.bank_cells = [
            [(4, 7), (5, 7), (14, 7), (15, 7)],                         # Bank 0 (x=7)
            [(4, 13), (5, 13), (14, 13), (15, 13)],                     # Bank 1 (x=13)
            [(10, 3), (10, 4), (10, 10), (10, 11), (10, 16), (10, 17)], # Bank 2 (y=10)
        ]
        for cells in self.bank_cells:
            for gy, gx in cells:
                base_w[gy, gx] = False

        self.walls = base_w.unsqueeze(0).expand(self.B, -1, -1).contiguous()
        self.all_pairs_bfs = self._build_all_pairs_bfs(base_w)

        # Candidate station cells per room (clear of walls, airlocks, chargers, and patrol rows y=6, y=16)
        self.room_cells = [
            torch.tensor([[y, x] for y in (2, 3, 4, 8) for x in (2, 3, 4, 5)], device=device),      # 0: northwest
            torch.tensor([[y, x] for y in (2, 3, 4, 8) for x in (9, 10, 11)], device=device),       # 1: center
            torch.tensor([[y, x] for y in (2, 3, 4, 8) for x in (15, 16, 17)], device=device),      # 2: northeast
            torch.tensor([[y, x] for y in (12, 13, 14, 17) for x in (2, 3, 4, 5)], device=device),  # 3: southwest
            torch.tensor([[y, x] for y in (12, 13, 17) for x in (9, 10, 11)], device=device),       # 4: south
            torch.tensor([[y, x] for y in (12, 13, 14, 17) for x in (15, 16, 17)], device=device),  # 5: southeast
        ]

        self.gate_phase = torch.zeros((self.B, 3), dtype=torch.long, device=device)
        self.arity = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.hazard_bank = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.obj_pos = torch.zeros((self.B, 4, 2), dtype=torch.long, device=device)
        self.obj_attrs = torch.zeros((self.B, 4, 5), dtype=torch.long, device=device)
        self.obj_perm = torch.zeros((self.B, 4), dtype=torch.long, device=device)
        self.st_done = torch.zeros((self.B, 4), dtype=torch.bool, device=device)
        self.decoded_probs = torch.zeros((self.B, 97), device=device)
        self.decoded_dict = {}
        self.brief_ids = torch.zeros((self.B, cfg.max_seq_len), dtype=torch.long, device=device)
        self.brief_texts = [""] * self.B
        self.agent_pos = torch.zeros((self.B, 2, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.energy = torch.ones((self.B, 2), device=device)
        self.patrol_x = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.patrol_dx = torch.ones((self.B, 2), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.prev_team_dist = torch.zeros((self.B,), device=device)

        self.reset_all()

    def _build_all_pairs_bfs(self, base_w: torch.Tensor) -> torch.Tensor:
        # Precompute exact shortest distances between every pair of cells [20, 20, 20, 20] (~0.6 MB)
        G = self.G
        passable = (~base_w).view(1, G, G)
        dist = torch.full((G * G, G, G), 99.0, device=self.device)
        idx = torch.arange(G * G, device=self.device)
        dist[idx, idx // G, idx % G] = 0.0
        for _ in range(36):
            up = F.pad(dist[:, :-1, :], (0, 0, 1, 0), value=99.0)
            down = F.pad(dist[:, 1:, :], (0, 0, 0, 1), value=99.0)
            left = F.pad(dist[:, :, :-1], (1, 0, 0, 0), value=99.0)
            right = F.pad(dist[:, :, 1:], (0, 1, 0, 0), value=99.0)
            nbr = torch.minimum(torch.minimum(up, down), torch.minimum(left, right)) + 1.0
            dist = torch.where(passable, torch.minimum(dist, nbr), 99.0)
        return dist.view(G, G, G, G)

    def _gate_is_red(self) -> torch.Tensor:
        # Normal banks: 12-step cycle (0..8 open, 9..11 red).
        # Hazard bank: 10-step cycle (0..2 open, 3..9 red -> 70% lockdown).
        is_haz = torch.arange(3, device=self.device).unsqueeze(0) == self.hazard_bank.unsqueeze(1)
        haz_red = (self.gate_phase % 10) >= 3
        norm_red = (self.gate_phase % 12) >= 9
        return torch.where(is_haz, haz_red, norm_red)

    def _compute_unlocked(self) -> torch.Tensor:
        # Returns [B, 4] bool for [O1, O2, O3, Decoy]
        d0 = self.st_done[:, 0]
        d1 = self.st_done[:, 1]
        a = self.arity
        u0 = torch.ones_like(d0)
        u1 = ((a == 0) & d0) | ((a == 1) & d0) | (a == 2) | (a == 3)
        u2 = ((a == 0) & d0 & d1) | ((a == 1) & d0) | ((a == 2) & d0 & d1) | (a == 3)
        u3 = torch.zeros_like(d0)
        return torch.stack([u0, u1, u2, u3], dim=1)

    def _compute_team_dist(self) -> torch.Tensor:
        unl = self._compute_unlocked()
        need = unl & (~self.st_done)  # [B, 4]
        p0y, p0x = self.agent_pos[:, 0, 0], self.agent_pos[:, 0, 1]
        p1y, p1x = self.agent_pos[:, 1, 0], self.agent_pos[:, 1, 1]
        total = torch.zeros((self.B,), device=self.device)
        for oi in range(3):
            ty, tx = self.obj_pos[:, oi, 0], self.obj_pos[:, oi, 1]
            d0 = self.all_pairs_bfs[ty, tx, p0y, p0x]
            d1 = self.all_pairs_bfs[ty, tx, p1y, p1x]
            total = total + need[:, oi].float() * torch.minimum(d0, d1)
        return total

    def reset_all(self):
        self.reset_envs(torch.ones((self.B,), dtype=torch.bool, device=self.device))

    @torch.no_grad()
    def reset_envs(self, mask: torch.Tensor):
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        K = idx.numel()
        if K == 0:
            return
        b_k = torch.arange(K, device=self.device)

        missions = sample_tactical_missions(K, self.device)
        brief_ids, b_texts = render_tactical_briefings(
            self.vocab, missions, self.cfg.max_seq_len, self.device
        )
        listen_ids = torch.zeros_like(brief_ids) if self.mute_brief else brief_ids
        self.listener.eval()
        dp = self.listener.decode_briefing_probs(listen_ids)

        flat_parts = [dp["arity"], dp["hazard_bank"]]
        for oi in range(1, 4):
            for suf in ("ent", "sig", "cond", "act", "room"):
                flat_parts.append(dp[f"o{oi}_{suf}"])
        dp_flat = torch.cat(flat_parts, dim=-1)  # [K, 97]

        # Build 4 physical stations: 0..2 = O1..O3, 3 = Decoy in a 4th distinct room
        opos = torch.zeros((K, 4, 2), dtype=torch.long, device=self.device)
        oattrs = torch.zeros((K, 4, 5), dtype=torch.long, device=self.device)
        used_rooms = torch.zeros((K, 6), dtype=torch.bool, device=self.device)
        for oi in range(3):
            r_col = missions[f"o{oi + 1}_room"]
            oattrs[:, oi, 0] = missions[f"o{oi + 1}_ent"]
            oattrs[:, oi, 1] = missions[f"o{oi + 1}_sig"]
            oattrs[:, oi, 2] = missions[f"o{oi + 1}_cond"]
            oattrs[:, oi, 3] = missions[f"o{oi + 1}_act"]
            oattrs[:, oi, 4] = r_col
            used_rooms[b_k, r_col] = True

        # Pick 4th unused room for Decoy
        decoy_scores = torch.rand((K, 6), device=self.device) - used_rooms.float() * 10.0
        decoy_room = decoy_scores.argmax(dim=-1)
        oattrs[:, 3, 0] = torch.randint(0, len(TACTICAL_ENTITIES), (K,), device=self.device)
        oattrs[:, 3, 1] = torch.randint(0, len(TACTICAL_SIGNALS), (K,), device=self.device)
        oattrs[:, 3, 2] = torch.randint(0, len(TACTICAL_CONDS), (K,), device=self.device)
        oattrs[:, 3, 3] = torch.randint(0, len(TACTICAL_ACTIONS), (K,), device=self.device)
        oattrs[:, 3, 4] = decoy_room

        # Sample physical cell inside each station's assigned room
        for oi in range(4):
            rm_col = oattrs[:, oi, 4]
            for r_id in range(6):
                rm = rm_col == r_id
                if rm.any():
                    cells = self.room_cells[r_id]
                    pick = torch.randint(0, cells.size(0), (int(rm.sum().item()),), device=self.device)
                    opos[rm, oi] = cells[pick]

        # Standard spawn in West rooms (NW and SW)
        swap = torch.rand((K,), device=self.device) < 0.5
        ay0 = torch.randint(6, 9, (K,), device=self.device)
        ax0 = torch.randint(2, 5, (K,), device=self.device)
        ay1 = torch.randint(12, 15, (K,), device=self.device)
        ax1 = torch.randint(2, 5, (K,), device=self.device)
        apos = torch.zeros((K, 2, 2), dtype=torch.long, device=self.device)
        apos[:, 0, 0] = torch.where(swap, ay1, ay0)
        apos[:, 0, 1] = torch.where(swap, ax1, ax0)
        apos[:, 1, 0] = torch.where(swap, ay0, ay1)
        apos[:, 1, 1] = torch.where(swap, ax0, ax1)

        if self.curriculum_prob > 0.0:
            use_c = torch.rand((K,), device=self.device) < self.curriculum_prob
            if use_c.any():
                # Spawn right on/near O1 and O2 so tool actions 4..9 are discovered immediately
                apos[use_c, 0] = opos[use_c, 0]
                apos[use_c, 1] = opos[use_c, 1]

        operm = torch.rand((K, 4), device=self.device).argsort(dim=-1)

        self.arity[idx] = missions["arity"]
        self.hazard_bank[idx] = missions["hazard_bank"]
        self.obj_pos[idx] = opos
        self.obj_attrs[idx] = oattrs
        self.obj_perm[idx] = operm
        self.st_done[idx] = False
        self.decoded_probs[idx] = dp_flat
        self.brief_ids[idx] = brief_ids
        for ki, ei in enumerate(idx.cpu().tolist()):
            self.brief_texts[ei] = b_texts[ki]

        self.agent_pos[idx] = apos
        self.agent_dir[idx] = torch.randint(0, 4, (K, 2), device=self.device)
        self.energy[idx] = 1.0
        self.gate_phase[idx] = torch.randint(0, 12, (K, 3), device=self.device)
        self.patrol_x[idx, 0] = torch.randint(8, 13, (K,), device=self.device)
        self.patrol_x[idx, 1] = torch.randint(8, 13, (K,), device=self.device)
        self.patrol_dx[idx, 0] = torch.where(torch.rand((K,), device=self.device) < 0.5, 1, -1)
        self.patrol_dx[idx, 1] = torch.where(torch.rand((K,), device=self.device) < 0.5, 1, -1)
        self.steps[idx] = 0
        self.prev_team_dist[idx] = self._compute_team_dist()[idx]

    def _rel_ego(self, ai: int, pt: torch.Tensor) -> torch.Tensor:
        fwd = self.fwd_vecs[self.agent_dir[:, ai]]
        right = self.right_vecs[self.agent_dir[:, ai]]
        p = pt.unsqueeze(0) if pt.dim() == 1 else pt
        dy = p[:, 0] - self.agent_pos[:, ai, 0]
        dx = p[:, 1] - self.agent_pos[:, ai, 1]
        return torch.stack(
            [
                (dy * fwd[:, 0] + dx * fwd[:, 1]).float() / 19.0,
                (dy * right[:, 0] + dx * right[:, 1]).float() / 19.0,
            ],
            dim=-1,
        )

    def _patrol_positions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        p0 = torch.stack([torch.full((self.B,), 6, device=self.device, dtype=torch.long), self.patrol_x[:, 0]], dim=-1)
        p1 = torch.stack([torch.full((self.B,), 16, device=self.device, dtype=torch.long), self.patrol_x[:, 1]], dim=-1)
        return p0, p1

    def _is_gate_red_at(self, py: torch.Tensor, px: torch.Tensor, gate_red: torch.Tensor) -> torch.Tensor:
        b0 = ((py == 4) | (py == 5) | (py == 14) | (py == 15)) & (px == 7)
        b1 = ((py == 4) | (py == 5) | (py == 14) | (py == 15)) & (px == 13)
        b2 = (py == 10) & ((px == 3) | (px == 4) | (px == 10) | (px == 11) | (px == 16) | (px == 17))
        return (b0 & gate_red[:, 0]) | (b1 & gate_red[:, 1]) | (b2 & gate_red[:, 2])

    def get_obs(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # Returns (eng_obs [B, 2, 290], critic_obs [B, 2, 317])
        b_idx = torch.arange(self.B, device=self.device)
        gate_red = self._gate_is_red()
        p0, p1 = self._patrol_positions()
        unlocked = self._compute_unlocked()

        shuf_pos = self.obj_pos[b_idx.unsqueeze(-1), self.obj_perm]
        shuf_attrs = self.obj_attrs[b_idx.unsqueeze(-1), self.obj_perm]
        shuf_done = self.st_done[b_idx.unsqueeze(-1), self.obj_perm].float()
        shuf_unl = unlocked[b_idx.unsqueeze(-1), self.obj_perm].float()

        # Slice TacticalListener probabilities for match scoring (zero GT leak!)
        dp = self.decoded_probs
        o_slices = []
        off = 7
        for _ in range(3):
            o_slices.append((dp[:, off : off + 6], dp[:, off + 6 : off + 12], dp[:, off + 12 : off + 18], dp[:, off + 24 : off + 30]))
            off += 30

        # Critic-only ground-truth mapping (shuffled slot -> one-hot [O1, O2, O3, Decoy])
        slot_map = F.one_hot(self.obj_perm, num_classes=4).float().reshape(self.B, 16)
        c_extra = torch.cat(
            [
                F.one_hot(self.arity, 4).float(),
                F.one_hot(self.hazard_bank, 3).float(),
                slot_map,
                shuf_unl,
            ],
            dim=-1,
        )  # 27 floats

        eng_list = []
        crit_list = []
        for ai in range(2):
            other = 1 - ai
            role_oh = torch.zeros((self.B, 2), device=self.device)
            role_oh[:, ai] = 1.0

            fwd = self.fwd_vecs[self.agent_dir[:, ai]]
            fpos = self.agent_pos[:, ai] + fwd
            fy, fx = fpos[:, 0], fpos[:, 1]
            front_wall = self.walls[b_idx, fy, fx].float().unsqueeze(-1)
            front_red = self._is_gate_red_at(fy, fx, gate_red).float().unsqueeze(-1)
            front_pat = (
                ((fy == p0[:, 0]) & (fx == p0[:, 1]))
                | ((fy == p1[:, 0]) & (fx == p1[:, 1]))
            ).float().unsqueeze(-1)

            self_vec = torch.cat(
                [
                    role_oh,
                    self.energy[:, ai : ai + 1],
                    self.agent_pos[:, ai].float() / 19.0,
                    gate_red.float(),
                    front_wall,
                    front_red,
                    front_pat,
                    self._rel_ego(ai, p0),
                    self._rel_ego(ai, p1),
                    self._rel_ego(ai, self.chg_pos[0]),
                    self._rel_ego(ai, self.chg_pos[1]),
                    self._rel_ego(ai, self.agent_pos[:, other]),
                ],
                dim=-1,
            )  # 21 floats

            st_feats = []
            for si in range(4):
                ent_oh = F.one_hot(shuf_attrs[:, si, 0], 6).float()
                sig_oh = F.one_hot(shuf_attrs[:, si, 1], 6).float()
                cnd_oh = F.one_hot(shuf_attrs[:, si, 2], 6).float()
                rm_oh = F.one_hot(shuf_attrs[:, si, 4], 6).float()
                on_st = (
                    (self.agent_pos[:, ai, 0] == shuf_pos[:, si, 0])
                    & (self.agent_pos[:, ai, 1] == shuf_pos[:, si, 1])
                ).float().unsqueeze(-1)
                dn_st = shuf_done[:, si : si + 1]

                matches = []
                for de, ds, dc, dr in o_slices:
                    me = (de * ent_oh).sum(dim=-1, keepdim=True)
                    ms = (ds * sig_oh).sum(dim=-1, keepdim=True)
                    mc = (dc * cnd_oh).sum(dim=-1, keepdim=True)
                    mr = (dr * rm_oh).sum(dim=-1, keepdim=True)
                    mt = me * ms * mc * mr
                    matches.extend([me, ms, mc, mr, mt])

                st_feats.append(
                    torch.cat(
                        [self._rel_ego(ai, shuf_pos[:, si]), ent_oh, sig_oh, cnd_oh, rm_oh, on_st, dn_st, *matches],
                        dim=-1,
                    )
                )

            obs_i = torch.cat([dp, self_vec, *st_feats], dim=-1)
            eng_list.append(obs_i)
            crit_list.append(torch.cat([obs_i, c_extra], dim=-1))

        return torch.stack(eng_list, dim=1), torch.stack(crit_list, dim=1)

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # actions: [B, 2] -> 0=L, 1=F, 2=R, 3=Wait, 4..9=tool actions
        b_idx = torch.arange(self.B, device=self.device)
        gate_red = self._gate_is_red()
        p0, p1 = self._patrol_positions()
        prev_done = self.st_done.clone()

        hit_wall_cnt = torch.zeros((self.B,), device=self.device)
        hit_red = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        hit_patrol = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        wrong_fault = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        progress_bonus = torch.zeros((self.B,), device=self.device)

        for ai in range(2):
            act = actions[:, ai]
            is_left = act == 0
            is_fwd = act == 1
            is_right = act == 2
            is_tool = act >= 4
            tool_id = (act - 4).clamp(min=0)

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
                is_tool,
                torch.full((self.B,), self.cfg.energy_drain_tool, device=self.device),
                torch.where(
                    is_fwd,
                    torch.full((self.B,), self.cfg.energy_drain_fwd, device=self.device),
                    torch.where(
                        is_left | is_right,
                        torch.full((self.B,), self.cfg.energy_drain_turn, device=self.device),
                        torch.full((self.B,), self.cfg.energy_drain_wait, device=self.device),
                    ),
                ),
            )
            self.energy[:, ai] = (self.energy[:, ai] - drain).clamp(min=0.0)

            # Chargers
            for ci in range(2):
                on_ch = (npos[:, 0] == self.chg_pos[ci, 0]) & (npos[:, 1] == self.chg_pos[ci, 1])
                low_ref = on_ch & (self.energy[:, ai] < 0.45)
                progress_bonus = progress_bonus + 0.15 * low_ref.float()
                self.energy[:, ai] = torch.where(on_ch, torch.ones_like(self.energy[:, ai]), self.energy[:, ai])

            # Hazards: red airlock & patrol collision
            hit_red = hit_red | self._is_gate_red_at(npos[:, 0], npos[:, 1], gate_red)
            on_p0 = (npos[:, 0] == p0[:, 0]) & (npos[:, 1] == p0[:, 1])
            on_p1 = (npos[:, 0] == p1[:, 0]) & (npos[:, 1] == p1[:, 1])
            hit_patrol = hit_patrol | on_p0 | on_p1

            # Tool interaction on physical stations
            unlocked = self._compute_unlocked()
            for oi in range(4):
                on_o = is_tool & (npos[:, 0] == self.obj_pos[:, oi, 0]) & (npos[:, 1] == self.obj_pos[:, oi, 1])
                if oi == 3:
                    wrong_fault = wrong_fault | on_o
                else:
                    fresh = on_o & (~self.st_done[:, oi])
                    bad_order = fresh & (~unlocked[:, oi])
                    bad_tool = fresh & unlocked[:, oi] & (tool_id != self.obj_attrs[:, oi, 3])
                    good = fresh & unlocked[:, oi] & (tool_id == self.obj_attrs[:, oi, 3])
                    wrong_fault = wrong_fault | bad_order | bad_tool
                    progress_bonus = progress_bonus + 2.0 * good.float()
                    self.st_done[:, oi] = self.st_done[:, oi] | good

        # Advance moving patrol drones (bounce across x=8..12)
        for pi in range(2):
            nx = self.patrol_x[:, pi] + self.patrol_dx[:, pi]
            hit_hi = nx > 12
            hit_lo = nx < 8
            self.patrol_dx[:, pi] = torch.where(hit_hi, -1, torch.where(hit_lo, 1, self.patrol_dx[:, pi]))
            self.patrol_x[:, pi] = nx.clamp(8, 12)

        self.steps = self.steps + 1
        battery_dead = (self.energy[:, 0] <= 0.0) | (self.energy[:, 1] <= 0.0)
        fail = wrong_fault | hit_red | hit_patrol | battery_dead
        win = self.st_done[:, 0] & self.st_done[:, 1] & self.st_done[:, 2] & (~fail)
        timeout = (self.steps >= self.cfg.max_steps) & (~win) & (~fail)
        done = win | fail | timeout

        phase_flip = (self.st_done != prev_done).any(dim=-1)
        curr_dist = self._compute_team_dist()
        shaping = torch.where(
            done | phase_flip,
            torch.zeros_like(curr_dist),
            0.12 * (self.prev_team_dist - curr_dist),
        )
        self.prev_team_dist = curr_dist

        reward = (
            -0.02
            - 0.04 * hit_wall_cnt
            + shaping
            + progress_bonus
            + 6.0 * win.float()
            - 0.9 * wrong_fault.float()
            - 0.6 * hit_red.float()
            - 0.6 * hit_patrol.float()
            - 0.8 * battery_dead.float()
        )

        info = {
            "win": win,
            "wrong_fault": wrong_fault,
            "hit_red": hit_red,
            "hit_patrol": hit_patrol,
            "battery_dead": battery_dead,
            "timeout": timeout,
            "arity": self.arity.clone(),
        }

        self.gate_phase = (self.gate_phase + 1) % 60
        if done.any():
            self.reset_envs(done)
        return reward, done, info