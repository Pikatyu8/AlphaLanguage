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
    # self: role(2)+en(1)+pos(2)+gates(3)+walls(front,left,right=3)+front(red,pat=2)
    #       + rel(patrols=4,chg=4,other=2)+patrol_dx(2)
    #       + stand_ready(1)+stand_tool(6)+rel_best_ready(2)+nav_ego(2)+nav_dist(1) = 37
    # per shuffled station (4): rel(2)+ent(6)+sig(6)+cond(6)+room(6)+on(1)+done(1)
    #                           + 3*5 matches + ready(1)+req_tool(6) = 50 -> 200
    return 97 + 37 + 4 * 50  # 334


def compute_tactical_critic_dim() -> int:
    # obs + arity(4) + haz(3) + obj_slot_map(16) + obj_unlocked(4)
    return compute_tactical_obs_dim() + 27  # 361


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
    brief_ids: torch.Tensor        # [B, max_seq_len]
    brief_texts: List[str]
    agent_pos: torch.Tensor        # [B, 2, 2]
    agent_dir: torch.Tensor        # [B, 2]
    energy: torch.Tensor           # [B, 2]
    patrol_x: torch.Tensor         # [B, 2]
    patrol_dx: torch.Tensor        # [B, 2]
    steps: torch.Tensor
    prev_agent_dist: torch.Tensor  # [B, 2]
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
        self.brief_ids = torch.zeros((self.B, cfg.max_seq_len), dtype=torch.long, device=device)
        self.brief_texts = [""] * self.B
        self.agent_pos = torch.zeros((self.B, 2, 2), dtype=torch.long, device=device)
        self.agent_dir = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.energy = torch.ones((self.B, 2), device=device)
        self.patrol_x = torch.zeros((self.B, 2), dtype=torch.long, device=device)
        self.patrol_dx = torch.ones((self.B, 2), dtype=torch.long, device=device)
        self.steps = torch.zeros((self.B,), dtype=torch.long, device=device)
        self.prev_agent_dist = torch.zeros((self.B, 2), device=device)

        self.reset_all()

    def _build_all_pairs_bfs(self, base_w: torch.Tensor) -> torch.Tensor:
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

    @staticmethod
    def _compute_unlocked_from(arity: torch.Tensor, st_done: torch.Tensor) -> torch.Tensor:
        d0 = st_done[:, 0]
        d1 = st_done[:, 1]
        u0 = torch.ones_like(d0)
        u1 = ((arity == 0) & d0) | ((arity == 1) & d0) | (arity == 2) | (arity == 3)
        u2 = ((arity == 0) & d0 & d1) | ((arity == 1) & d0) | ((arity == 2) & d0 & d1) | (arity == 3)
        u3 = torch.zeros_like(d0)
        return torch.stack([u0, u1, u2, u3], dim=1)

    def _compute_unlocked(self) -> torch.Tensor:
        return self._compute_unlocked_from(self.arity, self.st_done)

    def _compute_agent_dists(self) -> torch.Tensor:
        # Per-agent BFS distance to its nearest unlocked undone objective (training shaping only)
        unl = self._compute_unlocked()
        need = unl & (~self.st_done)  # [B, 4]
        out = []
        for ai in range(2):
            py, px = self.agent_pos[:, ai, 0], self.agent_pos[:, ai, 1]
            d_list = []
            for oi in range(3):
                ty, tx = self.obj_pos[:, oi, 0], self.obj_pos[:, oi, 1]
                d = self.all_pairs_bfs[ty, tx, py, px]
                d_list.append(torch.where(need[:, oi], d, torch.full_like(d, 99.0)))
            d_min = torch.stack(d_list, dim=1).min(dim=1).values
            out.append(torch.where(d_min < 90.0, d_min, torch.zeros_like(d_min)))
        return torch.stack(out, dim=1)  # [B, 2]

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

        decoy_scores = torch.rand((K, 6), device=self.device) - used_rooms.float() * 10.0
        decoy_room = decoy_scores.argmax(dim=-1)
        oattrs[:, 3, 0] = torch.randint(0, len(TACTICAL_ENTITIES), (K,), device=self.device)
        oattrs[:, 3, 1] = torch.randint(0, len(TACTICAL_SIGNALS), (K,), device=self.device)
        oattrs[:, 3, 2] = torch.randint(0, len(TACTICAL_CONDS), (K,), device=self.device)
        oattrs[:, 3, 3] = torch.randint(0, len(TACTICAL_ACTIONS), (K,), device=self.device)
        oattrs[:, 3, 4] = decoy_room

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

        st_done_k = torch.zeros((K, 4), dtype=torch.bool, device=self.device)
        if self.curriculum_prob > 0.0:
            use_c = torch.rand((K,), device=self.device) < self.curriculum_prob
            if use_c.any():
                # Pre-complete O1 / O2 in a subset so engineers learn O1, O2, O3, and final win immediately
                r_c = torch.rand((K,), device=self.device)
                st_done_k[use_c & (r_c < 0.55), 0] = True
                st_done_k[use_c & (r_c < 0.25), 1] = True

                # Spawn strictly on UNLOCKED, undone objectives (never on a locked station!)
                unl_k = self._compute_unlocked_from(missions["arity"], st_done_k)
                need_k = (unl_k[:, :3] & (~st_done_k[:, :3])).float()
                t0 = (need_k * (1.0 + torch.rand((K, 3), device=self.device))).argmax(dim=-1)
                t0_oh = F.one_hot(t0, num_classes=3).float()
                # Prefer a distinct second unlocked objective when >=2 exist
                t1 = (need_k * (1.0 + torch.rand((K, 3), device=self.device)) - 0.5 * t0_oh).argmax(dim=-1)
                apos[use_c, 0] = opos[use_c, t0[use_c]]
                apos[use_c, 1] = opos[use_c, t1[use_c]]

        operm = torch.rand((K, 4), device=self.device).argsort(dim=-1)

        self.arity[idx] = missions["arity"]
        self.hazard_bank[idx] = missions["hazard_bank"]
        self.obj_pos[idx] = opos
        self.obj_attrs[idx] = oattrs
        self.obj_perm[idx] = operm
        self.st_done[idx] = st_done_k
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
        self.prev_agent_dist[idx] = self._compute_agent_dists()[idx]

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
        # Returns (eng_obs [B, 2, 334], critic_obs [B, 2, 361])
        b_idx = torch.arange(self.B, device=self.device)
        gate_red = self._gate_is_red()
        p0, p1 = self._patrol_positions()
        unlocked = self._compute_unlocked()

        shuf_pos = self.obj_pos[b_idx.unsqueeze(-1), self.obj_perm]
        shuf_attrs = self.obj_attrs[b_idx.unsqueeze(-1), self.obj_perm]
        shuf_done = self.st_done[b_idx.unsqueeze(-1), self.obj_perm].float()
        shuf_unl = unlocked[b_idx.unsqueeze(-1), self.obj_perm].float()

        # Pure listener-decoded probabilities (ZERO ground-truth leak; blinded when mute_brief=True!)
        dp = self.decoded_probs
        dp_ar = dp[:, 0:4]
        o_slices = []
        off = 7
        for _ in range(3):
            o_slices.append(
                (
                    dp[:, off : off + 6],       # ent
                    dp[:, off + 6 : off + 12],  # sig
                    dp[:, off + 12 : off + 18], # cond
                    dp[:, off + 18 : off + 24], # act (tool)
                    dp[:, off + 24 : off + 30], # room
                )
            )
            off += 30

        # Precompute attribute one-hots & belief match matrix across the 4 shuffled stations
        ent_ohs, sig_ohs, cnd_ohs, rm_ohs = [], [], [], []
        mt_mat: List[List[torch.Tensor]] = []
        match_vecs: List[List[torch.Tensor]] = []
        req_list: List[torch.Tensor] = []

        for si in range(4):
            ent_oh = F.one_hot(shuf_attrs[:, si, 0], 6).float()
            sig_oh = F.one_hot(shuf_attrs[:, si, 1], 6).float()
            cnd_oh = F.one_hot(shuf_attrs[:, si, 2], 6).float()
            rm_oh = F.one_hot(shuf_attrs[:, si, 4], 6).float()
            ent_ohs.append(ent_oh)
            sig_ohs.append(sig_oh)
            cnd_ohs.append(cnd_oh)
            rm_ohs.append(rm_oh)

            mts_si = []
            mvec_si = []
            req_si = torch.zeros((self.B, 6), device=self.device)
            for de, ds, dc, da, dr in o_slices:
                me = (de * ent_oh).sum(dim=-1, keepdim=True)
                ms = (ds * sig_oh).sum(dim=-1, keepdim=True)
                mc = (dc * cnd_oh).sum(dim=-1, keepdim=True)
                mr = (dr * rm_oh).sum(dim=-1, keepdim=True)
                mt = me * ms * mc * mr
                mts_si.append(mt)
                mvec_si.extend([me, ms, mc, mr, mt])
                req_si = req_si + mt * da
            mt_mat.append(mts_si)
            match_vecs.append(mvec_si)
            req_list.append(req_si.clamp(0.0, 1.0))

        # Belief-projected objective completion & unlock readiness (derived solely from dp + shuf_done)
        done_o = [
            torch.stack([shuf_done[:, si : si + 1] * mt_mat[si][k] for si in range(4)], dim=0)
            .sum(dim=0)
            .clamp(0.0, 1.0)
            for k in range(3)
        ]
        u0 = torch.ones((self.B, 1), device=self.device)
        u1 = (dp_ar[:, 0:1] * done_o[0] + dp_ar[:, 1:2] * done_o[0] + dp_ar[:, 2:3] + dp_ar[:, 3:4]).clamp(0.0, 1.0)
        u2 = (
            dp_ar[:, 0:1] * done_o[0] * done_o[1]
            + dp_ar[:, 1:2] * done_o[0]
            + dp_ar[:, 2:3] * done_o[0] * done_o[1]
            + dp_ar[:, 3:4]
        ).clamp(0.0, 1.0)
        u_vec = [u0, u1, u2]

        ready_list = [
            torch.stack([mt_mat[si][k] * u_vec[k] for k in range(3)], dim=0)
            .sum(dim=0)
            .clamp(0.0, 1.0)
            * (1.0 - shuf_done[:, si : si + 1])
            for si in range(4)
        ]
        ready_all = torch.cat(ready_list, dim=1)   # [B, 4]
        req_all = torch.stack(req_list, dim=1)     # [B, 4, 6]

        # Role-deconflicted target assignment using static wall-only BFS + belief ready_all
        # (zero GT leak: blinded when mute_brief=True since ready_all == 0)
        d_mat: List[torch.Tensor] = []
        for ai in range(2):
            py_e = self.agent_pos[:, ai, 0:1].expand(self.B, 4)
            px_e = self.agent_pos[:, ai, 1:2].expand(self.B, 4)
            d_mat.append(self.all_pairs_bfs[shuf_pos[:, :, 0], shuf_pos[:, :, 1], py_e, px_e])

        target_si_0 = (ready_all * 100.0 - d_mat[0]).argmax(dim=-1)
        num_ready = (ready_all > 0.5).sum(dim=-1)
        pen_0 = (
            F.one_hot(target_si_0, num_classes=4).float()
            * (num_ready >= 2).float().unsqueeze(-1)
            * 50.0
        )
        target_si_1 = (ready_all * 100.0 - d_mat[1] - pen_0).argmax(dim=-1)
        assigned_si = [target_si_0, target_si_1]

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
            right_v = self.right_vecs[self.agent_dir[:, ai]]
            fpos = self.agent_pos[:, ai] + fwd
            rpos = self.agent_pos[:, ai] + right_v
            lpos = self.agent_pos[:, ai] - right_v
            fy, fx = fpos[:, 0], fpos[:, 1]
            front_wall = self.walls[b_idx, fy, fx].float().unsqueeze(-1)
            left_wall = self.walls[b_idx, lpos[:, 0], lpos[:, 1]].float().unsqueeze(-1)
            right_wall = self.walls[b_idx, rpos[:, 0], rpos[:, 1]].float().unsqueeze(-1)
            front_red = self._is_gate_red_at(fy, fx, gate_red).float().unsqueeze(-1)
            front_pat = (
                ((fy == p0[:, 0]) & (fx == p0[:, 1]))
                | ((fy == p1[:, 0]) & (fx == p1[:, 1]))
            ).float().unsqueeze(-1)

            # Standing-on summary & static-floorplan compass toward assigned believed-ready target
            on_st_all = (
                (self.agent_pos[:, ai, 0:1] == shuf_pos[:, :, 0])
                & (self.agent_pos[:, ai, 1:2] == shuf_pos[:, :, 1])
            ).float()  # [B, 4]
            stand_w = (on_st_all * ready_all).unsqueeze(-1)
            stand_ready = stand_w.sum(dim=1).clamp(0.0, 1.0)             # [B, 1]
            stand_tool = (stand_w * req_all).sum(dim=1).clamp(0.0, 1.0)  # [B, 6]

            best_si = assigned_si[ai]
            has_ready = (ready_all[b_idx, best_si] > 0.5).float().unsqueeze(-1)
            cur_d = d_mat[ai][b_idx, best_si]
            not_on_tgt = (cur_d > 0.5).float().unsqueeze(-1)
            rel_best_ready = self._rel_ego(ai, shuf_pos[b_idx, best_si]) * has_ready

            ty_b = shuf_pos[b_idx, best_si, 0]
            tx_b = shuf_pos[b_idx, best_si, 1]
            py_b = self.agent_pos[:, ai, 0]
            px_b = self.agent_pos[:, ai, 1]
            nbr_d = torch.stack(
                [
                    self.all_pairs_bfs[ty_b, tx_b, py_b - 1, px_b],  # 0: N
                    self.all_pairs_bfs[ty_b, tx_b, py_b, px_b + 1],  # 1: E
                    self.all_pairs_bfs[ty_b, tx_b, py_b + 1, px_b],  # 2: S
                    self.all_pairs_bfs[ty_b, tx_b, py_b, px_b - 1],  # 3: W
                ],
                dim=-1,
            )
            step_v = self.fwd_vecs[nbr_d.argmin(dim=-1)].float()
            fwd_f = fwd.float()
            right_f = right_v.float()
            nav_ego = (
                torch.stack(
                    [(step_v * fwd_f).sum(dim=-1), (step_v * right_f).sum(dim=-1)],
                    dim=-1,
                )
                * has_ready
                * not_on_tgt
            )
            nav_dist = (cur_d / 30.0).unsqueeze(-1) * has_ready

            self_vec = torch.cat(
                [
                    role_oh,
                    self.energy[:, ai : ai + 1],
                    self.agent_pos[:, ai].float() / 19.0,
                    gate_red.float(),
                    front_wall,
                    left_wall,
                    right_wall,
                    front_red,
                    front_pat,
                    self._rel_ego(ai, p0),
                    self._rel_ego(ai, p1),
                    self._rel_ego(ai, self.chg_pos[0]),
                    self._rel_ego(ai, self.chg_pos[1]),
                    self._rel_ego(ai, self.agent_pos[:, other]),
                    self.patrol_dx.float(),
                    stand_ready,
                    stand_tool,
                    rel_best_ready,
                    nav_ego,
                    nav_dist,
                ],
                dim=-1,
            )  # 37 floats

            st_feats = []
            for si in range(4):
                st_feats.append(
                    torch.cat(
                        [
                            self._rel_ego(ai, shuf_pos[:, si]),
                            ent_ohs[si],
                            sig_ohs[si],
                            cnd_ohs[si],
                            rm_ohs[si],
                            on_st_all[:, si : si + 1],
                            shuf_done[:, si : si + 1],
                            *match_vecs[si],
                            ready_list[si],
                            req_list[si],
                        ],
                        dim=-1,
                    )
                )

            obs_i = torch.cat([dp, self_vec, *st_feats], dim=-1)
            eng_list.append(obs_i)
            crit_list.append(torch.cat([obs_i, c_extra], dim=-1))

        return torch.stack(eng_list, dim=1), torch.stack(crit_list, dim=1)

    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # actions: [B, 2] -> 0=L, 1=F, 2=R, 3=Wait, 4..9=tool actions
        # Returns per-agent reward [B, 2], team done [B], and info dict
        b_idx = torch.arange(self.B, device=self.device)
        gate_red = self._gate_is_red()
        p0, p1 = self._patrol_positions()
        prev_done = self.st_done.clone()

        hw_a = torch.zeros((self.B, 2), device=self.device)
        red_a = torch.zeros((self.B, 2), dtype=torch.bool, device=self.device)
        pat_a = torch.zeros((self.B, 2), dtype=torch.bool, device=self.device)
        flt_a = torch.zeros((self.B, 2), dtype=torch.bool, device=self.device)
        good_a = torch.zeros((self.B, 2), device=self.device)
        refill_a = torch.zeros((self.B, 2), device=self.device)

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
            hw_a[:, ai] = hw.float()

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

            for ci in range(2):
                on_ch = (npos[:, 0] == self.chg_pos[ci, 0]) & (npos[:, 1] == self.chg_pos[ci, 1])
                refill_a[:, ai] = refill_a[:, ai] + 0.15 * (on_ch & (self.energy[:, ai] < 0.45)).float()
                self.energy[:, ai] = torch.where(on_ch, torch.ones_like(self.energy[:, ai]), self.energy[:, ai])

            red_a[:, ai] = self._is_gate_red_at(npos[:, 0], npos[:, 1], gate_red)
            on_p0 = (npos[:, 0] == p0[:, 0]) & (npos[:, 1] == p0[:, 1])
            on_p1 = (npos[:, 0] == p1[:, 0]) & (npos[:, 1] == p1[:, 1])
            pat_a[:, ai] = on_p0 | on_p1

            unlocked = self._compute_unlocked()
            for oi in range(4):
                on_o = is_tool & (npos[:, 0] == self.obj_pos[:, oi, 0]) & (npos[:, 1] == self.obj_pos[:, oi, 1])
                if oi == 3:
                    flt_a[:, ai] = flt_a[:, ai] | on_o
                else:
                    fresh = on_o & (~self.st_done[:, oi])
                    bad_order = fresh & (~unlocked[:, oi])
                    bad_tool = fresh & unlocked[:, oi] & (tool_id != self.obj_attrs[:, oi, 3])
                    good = fresh & unlocked[:, oi] & (tool_id == self.obj_attrs[:, oi, 3])
                    flt_a[:, ai] = flt_a[:, ai] | bad_order | bad_tool
                    good_a[:, ai] = good_a[:, ai] + good.float()
                    self.st_done[:, oi] = self.st_done[:, oi] | good

        # Advance moving patrol drones (bounce across x=8..12)
        for pi in range(2):
            nx = self.patrol_x[:, pi] + self.patrol_dx[:, pi]
            hit_hi = nx > 12
            hit_lo = nx < 8
            self.patrol_dx[:, pi] = torch.where(hit_hi, -1, torch.where(hit_lo, 1, self.patrol_dx[:, pi]))
            self.patrol_x[:, pi] = nx.clamp(8, 12)

        self.steps = self.steps + 1
        bat_a = self.energy <= 0.0

        wrong_fault = flt_a.any(dim=-1)
        hit_red = red_a.any(dim=-1)
        hit_patrol = pat_a.any(dim=-1)
        battery_dead = bat_a.any(dim=-1)

        fail = wrong_fault | hit_red | hit_patrol | battery_dead
        win = self.st_done[:, 0] & self.st_done[:, 1] & self.st_done[:, 2] & (~fail)
        timeout = (self.steps >= self.cfg.max_steps) & (~win) & (~fail)
        done = win | fail | timeout

        phase_flip = (self.st_done != prev_done).any(dim=-1)
        curr_dist = self._compute_agent_dists()
        zero_mask = (done | phase_flip).unsqueeze(-1)
        shaping = torch.where(
            zero_mask,
            torch.zeros_like(curr_dist),
            0.14 * (self.prev_agent_dist - curr_dist),
        )
        self.prev_agent_dist = curr_dist

        # Failure penalties (>=1.2) exceed waiting at red gates so agents never suicide early
        reward = (
            -0.015
            - 0.04 * hw_a
            + shaping
            + refill_a
            + 3.0 * good_a
            + 6.0 * win.float().unsqueeze(-1)
            - 1.0 * flt_a.float()
            - 1.5 * red_a.float()
            - 1.5 * pat_a.float()
            - 1.2 * bat_a.float()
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