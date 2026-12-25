from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.core.config import TrafficWorldConfig


class TrafficSender(nn.Module):
    def __init__(self, cfg: TrafficWorldConfig):
        super().__init__()
        self.cfg = cfg
        self.r2s_emb = nn.Embedding(cfg.vocab_r2s, 24)
        self.net = nn.Sequential(
            nn.Linear(10 + 24, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
        )
        self.s2r_emb = nn.Embedding(cfg.vocab_s2r, 32)
        self.head0 = nn.Linear(cfg.hidden_dim, cfg.vocab_s2r)
        self.head1 = nn.Linear(cfg.hidden_dim + 32, cfg.vocab_s2r)

    def forward(
        self,
        s_vec: torch.Tensor,
        r2s_tok: torch.Tensor,
        actions_tok: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feat = self.net(torch.cat([s_vec, self.r2s_emb(r2s_tok)], dim=-1))

        logits0 = self.head0(feat)
        dist0 = Categorical(logits=logits0)
        if actions_tok is not None:
            tok0 = actions_tok[:, 0]
        elif eval_mode:
            tok0 = logits0.argmax(dim=-1)
        else:
            tok0 = dist0.sample()

        logits1 = self.head1(torch.cat([feat, self.s2r_emb(tok0)], dim=-1))
        dist1 = Categorical(logits=logits1)
        if actions_tok is not None:
            tok1 = actions_tok[:, 1]
        elif eval_mode:
            tok1 = logits1.argmax(dim=-1)
        else:
            tok1 = dist1.sample()

        toks = torch.stack([tok0, tok1], dim=-1)
        log_prob = dist0.log_prob(tok0) + dist1.log_prob(tok1)
        entropy = dist0.entropy() + dist1.entropy()
        return toks, log_prob, entropy, (dist0.probs, dist1.probs)


class TrafficReceiver(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: TrafficWorldConfig):
        super().__init__()
        self.cfg = cfg
        self.conv = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 11x11 -> 6x6
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 6x6 -> 3x3
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 3 * 3, 96),
            nn.GELU(),
        )
        # Step 1: Query head (speaks to Sender based on visual scene + memory)
        self.query_head = nn.Linear(96 + cfg.hidden_dim, cfg.vocab_r2s)

        # Step 2: Reply processing + GRU memory + Physical action (Left, Fwd, Right, Wait)
        self.s2r_emb = nn.Embedding(cfg.vocab_s2r, 32)
        self.pos_emb = nn.Embedding(cfg.msg_len_s2r, 32)
        self.r2s_emb = nn.Embedding(cfg.vocab_r2s, 16)
        self.act_emb = nn.Embedding(5, 16)  # 0..3 actions, 4=start
        self.register_buffer("pos_ids", torch.arange(cfg.msg_len_s2r, dtype=torch.long))

        in_dim = 96 + cfg.msg_len_s2r * 32 + 16 + 16
        self.gru = nn.GRUCell(in_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.act_head = nn.Linear(cfg.hidden_dim, 4)

    def encode_vision(self, r_grid: torch.Tensor) -> torch.Tensor:
        return self.conv(r_grid)

    def query(
        self,
        vis: torch.Tensor,
        h_prev: torch.Tensor,
        query_tok: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.query_head(torch.cat([vis, h_prev], dim=-1))
        dist = Categorical(logits=logits)
        if query_tok is not None:
            tok = query_tok
        elif eval_mode:
            tok = logits.argmax(dim=-1)
        else:
            tok = dist.sample()
        return tok, dist.log_prob(tok), dist.entropy(), dist.probs

    def act(
        self,
        vis: torch.Tensor,
        s2r_toks: torch.Tensor,
        r2s_tok: torch.Tensor,
        prev_act: torch.Tensor,
        h_prev: torch.Tensor,
        action: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        msg_e = self.s2r_emb(s2r_toks) + self.pos_emb(self.pos_ids).unsqueeze(0)
        msg_flat = msg_e.reshape(vis.size(0), -1)
        x = torch.cat([vis, msg_flat, self.r2s_emb(r2s_tok), self.act_emb(prev_act)], dim=-1)

        h_next = self.gru(x, h_prev)
        logits = self.act_head(self.norm(h_next))
        dist = Categorical(logits=logits)

        if action is not None:
            act = action
        elif eval_mode:
            act = logits.argmax(dim=-1)
        else:
            act = dist.sample()

        return act, dist.log_prob(act), dist.entropy(), h_next


class TrafficCritic(nn.Module):
    def __init__(self, cfg: TrafficWorldConfig):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 3 * 3 + 10, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, r_grid: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.conv(r_grid), s_vec], dim=-1)).squeeze(-1)