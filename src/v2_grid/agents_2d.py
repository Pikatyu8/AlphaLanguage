from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.core.config import World2DConfig


class Sender2D(nn.Module):
    def __init__(self, cfg: World2DConfig):
        super().__init__()
        self.cfg = cfg
        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 11x11 -> 6x6
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 6x6 -> 3x3
            nn.GELU(),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 3 * 3 + 5, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
        )
        self.msg_emb = nn.Embedding(cfg.vocab_size, 32)
        self.head0 = nn.Linear(cfg.hidden_dim, cfg.vocab_size)
        self.head1 = nn.Linear(cfg.hidden_dim + 32, cfg.vocab_size)

    def forward(
        self,
        s_grid: torch.Tensor,
        s_vec: torch.Tensor,
        actions_tok: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feat = self.fc(torch.cat([self.conv(s_grid), s_vec], dim=-1))

        logits0 = self.head0(feat)
        dist0 = Categorical(logits=logits0)
        if actions_tok is not None:
            tok0 = actions_tok[:, 0]
        elif eval_mode:
            tok0 = logits0.argmax(dim=-1)
        else:
            tok0 = dist0.sample()

        logits1 = self.head1(torch.cat([feat, self.msg_emb(tok0)], dim=-1))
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


class Receiver2D(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: World2DConfig):
        super().__init__()
        self.cfg = cfg
        self.conv = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 5x5 -> 3x3
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 3 * 3, 64),
            nn.GELU(),
        )
        self.msg_emb = nn.Embedding(cfg.vocab_size, 32)
        self.pos_emb = nn.Embedding(cfg.msg_len, 32)
        self.act_emb = nn.Embedding(4, 16)  # 0..2 actions, 3=start
        self.register_buffer("pos_ids", torch.arange(cfg.msg_len, dtype=torch.long))

        in_dim = 64 + cfg.msg_len * 32 + 16
        self.gru = nn.GRUCell(in_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.act_head = nn.Linear(cfg.hidden_dim, 3)

    def forward(
        self,
        r_grid: torch.Tensor,
        msg_toks: torch.Tensor,
        prev_act: torch.Tensor,
        h_prev: torch.Tensor,
        action: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vis = self.conv(r_grid)
        msg_e = self.msg_emb(msg_toks) + self.pos_emb(self.pos_ids).unsqueeze(0)
        msg_flat = msg_e.reshape(r_grid.size(0), -1)
        act_e = self.act_emb(prev_act)

        x = torch.cat([vis, msg_flat, act_e], dim=-1)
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


class CentralCritic2D(nn.Module):
    def __init__(self, cfg: World2DConfig):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 3 * 3 + 5, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, s_grid: torch.Tensor, s_vec: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.conv(s_grid), s_vec], dim=-1)).squeeze(-1)