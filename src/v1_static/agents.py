from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import Config
from src.v1_static.world import encode_concepts


class Sender(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.num_attrs * cfg.num_vals, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.Tanh(),
        )
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_emb = nn.Embedding(cfg.msg_len, cfg.hidden_dim)
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size)
        self.sos = nn.Parameter(torch.zeros(1, cfg.hidden_dim))
        self.register_buffer("pos_ids", torch.arange(cfg.msg_len, dtype=torch.long))

    def forward(
        self, x_idx: torch.Tensor, tau: float = 1.0, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x_idx.size(0)
        h_enc = self.encoder(encode_concepts(x_idx, self.cfg.num_vals))
        h = h_enc
        inp = self.sos.expand(batch_size, -1)
        pos_all = self.pos_emb(self.pos_ids)  # [msg_len, H]

        seq_onehot = []
        seq_tokens = []

        for t in range(self.cfg.msg_len):
            pos = pos_all[t].unsqueeze(0)
            h = self.gru(inp + pos + h_enc, h)
            logits = self.head(h)

            if eval_mode:
                tok_idx = logits.argmax(dim=-1)
                tok_onehot = F.one_hot(tok_idx, self.cfg.vocab_size).float()
            else:
                tok_onehot = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
                tok_idx = tok_onehot.argmax(dim=-1)

            inp = tok_onehot @ self.emb.weight
            seq_onehot.append(tok_onehot)
            seq_tokens.append(tok_idx)

        return torch.stack(seq_onehot, dim=1), torch.stack(seq_tokens, dim=1)

    def logits_teacher_forced(
        self, x_idx: torch.Tensor, target_tokens: torch.Tensor
    ) -> torch.Tensor:
        batch_size = x_idx.size(0)
        h_enc = self.encoder(encode_concepts(x_idx, self.cfg.num_vals))
        h = h_enc
        inp = self.sos.expand(batch_size, -1)
        pos_all = self.pos_emb(self.pos_ids)
        all_logits = []

        for t in range(self.cfg.msg_len):
            pos = pos_all[t].unsqueeze(0)
            h = self.gru(inp + pos + h_enc, h)
            logits = self.head(h)
            all_logits.append(logits)
            inp = self.emb(target_tokens[:, t])

        return torch.stack(all_logits, dim=1)


class Receiver(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_emb = nn.Embedding(cfg.msg_len, cfg.hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.proj = nn.Sequential(
            nn.Linear(cfg.msg_len * cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(cfg.hidden_dim, cfg.num_vals) for _ in range(cfg.num_attrs)]
        )
        self.register_buffer("pos_ids", torch.arange(cfg.msg_len, dtype=torch.long))

    def forward(self, msg_onehot: torch.Tensor) -> List[torch.Tensor]:
        batch_size = msg_onehot.size(0)
        tok_emb = msg_onehot @ self.emb.weight
        pos_emb = self.pos_emb(self.pos_ids).unsqueeze(0)
        x = self.transformer(tok_emb + pos_emb)
        feat = self.proj(x.reshape(batch_size, -1))
        return [head(feat) for head in self.heads]