import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config
from src.world import encode_concepts


class Sender(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = nn.Sequential(
            nn.Linear(cfg.num_attrs * cfg.num_vals, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.Tanh(),
        )
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.hidden_dim)
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.head = nn.Linear(cfg.hidden_dim, cfg.vocab_size)
        self.sos = nn.Parameter(torch.zeros(1, cfg.hidden_dim))

    def forward(self, x_idx: torch.Tensor, tau: float = 1.0, eval_mode: bool = False):
        batch_size = x_idx.size(0)
        dev = x_idx.device
        h_enc = self.encoder(encode_concepts(x_idx, self.cfg.num_vals))
        h = h_enc
        inp = self.sos.expand(batch_size, -1)

        alive = torch.ones(batch_size, 1, device=dev)
        eos_onehot = F.one_hot(
            torch.zeros(batch_size, dtype=torch.long, device=dev), self.cfg.vocab_size
        ).float()
        lengths = torch.zeros(batch_size, device=dev)
        seq_onehot = []
        seq_tokens = []

        for t in range(self.cfg.max_len):
            t_idx = torch.full((batch_size,), t, dtype=torch.long, device=dev)
            pos = self.pos_emb(t_idx)
            h = self.gru(inp + pos + h_enc, h)
            logits = self.head(h)
            if t == 0:
                # Forbid immediate <EOS> on the first token
                logits = logits.clone()
                logits[:, 0] = -1e9

            if eval_mode:
                tok_idx = logits.argmax(dim=-1)
                tok_onehot = F.one_hot(tok_idx, self.cfg.vocab_size).float()
            else:
                tok_onehot = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)

            out_onehot = alive * tok_onehot + (1.0 - alive) * eos_onehot
            lengths = lengths + alive.squeeze(-1)
            alive = alive * (1.0 - tok_onehot[:, 0:1])

            inp = out_onehot @ self.emb.weight
            seq_onehot.append(out_onehot)
            seq_tokens.append(out_onehot.argmax(dim=-1))

        return torch.stack(seq_onehot, dim=1), torch.stack(seq_tokens, dim=1), lengths

    def logits_teacher_forced(
        self, x_idx: torch.Tensor, target_tokens: torch.Tensor
    ) -> torch.Tensor:
        batch_size = x_idx.size(0)
        dev = x_idx.device
        h_enc = self.encoder(encode_concepts(x_idx, self.cfg.num_vals))
        h = h_enc
        inp = self.sos.expand(batch_size, -1)
        all_logits = []

        for t in range(self.cfg.max_len):
            t_idx = torch.full((batch_size,), t, dtype=torch.long, device=dev)
            pos = self.pos_emb(t_idx)
            h = self.gru(inp + pos + h_enc, h)
            logits = self.head(h)
            all_logits.append(logits)
            inp = self.emb(target_tokens[:, t])

        return torch.stack(all_logits, dim=1)


class Receiver(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.pos_emb = nn.Embedding(cfg.max_len, cfg.hidden_dim)
        self.gru = nn.GRUCell(cfg.hidden_dim, cfg.hidden_dim)
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.heads = nn.ModuleList(
            [nn.Linear(cfg.hidden_dim, cfg.num_vals) for _ in range(cfg.num_attrs)]
        )
        self.h0 = nn.Parameter(torch.zeros(1, cfg.hidden_dim))

    def forward(self, msg_onehot: torch.Tensor):
        batch_size = msg_onehot.size(0)
        dev = msg_onehot.device
        h = self.h0.expand(batch_size, -1)
        alive = torch.ones(batch_size, 1, device=dev)
        h_pool = torch.zeros(batch_size, self.cfg.hidden_dim, device=dev)
        count_alive = torch.zeros(batch_size, 1, device=dev)

        for t in range(msg_onehot.size(1)):
            tok_t = msg_onehot[:, t, :]
            # Freeze hidden state on <EOS> to prevent padding leakage
            alive = alive * (1.0 - tok_t[:, 0:1])
            t_idx = torch.full((batch_size,), t, dtype=torch.long, device=dev)
            emb_t = (tok_t @ self.emb.weight) + self.pos_emb(t_idx)
            h_next = self.gru(emb_t, h)
            h = alive * h_next + (1.0 - alive) * h
            h_pool = h_pool + alive * h
            count_alive = count_alive + alive

        pooled = self.norm(h_pool / count_alive.clamp(min=1.0))
        return [head(pooled) for head in self.heads]