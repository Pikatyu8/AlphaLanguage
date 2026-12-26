from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.core.config import MultiAgent16Config

SCOUT_OBS_DIM = 26
ENG_OBS_DIM = 27
CRITIC_OBS_DIM = 34


class ScoutAgent(nn.Module):
    def __init__(self, cfg: MultiAgent16Config):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        V = cfg.scout_vocab_size
        self.net = nn.Sequential(
            nn.Linear(SCOUT_OBS_DIM, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
        )
        self.tok_emb = nn.Embedding(V, 24)
        self.head0 = nn.Linear(H, V)
        self.head1 = nn.Linear(H + 24, V)

    def forward(
        self,
        scout_obs: torch.Tensor,
        actions_tok: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feat = self.net(scout_obs)
        logits0 = self.head0(feat)
        d0 = Categorical(logits=logits0)
        if actions_tok is not None:
            t0 = actions_tok[:, 0]
        elif eval_mode:
            t0 = logits0.argmax(dim=-1)
        else:
            t0 = d0.sample()

        logits1 = self.head1(torch.cat([feat, self.tok_emb(t0)], dim=-1))
        d1 = Categorical(logits=logits1)
        if actions_tok is not None:
            t1 = actions_tok[:, 1]
        elif eval_mode:
            t1 = logits1.argmax(dim=-1)
        else:
            t1 = d1.sample()

        toks = torch.stack([t0, t1], dim=-1)
        logp = d0.log_prob(t0) + d1.log_prob(t1)
        ent = d0.entropy() + d1.entropy()
        return toks, logp, ent, logits0, (d0.probs, d1.probs)


class EngineerAgent(nn.Module):
    def __init__(self, cfg: MultiAgent16Config):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        self.s_emb = nn.Embedding(cfg.scout_vocab_size, 24)
        in_dim = ENG_OBS_DIM + cfg.scout_msg_len * 24 + 5
        self.gru = nn.GRUCell(in_dim, H)
        self.norm = nn.LayerNorm(H)
        self.act_head = nn.Linear(H, 4)                  # Left, Fwd, Right, Wait
        self.msg_head = nn.Linear(H, cfg.eng_vocab_size) # Status ping back to Scout

    def forward(
        self,
        eng_obs: torch.Tensor,
        scout_toks: torch.Tensor,
        prev_act: torch.Tensor,
        h_prev: torch.Tensor,
        act_taken: torch.Tensor | None = None,
        msg_taken: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = eng_obs.size(0)
        s_flat = self.s_emb(scout_toks).reshape(B, -1)
        pa_oh = torch.nn.functional.one_hot(prev_act, num_classes=5).float()
        x = torch.cat([eng_obs, s_flat, pa_oh], dim=-1)

        h_next = self.gru(x, h_prev)
        feat = self.norm(h_next)

        a_logits = self.act_head(feat)
        da = Categorical(logits=a_logits)
        if act_taken is not None:
            act = act_taken
        elif eval_mode:
            act = a_logits.argmax(dim=-1)
        else:
            act = da.sample()

        m_logits = self.msg_head(feat)
        dm = Categorical(logits=m_logits)
        if msg_taken is not None:
            msg = msg_taken
        elif eval_mode:
            msg = m_logits.argmax(dim=-1)
        else:
            msg = dm.sample()

        return act, msg, da.log_prob(act) + dm.log_prob(msg), da.entropy() + dm.entropy(), dm.probs, h_next

    def forward_sequence(
        self,
        eng_obs: torch.Tensor,     # [T, N, ENG_OBS_DIM]
        scout_toks: torch.Tensor,  # [T, N, scout_msg_len]
        prev_act: torch.Tensor,    # [T, N]
        h_init: torch.Tensor,      # [N, H]
        dones: torch.Tensor,       # [T, N] bool
        act_taken: torch.Tensor,   # [T, N]
        msg_taken: torch.Tensor,   # [T, N]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T, N, _ = eng_obs.shape
        s_flat = self.s_emb(scout_toks).reshape(T, N, -1)
        pa_oh = torch.nn.functional.one_hot(prev_act, num_classes=5).float()
        x = torch.cat([eng_obs, s_flat, pa_oh], dim=-1)

        h = h_init
        zeros = torch.zeros_like(h_init)
        h_list = []
        for t in range(T):
            h = self.gru(x[t], h)
            h_list.append(h)
            h = torch.where(dones[t].unsqueeze(-1), zeros, h)

        feat = self.norm(torch.stack(h_list, dim=0))
        da = Categorical(logits=self.act_head(feat))
        dm = Categorical(logits=self.msg_head(feat))
        logp = da.log_prob(act_taken) + dm.log_prob(msg_taken)
        ent = da.entropy() + dm.entropy()
        return logp, ent

class CentralCriticMA16(nn.Module):
    def __init__(self, cfg: MultiAgent16Config):
        super().__init__()
        H = cfg.hidden_dim
        self.net = nn.Sequential(
            nn.Linear(CRITIC_OBS_DIM, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, 1),
        )

    def forward(self, c_obs: torch.Tensor) -> torch.Tensor:
        return self.net(c_obs).squeeze(-1)