from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import MorphologyConfig
from src.v4_morphology.world_morph import encode_missions


class MorphSender(nn.Module):
    eow_mask: torch.Tensor

    def __init__(self, cfg: MorphologyConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        P = cfg.num_phonemes
        W = cfg.max_words
        S = cfg.max_syl

        self.encoder = nn.Sequential(
            nn.Linear(cfg.total_input_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.GELU(),
        )
        # Dedicated linear planner per word slot (stable, no Post-LN Transformer oscillation)
        self.plan_heads = nn.ModuleList([nn.Linear(H, H) for _ in range(W)])

        self.stop_head = nn.Linear(H, 2)  # 0=STOP, 1=CONTINUE
        with torch.no_grad():
            self.stop_head.bias[0] = -2.0
            self.stop_head.bias[1] = 2.0

        # Shared word speller maps each slot intent directly to S=4 syllable logits
        self.word_to_syls = nn.Sequential(
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, S * P),
        )
        with torch.no_grad():
            last_lin = self.word_to_syls[-1]
            if isinstance(last_lin, nn.Linear):
                for s in range(1, S):
                    last_lin.bias[s * P] = -0.8

        eow_mask = torch.zeros(1, 1, S, P)
        eow_mask[:, :, 0, 0] = -1e9  # First syllable cannot be silent
        self.register_buffer("eow_mask", eow_mask)

    def _plan_words(self, x_idx: torch.Tensor) -> torch.Tensor:
        m_enc = self.encoder(encode_missions(x_idx, self.cfg))
        return torch.stack([head(m_enc) for head in self.plan_heads], dim=1)  # [B, W, H]

    def forward_with_probs(
        self, x_idx: torch.Tensor, tau: float = 1.0, eval_mode: bool = False
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        B = x_idx.size(0)
        dev = x_idx.device
        P = self.cfg.num_phonemes
        W = self.cfg.max_words
        S = self.cfg.max_syl

        plan_vecs = self._plan_words(x_idx)

        sent_alive_list = [torch.ones(B, 1, device=dev) for _ in range(self.cfg.min_words)]
        alive = torch.ones(B, 1, device=dev)
        opt_word_count = torch.zeros(B, device=dev)
        for w in range(self.cfg.min_words, W):
            stop_logits = self.stop_head(plan_vecs[:, w, :])
            if eval_mode:
                cont_oh = F.one_hot(stop_logits.argmax(dim=-1), 2).float()
            else:
                cont_oh = F.gumbel_softmax(stop_logits, tau=tau, hard=True, dim=-1)
            alive = alive * cont_oh[:, 1:2]
            sent_alive_list.append(alive)
            opt_word_count = opt_word_count + alive.squeeze(-1)
        sent_alive = torch.stack(sent_alive_list, dim=1)  # [B, W, 1]

        logits_all = self.word_to_syls(plan_vecs).view(B, W, S, P) + self.eow_mask
        raw_probs = F.softmax(logits_all, dim=-1)

        if eval_mode:
            tok_oh = F.one_hot(logits_all.argmax(dim=-1), P).float()
        else:
            tok_oh = F.gumbel_softmax(logits_all, tau=tau, hard=True, dim=-1)

        # No cumprod guillotine: token 0 is simply a silent syllable slot
        eow_oh = F.one_hot(torch.zeros((B, W, S), dtype=torch.long, device=dev), P).float()
        words_oh = (
            sent_alive.unsqueeze(-1) * tok_oh
            + (1.0 - sent_alive.unsqueeze(-1)) * eow_oh
        )
        words_idx = words_oh.argmax(dim=-1)

        sounded = (1.0 - words_oh[:, :, :, 0]) * sent_alive
        syl_count = sounded.sum(dim=(1, 2))

        return words_oh, words_idx, sent_alive.squeeze(-1), syl_count, opt_word_count, raw_probs

    def forward(
        self, x_idx: torch.Tensor, tau: float = 1.0, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        words_oh, words_idx, sent_act, syl_count, opt_w, _ = self.forward_with_probs(
            x_idx, tau=tau, eval_mode=eval_mode
        )
        return words_oh, words_idx, sent_act, syl_count, opt_w

    def imitation_loss(
        self,
        x_idx: torch.Tensor,
        target_words: torch.Tensor,
        target_active: torch.Tensor,
    ) -> torch.Tensor:
        B = x_idx.size(0)
        W = self.cfg.max_words
        S = self.cfg.max_syl
        P = self.cfg.num_phonemes

        plan_vecs = self._plan_words(x_idx)

        stop_losses = []
        for w in range(self.cfg.min_words, W):
            stop_logits = self.stop_head(plan_vecs[:, w, :])
            stop_losses.append(F.cross_entropy(stop_logits, target_active[:, w].long()))

        logits_all = self.word_to_syls(plan_vecs).view(B, W, S, P) + self.eow_mask
        ce = F.cross_entropy(
            logits_all.reshape(-1, P), target_words.reshape(-1), reduction="none"
        ).view(B, W, S)

        full_mask = target_active.unsqueeze(-1).float().expand(-1, -1, S)
        loss = (ce * full_mask).sum() / full_mask.sum().clamp(min=1.0)
        if stop_losses:
            loss = loss + torch.stack(stop_losses).mean()
        return loss


class MorphReceiver(nn.Module):
    syl_ids: torch.Tensor

    def __init__(self, cfg: MorphologyConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        P = cfg.num_phonemes
        S = cfg.max_syl
        syl_dim = 48

        # Shared WordEncoder (no word-position info -> context-free morphology!)
        self.syl_emb = nn.Embedding(P, syl_dim)
        self.syl_pos = nn.Embedding(S, syl_dim)
        self.word_proj = nn.Sequential(
            nn.Linear(S * syl_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
        )

        # DeepSets order-invariant SentenceIntegrator (rock-solid gradients under Gumbel noise)
        self.sent_mlp = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * 2),
            nn.GELU(),
            nn.Linear(H * 2, H),
            nn.LayerNorm(H),
            nn.GELU(),
        )
        self.heads = nn.ModuleList([nn.Linear(H, d) for d in cfg.attr_dims])
        self.register_buffer("syl_ids", torch.arange(S, dtype=torch.long))

    def encode_sentence(
        self, words_onehot: torch.Tensor, word_active: torch.Tensor
    ) -> torch.Tensor:
        B, W, S, _ = words_onehot.shape
        emb = (words_onehot @ self.syl_emb.weight) + self.syl_pos(self.syl_ids).view(1, 1, S, -1)
        w_vecs = self.word_proj(emb.reshape(B, W, -1)) * word_active.unsqueeze(-1)
        return self.sent_mlp(w_vecs.sum(dim=1))

    def forward(
        self, words_onehot: torch.Tensor, word_active: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        feat = self.encode_sentence(words_onehot, word_active)
        return [head(feat) for head in self.heads], feat