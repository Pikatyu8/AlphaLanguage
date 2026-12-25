from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import MorphologyConfig
from src.v4_morphology.world_morph import encode_missions


class MorphSender(nn.Module):
    eow_mask_0: torch.Tensor
    forbid_mat: torch.Tensor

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
        self.plan_heads = nn.ModuleList([nn.Linear(H, H) for _ in range(W)])

        self.stop_head = nn.Linear(H, 2)  # 0=STOP, 1=CONTINUE
        with torch.no_grad():
            self.stop_head.bias[0] = -2.0
            self.stop_head.bias[1] = 2.0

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

        eow_mask_0 = torch.zeros(1, 1, P)
        eow_mask_0[:, :, 0] = -1e9  # First syllable cannot be silent
        self.register_buffer("eow_mask_0", eow_mask_0)

        # Phonotactic mask: forbid consecutive repeated syllables (aa, ii, uu, kaka, tata)
        # and trailing vowel clashes (kaa, taa)
        forbid = torch.zeros(P, P)
        p_names = cfg.phonemes
        for prev_i in range(1, P):
            forbid[prev_i, prev_i] = -1e9
            last_char = p_names[prev_i][-1]
            for next_i in range(1, P):
                if len(p_names[next_i]) == 1 and p_names[next_i] == last_char:
                    forbid[prev_i, next_i] = -1e9
        self.register_buffer("forbid_mat", forbid)

    def _plan_words(self, x_idx: torch.Tensor) -> torch.Tensor:
        m_enc = self.encoder(encode_missions(x_idx, self.cfg))
        return torch.stack([head(m_enc) for head in self.plan_heads], dim=1)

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
        sent_alive = torch.stack(sent_alive_list, dim=1)

        raw_logits = self.word_to_syls(plan_vecs).view(B, W, S, P)

        # Apply phonotactic ban sequentially across the 4 syllable slots (even over silent 0s)
        last_tok_oh = torch.zeros((B, W, P), device=dev)
        tok_oh_list = []
        prob_list = []

        for s in range(S):
            logits_s = raw_logits[:, :, s, :]
            if s == 0:
                logits_s = logits_s + self.eow_mask_0
            else:
                ban = torch.matmul(last_tok_oh.detach(), self.forbid_mat)
                logits_s = logits_s + ban

            prob_list.append(F.softmax(logits_s, dim=-1))
            if eval_mode:
                tok_s = F.one_hot(logits_s.argmax(dim=-1), P).float()
            else:
                tok_s = F.gumbel_softmax(logits_s, tau=tau, hard=True, dim=-1)

            is_sounded = 1.0 - tok_s[:, :, 0:1]
            last_tok_oh = is_sounded * tok_s + (1.0 - is_sounded) * last_tok_oh
            tok_oh_list.append(tok_s)

        tok_oh = torch.stack(tok_oh_list, dim=2)
        raw_probs = torch.stack(prob_list, dim=2)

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

        raw_logits = self.word_to_syls(plan_vecs).view(B, W, S, P)
        last_tok_oh = torch.zeros((B, W, P), device=x_idx.device)
        ce_list = []

        for s in range(S):
            logits_s = raw_logits[:, :, s, :]
            if s == 0:
                logits_s = logits_s + self.eow_mask_0
            else:
                logits_s = logits_s + torch.matmul(last_tok_oh, self.forbid_mat)

            tgt_s = target_words[:, :, s]
            ce_list.append(
                F.cross_entropy(
                    logits_s.reshape(-1, P), tgt_s.reshape(-1), reduction="none"
                ).view(B, W)
            )
            tgt_oh = F.one_hot(tgt_s, P).float()
            is_sounded = (tgt_s != 0).float().unsqueeze(-1)
            last_tok_oh = is_sounded * tgt_oh + (1.0 - is_sounded) * last_tok_oh

        ce = torch.stack(ce_list, dim=2)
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

        self.syl_emb = nn.Embedding(P, syl_dim)
        self.syl_pos = nn.Embedding(S, syl_dim)
        self.word_proj = nn.Sequential(
            nn.Linear(S * syl_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
        )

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