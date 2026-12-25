from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import MorphologyConfig
from src.v4_morphology.world_morph import encode_missions


class MorphSender(nn.Module):
    plan_ids: torch.Tensor
    syl_ids: torch.Tensor

    def __init__(self, cfg: MorphologyConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_dim
        P = cfg.num_phonemes
        W = cfg.max_words

        self.encoder = nn.Sequential(
            nn.Linear(cfg.total_input_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.Tanh(),
        )
        self.plan_proj = nn.Linear(H, W * H)
        self.plan_pos = nn.Embedding(W, H)
        plan_layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=4,
            dim_feedforward=H * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.plan_transformer = nn.TransformerEncoder(plan_layer, num_layers=1)
        self.stop_head = nn.Linear(H, 2)  # 0=STOP(<EOS>), 1=CONTINUE

        self.syl_emb = nn.Embedding(P, H)
        self.syl_pos = nn.Embedding(cfg.max_syl, H)
        self.word_gru = nn.GRUCell(H, H)
        self.syl_head = nn.Linear(H, P)
        # Mild negative bias on <EOW> prevents premature 1-syllable collapse
        with torch.no_grad():
            self.syl_head.bias[0] = -1.5
        self.sos_syl = nn.Parameter(torch.zeros(1, H))

        self.register_buffer("plan_ids", torch.arange(W, dtype=torch.long))
        self.register_buffer("syl_ids", torch.arange(cfg.max_syl, dtype=torch.long))

    def _plan_words(self, x_idx: torch.Tensor) -> torch.Tensor:
        B = x_idx.size(0)
        W = self.cfg.max_words
        H = self.cfg.hidden_dim
        m_enc = self.encoder(encode_missions(x_idx, self.cfg))
        p_in = self.plan_proj(m_enc).view(B, W, H) + self.plan_pos(self.plan_ids).unsqueeze(0)
        return self.plan_transformer(p_in)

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
        H = self.cfg.hidden_dim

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

        h_syl = plan_vecs.reshape(B * W, H)
        inp_s = self.sos_syl.expand(B * W, -1)
        syl_alive = torch.ones(B * W, 1, device=dev)
        eow_oh = F.one_hot(torch.zeros(B * W, dtype=torch.long, device=dev), P).float()
        w_oh_list = []
        w_prob_list = []

        for s in range(S):
            pos_s = self.syl_pos(self.syl_ids[s]).unsqueeze(0)
            h_syl = self.word_gru(inp_s + pos_s, h_syl)
            logits_s = self.syl_head(h_syl)
            if s == 0:
                logits_s = logits_s.clone()
                logits_s[:, 0] = -1e9

            w_prob_list.append(F.softmax(logits_s, dim=-1))

            if eval_mode:
                tok_s = F.one_hot(logits_s.argmax(dim=-1), P).float()
            else:
                tok_s = F.gumbel_softmax(logits_s, tau=tau, hard=True, dim=-1)

            out_s = syl_alive * tok_s + (1.0 - syl_alive) * eow_oh
            syl_alive = syl_alive * (1.0 - tok_s[:, 0:1])

            inp_s = out_s @ self.syl_emb.weight
            w_oh_list.append(out_s)

        raw_words_oh = torch.stack(w_oh_list, dim=1).view(B, W, S, P)
        raw_probs = torch.stack(w_prob_list, dim=1).view(B, W, S, P)
        eow_word = eow_oh.view(B, W, 1, P).expand(-1, -1, S, -1)
        words_oh = (
            sent_alive.unsqueeze(-1) * raw_words_oh
            + (1.0 - sent_alive.unsqueeze(-1)) * eow_word
        )
        words_idx = words_oh.argmax(dim=-1)

        # Count only sounded syllables (exclude <EOW> token 0)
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
        H = self.cfg.hidden_dim

        plan_vecs = self._plan_words(x_idx)

        stop_losses = []
        for w in range(self.cfg.min_words, W):
            stop_logits = self.stop_head(plan_vecs[:, w, :])
            stop_losses.append(F.cross_entropy(stop_logits, target_active[:, w].long()))

        h_syl = plan_vecs.reshape(B * W, H)
        inp_s = self.sos_syl.expand(B * W, -1)
        tgt_flat = target_words.reshape(B * W, S)
        mask_s = target_active.reshape(B * W).float()

        total_syl_ce = torch.zeros((), device=x_idx.device)
        total_syl_w = torch.zeros((), device=x_idx.device)

        for s in range(S):
            pos_s = self.syl_pos(self.syl_ids[s]).unsqueeze(0)
            h_syl = self.word_gru(inp_s + pos_s, h_syl)
            logits_s = self.syl_head(h_syl)
            if s == 0:
                logits_s = logits_s.clone()
                logits_s[:, 0] = -1e9

            tgt_s = tgt_flat[:, s]
            ce = F.cross_entropy(logits_s, tgt_s, reduction="none")
            total_syl_ce = total_syl_ce + (ce * mask_s).sum()
            total_syl_w = total_syl_w + mask_s.sum()

            mask_s = mask_s * (tgt_s != 0).float()
            inp_s = self.syl_emb(tgt_s)

        loss = total_syl_ce / total_syl_w.clamp(min=1.0)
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

        self.syl_emb = nn.Embedding(P, H)
        self.syl_pos = nn.Embedding(cfg.max_syl, H)
        self.word_gru = nn.GRUCell(H, H)
        self.word_h0 = nn.Parameter(torch.zeros(1, H))
        self.word_proj = nn.Sequential(
            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.GELU(),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=4,
            dim_feedforward=H * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.sent_transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.sent_norm = nn.LayerNorm(H)
        self.heads = nn.ModuleList([nn.Linear(H, d) for d in cfg.attr_dims])

        self.register_buffer("syl_ids", torch.arange(cfg.max_syl, dtype=torch.long))

    def encode_sentence(
        self, words_onehot: torch.Tensor, word_active: torch.Tensor
    ) -> torch.Tensor:
        B, W, S, P = words_onehot.shape
        H = self.cfg.hidden_dim
        words_flat = words_onehot.reshape(B * W, S, P)

        h_w = self.word_h0.expand(B * W, -1)
        alive_s = torch.ones(B * W, 1, device=words_onehot.device)

        for s in range(S):
            tok_s = words_flat[:, s, :]
            alive_s = alive_s * (1.0 - tok_s[:, 0:1])
            emb_s = (tok_s @ self.syl_emb.weight) + self.syl_pos(self.syl_ids[s]).unsqueeze(0)
            h_next = self.word_gru(emb_s, h_w)
            h_w = alive_s * h_next + (1.0 - alive_s) * h_w

        w_vecs = self.word_proj(h_w).view(B, W, H) * word_active.unsqueeze(-1)
        sent_out = self.sent_transformer(w_vecs) * word_active.unsqueeze(-1)
        return self.sent_norm(sent_out.sum(dim=1))

    def forward(
        self, words_onehot: torch.Tensor, word_active: torch.Tensor
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        feat = self.encode_sentence(words_onehot, word_active)
        return [head(feat) for head in self.heads], feat