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

        self.encoder = nn.Sequential(
            nn.Linear(cfg.total_input_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.Tanh(),
        )
        self.plan_pos = nn.Embedding(cfg.max_words, H)
        self.plan_gru = nn.GRUCell(H, H)
        self.stop_head = nn.Linear(H, 2)  # 0=STOP(<EOS>), 1=CONTINUE

        self.syl_emb = nn.Embedding(P, H)
        self.syl_pos = nn.Embedding(cfg.max_syl, H)
        self.word_gru = nn.GRUCell(H, H)
        self.syl_head = nn.Linear(H, P)
        self.word_summary_emb = nn.Embedding(P, H)
        self.sos_word = nn.Parameter(torch.zeros(1, H))
        self.sos_syl = nn.Parameter(torch.zeros(1, H))

        self.register_buffer("plan_ids", torch.arange(cfg.max_words, dtype=torch.long))
        self.register_buffer("syl_ids", torch.arange(cfg.max_syl, dtype=torch.long))

    def forward(
        self, x_idx: torch.Tensor, tau: float = 1.0, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_idx.size(0)
        dev = x_idx.device
        P = self.cfg.num_phonemes
        W = self.cfg.max_words
        S = self.cfg.max_syl

        m_enc = self.encoder(encode_missions(x_idx, self.cfg))
        h_plan = m_enc
        prev_word_vec = self.sos_word.expand(B, -1)

        sent_alive = torch.ones(B, 1, device=dev)
        eow_onehot = F.one_hot(torch.zeros(B, dtype=torch.long, device=dev), P).float()
        eow_word = eow_onehot.unsqueeze(1).expand(-1, S, -1)

        all_words_oh = []
        all_words_idx = []
        all_active = []
        syl_count = torch.zeros(B, device=dev)
        opt_word_count = torch.zeros(B, device=dev)

        for w in range(W):
            pos_w = self.plan_pos(self.plan_ids[w]).unsqueeze(0)
            h_plan = self.plan_gru(prev_word_vec + pos_w + m_enc, h_plan)

            if w >= self.cfg.min_words:
                stop_logits = self.stop_head(h_plan)
                if eval_mode:
                    cont_oh = F.one_hot(stop_logits.argmax(dim=-1), 2).float()
                else:
                    cont_oh = F.gumbel_softmax(stop_logits, tau=tau, hard=True, dim=-1)
                sent_alive = sent_alive * cont_oh[:, 1:2]
                opt_word_count = opt_word_count + sent_alive.squeeze(-1)

            # Generate 1..4 syllables for word w
            h_syl = h_plan
            inp_s = self.sos_syl.expand(B, -1)
            syl_alive = torch.ones(B, 1, device=dev)
            w_oh_list = []
            w_idx_list = []

            for s in range(S):
                pos_s = self.syl_pos(self.syl_ids[s]).unsqueeze(0)
                h_syl = self.word_gru(inp_s + pos_s, h_syl)
                logits_s = self.syl_head(h_syl)
                if s == 0:
                    logits_s = logits_s.clone()
                    logits_s[:, 0] = -1e9  # Word cannot be empty

                if eval_mode:
                    tok_s = F.one_hot(logits_s.argmax(dim=-1), P).float()
                else:
                    tok_s = F.gumbel_softmax(logits_s, tau=tau, hard=True, dim=-1)

                out_s = syl_alive * tok_s + (1.0 - syl_alive) * eow_onehot
                syl_count = syl_count + (sent_alive * syl_alive).squeeze(-1)
                syl_alive = syl_alive * (1.0 - tok_s[:, 0:1])

                inp_s = out_s @ self.syl_emb.weight
                w_oh_list.append(out_s)
                w_idx_list.append(out_s.argmax(dim=-1))

            raw_word_oh = torch.stack(w_oh_list, dim=1)  # [B, S, P]
            word_oh = sent_alive.unsqueeze(-1) * raw_word_oh + (1.0 - sent_alive.unsqueeze(-1)) * eow_word
            word_idx = word_oh.argmax(dim=-1)

            # Zero out <EOW> when summarizing word for next Planner step
            active_syl_mask = 1.0 - word_oh[:, :, 0:1]
            prev_word_vec = ((word_oh * active_syl_mask) @ self.word_summary_emb.weight).sum(dim=1)

            all_words_oh.append(word_oh)
            all_words_idx.append(word_idx)
            all_active.append(sent_alive.squeeze(-1))

        return (
            torch.stack(all_words_oh, dim=1),      # [B, W, S, P]
            torch.stack(all_words_idx, dim=1),     # [B, W, S]
            torch.stack(all_active, dim=1),        # [B, W]
            syl_count,
            opt_word_count,
        )

    def imitation_loss(
        self,
        x_idx: torch.Tensor,
        target_words: torch.Tensor,
        target_active: torch.Tensor,
    ) -> torch.Tensor:
        B = x_idx.size(0)
        P = self.cfg.num_phonemes
        W = self.cfg.max_words
        S = self.cfg.max_syl

        m_enc = self.encoder(encode_missions(x_idx, self.cfg))
        h_plan = m_enc
        prev_word_vec = self.sos_word.expand(B, -1)

        total_syl_ce = torch.zeros((), device=x_idx.device)
        total_syl_weight = torch.zeros((), device=x_idx.device)
        stop_losses = []

        for w in range(W):
            pos_w = self.plan_pos(self.plan_ids[w]).unsqueeze(0)
            h_plan = self.plan_gru(prev_word_vec + pos_w + m_enc, h_plan)

            w_act = target_active[:, w]
            if w >= self.cfg.min_words:
                stop_logits = self.stop_head(h_plan)
                stop_losses.append(F.cross_entropy(stop_logits, w_act.long()))

            h_syl = h_plan
            inp_s = self.sos_syl.expand(B, -1)
            mask_s = w_act.clone()

            for s in range(S):
                pos_s = self.syl_pos(self.syl_ids[s]).unsqueeze(0)
                h_syl = self.word_gru(inp_s + pos_s, h_syl)
                logits_s = self.syl_head(h_syl)
                if s == 0:
                    logits_s = logits_s.clone()
                    logits_s[:, 0] = -1e9

                tgt_s = target_words[:, w, s]
                ce = F.cross_entropy(logits_s, tgt_s, reduction="none")
                total_syl_ce = total_syl_ce + (ce * mask_s).sum()
                total_syl_weight = total_syl_weight + mask_s.sum()

                mask_s = mask_s * (tgt_s != 0).float()
                inp_s = self.syl_emb(tgt_s)

            # Summary of teacher word for next Planner step
            tgt_w = target_words[:, w, :]
            non_eow = (tgt_w != 0).float().unsqueeze(-1)
            prev_word_vec = (self.word_summary_emb(tgt_w) * non_eow).sum(dim=1) * w_act.unsqueeze(-1)

        loss = total_syl_ce / total_syl_weight.clamp(min=1.0)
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

        # Shared WordEncoder (NO word-position embeddings -> enforces context-free morphology!)
        self.syl_emb = nn.Embedding(P, H)
        self.syl_pos = nn.Embedding(cfg.max_syl, H)
        self.word_gru = nn.GRUCell(H, H)
        self.word_h0 = nn.Parameter(torch.zeros(1, H))
        self.word_proj = nn.Sequential(
            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.GELU(),
        )

        # Order-invariant SentenceIntegrator
        enc_layer = nn.TransformerEncoderLayer(
            d_model=H,
            nhead=4,
            dim_feedforward=H * 2,
            dropout=0.1,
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