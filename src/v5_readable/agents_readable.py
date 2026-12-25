from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import ReadableConfig
from src.v5_readable.lexicon_env import ConceptMeta, word_idx_to_text


class ReadableSender(nn.Module):
    eow_mask_0: torch.Tensor
    forbid_mat: torch.Tensor

    def __init__(self, cfg: ReadableConfig, num_concepts: int):
        super().__init__()
        self.cfg = cfg
        self.num_concepts = num_concepts
        H = cfg.hidden_dim
        P = cfg.num_phonemes
        S = cfg.max_syl

        # Pure atomic concept speller: 1 concept -> 1 context-free word (zero synonyms/portmanteaus)
        self.concept_emb = nn.Embedding(num_concepts, H)
        self.speller = nn.Sequential(
            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, S * P),
        )
        with torch.no_grad():
            last_lin = self.speller[-1]
            if isinstance(last_lin, nn.Linear):
                for s in range(1, S):
                    last_lin.bias[s * P] = -0.5

        eow_mask_0 = torch.zeros(1, P)
        eow_mask_0[:, 0] = -1e9  # First syllable cannot be silent
        self.register_buffer("eow_mask_0", eow_mask_0)

        # Phonotactic rules: no repeated consecutive syllables (aa, kaka, riri)
        # and no CV -> V ending vowel clash (kaa, see, rii, loo, taa)
        forbid = torch.zeros(P, P)
        # Once a word hits a silent 0 slot, all remaining slots must stay silent
        # (prevents invisible collisions like [ri, se, ''] vs [ri, '', se])
        for next_i in range(1, P):
            forbid[0, next_i] = -1e9
        p_names = cfg.phonemes
        for prev_i in range(1, P):
            forbid[prev_i, prev_i] = -1e9
            last_char = p_names[prev_i][-1]
            for next_i in range(1, P):
                if len(p_names[next_i]) == 1 and p_names[next_i] == last_char:
                    forbid[prev_i, next_i] = -1e9
        self.register_buffer("forbid_mat", forbid)

    def forward_concepts(
        self, cids: torch.Tensor, tau: float = 1.0, eval_mode: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = cids.size(0)
        dev = cids.device
        S = self.cfg.max_syl
        P = self.cfg.num_phonemes

        raw_logits = self.speller(self.concept_emb(cids)).view(B, S, P)
        last_tok_oh = torch.zeros((B, P), device=dev)
        tok_oh_list = []
        prob_list = []

        for s in range(S):
            logits_s = raw_logits[:, s, :]
            if s == 0:
                logits_s = logits_s + self.eow_mask_0
            else:
                logits_s = logits_s + torch.matmul(last_tok_oh.detach(), self.forbid_mat)

            prob_list.append(F.softmax(logits_s, dim=-1))
            if eval_mode:
                tok_s = F.one_hot(logits_s.argmax(dim=-1), P).float()
            else:
                tok_s = F.gumbel_softmax(logits_s, tau=tau, hard=True, dim=-1)

            last_tok_oh = tok_s
            tok_oh_list.append(tok_s)

        return (
            torch.stack(tok_oh_list, dim=1),   # [B, S, P]
            torch.stack(prob_list, dim=1),     # [B, S, P]
            torch.stack(tok_oh_list, dim=1).argmax(dim=-1),  # [B, S]
        )

    def imitation_loss(self, cids: torch.Tensor, target_syls: torch.Tensor) -> torch.Tensor:
        B = cids.size(0)
        S = self.cfg.max_syl
        P = self.cfg.num_phonemes

        raw_logits = self.speller(self.concept_emb(cids)).view(B, S, P)
        last_tok_oh = torch.zeros((B, P), device=cids.device)
        losses = []

        for s in range(S):
            logits_s = raw_logits[:, s, :]
            if s == 0:
                logits_s = logits_s + self.eow_mask_0
            else:
                logits_s = logits_s + torch.matmul(last_tok_oh, self.forbid_mat)

            tgt_s = target_syls[:, s]
            losses.append(F.cross_entropy(logits_s, tgt_s))
            tgt_oh = F.one_hot(tgt_s, P).float()
            last_tok_oh = tgt_oh

        return torch.stack(losses).mean()

    @torch.no_grad()
    def mission_to_phrase(
        self,
        mission: List[int],
        lookup: Dict[Tuple[int, int], int],
        lex_words: List[str],
    ) -> str:
        words = []
        for k in self.cfg.syntax_order:
            key = (k, mission[k])
            if key in lookup:
                words.append(lex_words[lookup[key]])
        return " ".join(words)

    @torch.no_grad()
    def get_lexicon_strings(self, device: torch.device) -> Tuple[torch.Tensor, List[str]]:
        self.eval()
        cids = torch.arange(self.num_concepts, device=device)
        w_oh, _, w_idx = self.forward_concepts(cids, eval_mode=True)
        texts = [word_idx_to_text(row, self.cfg) for row in w_idx.cpu().tolist()]
        return w_oh, texts


class ReadableReceiver(nn.Module):
    syl_ids: torch.Tensor

    def __init__(self, cfg: ReadableConfig, num_concepts: int):
        super().__init__()
        self.cfg = cfg
        self.num_concepts = num_concepts
        H = cfg.hidden_dim
        P = cfg.num_phonemes
        S = cfg.max_syl
        syl_dim = 48

        self.syl_emb = nn.Embedding(P, syl_dim)
        self.syl_pos = nn.Embedding(S, syl_dim)
        self.decoder = nn.Sequential(
            nn.Linear(S * syl_dim, H),
            nn.LayerNorm(H),
            nn.GELU(),
            nn.Linear(H, H),
            nn.GELU(),
            nn.Linear(H, num_concepts),
        )
        self.register_buffer("syl_ids", torch.arange(S, dtype=torch.long))

    def forward(self, word_oh: torch.Tensor) -> torch.Tensor:
        B, S, _ = word_oh.shape
        emb = (word_oh @ self.syl_emb.weight) + self.syl_pos(self.syl_ids).unsqueeze(0)
        return self.decoder(emb.reshape(B, -1))

    @torch.no_grad()
    def decode_missions_probs(
        self,
        missions: torch.Tensor,
        sender: ReadableSender,
        metas: List[ConceptMeta],
    ) -> torch.Tensor:
        # Pure word-by-word discrete decoding (omitted Condition/Sector default to 0)
        device = missions.device
        B = missions.size(0)
        lookup = {(m.cat, m.val): m.cid for m in metas}
        lex_oh, _ = sender.get_lexicon_strings(device)
        word_probs = F.softmax(self.forward(lex_oh), dim=-1)  # [30, 30]

        cat_slices = []
        offset = 0
        for k, names in enumerate(self.cfg.attr_values):
            has_none = names[0] in ("none", "any")
            n_act = len(names) - (1 if has_none else 0)
            cat_slices.append((offset, offset + n_act, has_none))
            offset += n_act

        # Collect decoded probability per active concept in each mission
        acc_probs = torch.zeros((B, self.num_concepts), device=device)
        m_cpu = missions.cpu().tolist()
        for b, m in enumerate(m_cpu):
            active_cids = [lookup[(k, m[k])] for k in self.cfg.syntax_order if (k, m[k]) in lookup]
            if active_cids:
                # Elementwise max across spoken words in the sentence
                acc_probs[b] = word_probs[active_cids].max(dim=0).values

        parts = []
        for s_idx, e_idx, has_none in cat_slices:
            p_act = acc_probs[:, s_idx:e_idx]
            if has_none:
                p_none = (1.0 - p_act.sum(dim=-1, keepdim=True)).clamp(min=0.0, max=1.0)
                p_full = torch.cat([p_none, p_act], dim=-1)
            else:
                p_full = p_act
            parts.append(p_full / p_full.sum(dim=-1, keepdim=True).clamp(min=1e-8))
        return torch.cat(parts, dim=-1)