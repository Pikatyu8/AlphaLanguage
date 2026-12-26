import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import TacticalConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import ARITY_KEYS, PAD_TOK, SYL_VOCAB_SIZE
from src.v14_ma_tactical.tactical_vocab import (
    TAC_HEAD_DIMS,
    TAC_HEAD_NAMES,
    TAC_HEAD_SPECS,
    TacticalVocab,
    render_tactical_briefings,
    sample_tactical_missions,
)

class TacticalListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: TacticalConfig):
        super().__init__()
        self.cfg = cfg
        self.syl_emb = nn.Embedding(SYL_VOCAB_SIZE, cfg.d_model, padding_idx=PAD_TOK)
        self.pos_emb = nn.Embedding(cfg.max_seq_len + 1, cfg.d_model)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.d_model * 3,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=cfg.num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(cfg.d_model, dim) for name, dim in TAC_HEAD_SPECS}
        )
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len + 1, dtype=torch.long))

    def forward(self, syl_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = syl_ids.size(0)
        cls = self.cls_tok.expand(B, -1, -1)
        x = torch.cat([cls, self.syl_emb(syl_ids)], dim=1) + self.pos_emb(self.pos_ids).unsqueeze(0)

        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=syl_ids.device)
        pad_mask = torch.cat([cls_mask, syl_ids == PAD_TOK], dim=1)
        enc = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))
        feat = enc[:, 0, :]
        return {name: head(feat) for name, head in self.heads.items()}

    @torch.no_grad()
    def decode_briefing_probs(self, syl_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.forward(syl_ids)
        return {k: F.softmax(lg, dim=-1) for k, lg in out.items()}

@torch.no_grad()
def evaluate_tactical_listener(
    model: TacticalListener,
    x_ev: torch.Tensor,
    y_ev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    bs = 512
    preds: Dict[str, List[int]] = {k: [] for k in TAC_HEAD_NAMES}
    for start in range(0, x_ev.size(0), bs):
        out = model(x_ev[start : start + bs].to(device))
        for k, lg in out.items():
            preds[k].extend(lg.argmax(dim=-1).cpu().tolist())

    n = x_ev.size(0)
    y_cpu = {k: y_ev[k].cpu().tolist() for k in TAC_HEAD_NAMES}
    exact = sum(
        1 for i in range(n) if all(preds[k][i] == y_cpu[k][i] for k in TAC_HEAD_NAMES)
    ) / max(1, n)
    accs = [sum(1 for a, b in zip(y_cpu[k], preds[k]) if a == b) / max(1, n) for k in TAC_HEAD_NAMES]
    act_accs = [
        sum(1 for a, b in zip(y_cpu[f"o{j}_act"], preds[f"o{j}_act"]) if a == b) / max(1, n)
        for j in (1, 2, 3)
    ]
    arity_mcc = compute_mcc(y_cpu["arity"], preds["arity"], len(ARITY_KEYS))
    mean_f1 = sum(
        compute_macro_f1(y_cpu[k], preds[k], TAC_HEAD_DIMS[k]) for k in TAC_HEAD_NAMES
    ) / len(TAC_HEAD_NAMES)
    return {
        "exact17": exact,
        "mean_acc": sum(accs) / len(accs),
        "tool_acc": sum(act_accs) / 3.0,
        "arity_mcc": arity_mcc,
        "mean_f1": mean_f1,
    }

def train_tactical_listener(
    vocab: TacticalVocab, cfg: TacticalConfig, device: torch.device
) -> TacticalListener:
    print(
        f"\nStage 1: TacticalListener (27-29 word AlphaLang briefings, "
        f"{len(TAC_HEAD_NAMES)} heads, max_len={cfg.max_seq_len})"
    )
    y_tr = sample_tactical_missions(cfg.train_briefings, device)
    y_ev = sample_tactical_missions(cfg.eval_briefings, device)
    x_tr, _ = render_tactical_briefings(vocab, y_tr, cfg.max_seq_len, device)
    x_ev, _ = render_tactical_briefings(vocab, y_ev, cfg.max_seq_len, device)

    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(f"Observed max briefing syllable+space length: {max_obs}/{cfg.max_seq_len}")

    model = TacticalListener(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.listener_lr)
    n = x_tr.size(0)

    print(
        f"\n{'Epoch':<7} | {'Exact17':<8} | {'MeanAcc':<7} | {'ToolAcc':<7} | "
        f"{'ArityMCC':<8} | {'MeanF1':<6} | {'Time'}"
    )
    print("-" * 68)
    t0 = time.time()

    for ep in range(1, cfg.listener_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.listener_bs):
            mb = perm[start : start + cfg.listener_bs]
            out = model(x_tr[mb])
            loss = torch.stack(
                [F.cross_entropy(out[k], y_tr[k][mb]) for k in TAC_HEAD_NAMES]
            ).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % 2 == 0 or ep == cfg.listener_epochs:
            st = evaluate_tactical_listener(model, x_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.listener_epochs}':<7} | {st['exact17']*100:6.1f}%  | "
                f"{st['mean_acc']*100:6.1f}% | {st['tool_acc']*100:6.1f}% | "
                f"{st['arity_mcc']:8.3f} | {st['mean_f1']:6.3f} | {time.time()-t0:4.1f}s"
            )

    return model