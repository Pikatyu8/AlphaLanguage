import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import EpisodicConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v7_episodic.story_engine import (
    ACTIONS,
    CONDITIONS,
    ENTITIES,
    PAD_ID,
    SECTORS,
    SIGNALS,
    render_stories_to_ids,
    sample_incidents,
)

HEAD_SPECS: List[Tuple[str, int]] = [
    ("e1_ent", len(ENTITIES)),
    ("e1_sig", len(SIGNALS)),
    ("e1_cond", len(CONDITIONS)),
    ("e1_sec", len(SECTORS)),
    ("has_chain", 2),
    ("chain_rel", 2),
    ("chain_dir", 2),
    ("has_obs", 2),
    ("obs_act", len(ACTIONS)),
    ("obs_outcome", 3),
    ("tgt_ent", len(ENTITIES)),
    ("tgt_sig", len(SIGNALS)),
    ("tgt_cond", len(CONDITIONS)),
    ("tgt_act", len(ACTIONS)),
    ("tgt_sec", len(SECTORS)),
]


class StoryListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, vocab_size: int, max_len: int, hidden_dim: int = 128):
        super().__init__()
        self.max_len = max_len
        self.word_emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len + 1, hidden_dim)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=2, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, dim) for name, dim in HEAD_SPECS}
        )
        self.register_buffer("pos_ids", torch.arange(max_len + 1, dtype=torch.long))

    def forward(self, story_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = story_ids.size(0)
        cls_exp = self.cls_tok.expand(B, -1, -1)
        tok_e = self.word_emb(story_ids)
        x = torch.cat([cls_exp, tok_e], dim=1) + self.pos_emb(self.pos_ids).unsqueeze(0)

        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=story_ids.device)
        pad_mask = torch.cat([cls_mask, story_ids == PAD_ID], dim=1)
        enc = self.encoder(x, src_key_padding_mask=pad_mask)
        feat = self.norm(enc[:, 0, :])
        return {name: head(feat) for name, head in self.heads.items()}

    @torch.no_grad()
    def decode_rescue_probs(self, story_ids: torch.Tensor) -> torch.Tensor:
        # Returns concatenated probabilities for 16x16 Executor: [tgt_ent, tgt_sig, tgt_cond, tgt_sec]
        out = self.forward(story_ids)
        return torch.cat(
            [
                F.softmax(out["tgt_ent"], dim=-1),
                F.softmax(out["tgt_sig"], dim=-1),
                F.softmax(out["tgt_cond"], dim=-1),
                F.softmax(out["tgt_sec"], dim=-1),
            ],
            dim=-1,
        )


def _incident_loss(
    logits: Dict[str, torch.Tensor], inc: Dict[str, torch.Tensor]
) -> torch.Tensor:
    losses = []
    for name, _ in HEAD_SPECS:
        ce = F.cross_entropy(logits[name], inc[name], reduction="none")
        if name in ("chain_rel", "chain_dir"):
            m = inc["has_chain"].float()
            losses.append((ce * m).sum() / m.sum().clamp(min=1.0))
        elif name in ("obs_act", "obs_outcome"):
            m = inc["has_obs"].float()
            losses.append((ce * m).sum() / m.sum().clamp(min=1.0))
        else:
            losses.append(ce.mean())
    return torch.stack(losses).sum()


@torch.no_grad()
def evaluate_listener(
    listener: StoryListener,
    story_ids: torch.Tensor,
    inc: Dict[str, torch.Tensor],
) -> Dict[str, float]:
    listener.eval()
    logits = listener(story_ids)
    preds = {name: lg.argmax(dim=-1) for name, lg in logits.items()}

    exact_tgt = (
        (preds["tgt_ent"] == inc["tgt_ent"])
        & (preds["tgt_sig"] == inc["tgt_sig"])
        & (preds["tgt_cond"] == inc["tgt_cond"])
        & (preds["tgt_act"] == inc["tgt_act"])
        & (preds["tgt_sec"] == inc["tgt_sec"])
    ).float().mean().item()

    chain_mask = inc["has_chain"] == 1
    role_acc = (
        (preds["chain_dir"][chain_mask] == inc["chain_dir"][chain_mask])
        .float()
        .mean()
        .item()
        if chain_mask.any()
        else 1.0
    )

    t_sec = inc["tgt_sec"].cpu().tolist()
    p_sec = preds["tgt_sec"].cpu().tolist()
    f1 = compute_macro_f1(t_sec, p_sec, len(SECTORS))
    mcc = compute_mcc(t_sec, p_sec, len(SECTORS))

    obs_mask = inc["has_obs"] == 1
    obs_acc = (
        (preds["obs_outcome"][obs_mask] == inc["obs_outcome"][obs_mask])
        .float()
        .mean()
        .item()
        if obs_mask.any()
        else 1.0
    )
    return {
        "tgt_exact": exact_tgt,
        "role_acc": role_acc,
        "obs_acc": obs_acc,
        "macro_f1": f1,
        "mcc": mcc,
    }


def train_story_listener(
    cfg: EpisodicConfig,
    vocab_size: int,
    word_to_id: Dict[str, int],
    device: torch.device,
) -> StoryListener:
    print(
        f"\nStage 1: Multi-Sentence Incident StoryListener "
        f"(vocab={vocab_size}, max_len={cfg.max_story_len})\n"
    )
    train_inc = sample_incidents(cfg.train_stories, device)
    eval_inc = sample_incidents(cfg.eval_stories, device)
    train_ids, _ = render_stories_to_ids(train_inc, word_to_id, cfg.max_story_len, device)
    eval_ids, _ = render_stories_to_ids(eval_inc, word_to_id, cfg.max_story_len, device)

    listener = StoryListener(vocab_size, cfg.max_story_len, cfg.hidden_dim).to(device)
    opt = torch.optim.AdamW(listener.parameters(), lr=cfg.listener_lr)
    n = cfg.train_stories

    print(f"{'Epoch':<8} | {'RescueAcc':<9} | {'RoleOrder':<9} | {'ObsAcc':<7} | {'F1':<6} | {'MCC':<6} | {'Time'}")
    print("-" * 68)
    t0 = time.time()

    for ep in range(1, cfg.listener_epochs + 1):
        listener.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.listener_bs):
            mb = perm[start : start + cfg.listener_bs]
            mb_inc = {k: v[mb] for k, v in train_inc.items()}
            logits = listener(train_ids[mb])
            loss = _incident_loss(logits, mb_inc)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(listener.parameters(), 1.0)
            opt.step()

        if ep % 3 == 0 or ep == cfg.listener_epochs:
            st = evaluate_listener(listener, eval_ids, eval_inc)
            print(
                f"{f'{ep}/{cfg.listener_epochs}':<8} | {st['tgt_exact']*100:8.1f}% | "
                f"{st['role_acc']*100:8.1f}% | {st['obs_acc']*100:6.1f}% | "
                f"{st['macro_f1']:6.3f} | {st['mcc']:6.3f} | {time.time()-t0:4.1f}s"
            )

    return listener