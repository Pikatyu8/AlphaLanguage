import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import AmbientConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import PAD_TOK, SYL_VOCAB_SIZE
from src.v11_ambient.ambient_vocab import (
    HEAD_DIMS,
    HEAD_NAMES,
    HEAD_SPECS,
    AmbientLexicon,
    generate_ambient_dataset,
)

class AmbientListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: AmbientConfig):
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
            {name: nn.Linear(cfg.d_model, dim) for name, dim in HEAD_SPECS}
        )
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len + 1, dtype=torch.long))

    def forward(self, syl_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = syl_ids.size(0)
        cls = self.cls_tok.expand(B, -1, -1)
        x = torch.cat([cls, self.syl_emb(syl_ids)], dim=1) + self.pos_emb(self.pos_ids).unsqueeze(0)

        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=syl_ids.device)
        pad_mask = torch.cat([cls_mask, syl_ids == PAD_TOK], dim=1)
        enc = self.encoder(x, src_key_padding_mask=pad_mask)
        feat = self.norm(enc[:, 0, :])
        return {name: head(feat) for name, head in self.heads.items()}

@torch.no_grad()
def evaluate_ambient_listener(
    model: AmbientListener,
    x_eval: torch.Tensor,
    y_eval: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[Dict[str, float], Dict[str, Tuple[float, float, float]]]:
    model.eval()
    bs = 512
    preds_all: Dict[str, List[int]] = {name: [] for name in HEAD_NAMES}

    for start in range(0, x_eval.size(0), bs):
        bx = x_eval[start : start + bs].to(device)
        out = model(bx)
        for name, lg in out.items():
            preds_all[name].extend(lg.argmax(dim=-1).cpu().tolist())

    n = x_eval.size(0)
    exact_hits = 0
    for i in range(n):
        if all(preds_all[name][i] == int(y_eval[name][i].item()) for name in HEAD_NAMES):
            exact_hits += 1

    per_axis: Dict[str, Tuple[float, float, float]] = {}
    accs: List[float] = []
    f1s: List[float] = []
    mccs: List[float] = []
    for name in HEAD_NAMES:
        t = y_eval[name].tolist()
        p = preds_all[name]
        acc = sum(1 for a, b in zip(t, p) if a == b) / max(1, len(t))
        f1 = compute_macro_f1(t, p, HEAD_DIMS[name])
        mcc = compute_mcc(t, p, HEAD_DIMS[name])
        per_axis[name] = (acc, f1, mcc)
        accs.append(acc)
        f1s.append(f1)
        mccs.append(mcc)

    summary = {
        "exact_acc": exact_hits / max(1, n),
        "mean_acc": sum(accs) / len(accs),
        "mean_f1": sum(f1s) / len(f1s),
        "mean_mcc": sum(mccs) / len(mccs),
        "min_acc": min(accs),
    }
    return summary, per_axis

def save_ambient_ckpt(model: AmbientListener, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": "ambient", "model": model.state_dict()}, path)
    print(f"Saved model binary to '{path}'")

def load_ambient_ckpt(
    cfg: AmbientConfig, device: torch.device, path: str
) -> AmbientListener:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = AmbientListener(cfg).to(device)
    model.load_state_dict(payload["model"])
    print(f"Loaded model binary from '{path}'")
    return model

def train_ambient_listener(
    lex: AmbientLexicon, cfg: AmbientConfig, device: torch.device
) -> Tuple[AmbientListener, Dict[str, Tuple[float, float, float]]]:
    print(
        f"\nBuilding {cfg.train_scenes:,} train / {cfg.eval_scenes:,} unseen eval "
        f"ambient descriptions ({len(HEAD_NAMES)} heads, omit_prob={cfg.omit_prob}, max_len={cfg.max_seq_len})..."
    )
    x_tr, y_tr = generate_ambient_dataset(lex, cfg.train_scenes, cfg)
    x_ev, y_ev = generate_ambient_dataset(lex, cfg.eval_scenes, cfg)

    actual_max = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(f"Observed max syllable+space sequence length: {actual_max}/{cfg.max_seq_len}")

    model = AmbientListener(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    n = x_tr.size(0)

    print(
        f"Training 3-layer Pre-LN AmbientListener on {device} "
        f"(syl_vocab={SYL_VOCAB_SIZE}, heads={len(HEAD_NAMES)})\n"
    )
    print(
        f"{'Epoch':<7} | {'Exact22':<8} | {'MeanAcc':<7} | {'MinAcc':<7} | "
        f"{'MeanF1':<7} | {'MeanMCC':<7} | {'Time'}"
    )
    print("-" * 68)
    t0 = time.time()
    last_per_axis: Dict[str, Tuple[float, float, float]] = {}

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, cfg.batch_size):
            mb = perm[start : start + cfg.batch_size]
            bx = x_tr[mb].to(device)
            out = model(bx)
            loss = torch.stack(
                [F.cross_entropy(out[name], y_tr[name][mb].to(device)) for name in HEAD_NAMES]
            ).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % 2 == 0 or ep == cfg.epochs:
            st, last_per_axis = evaluate_ambient_listener(model, x_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | {st['exact_acc']*100:6.1f}%  | "
                f"{st['mean_acc']*100:6.1f}% | {st['min_acc']*100:6.1f}% | "
                f"{st['mean_f1']:7.3f} | {st['mean_mcc']:7.3f} | {time.time()-t0:4.1f}s"
            )

    save_ambient_ckpt(model, cfg.ckpt_path)
    return model, last_per_axis