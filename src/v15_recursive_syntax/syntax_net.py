import os
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import RecursiveSyntaxConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import PAD_TOK
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP
from src.v15_recursive_syntax.syntax_gen import (
    A_HEAD_DIMS,
    A_HEAD_SPECS,
    ENV_HEAD_DIMS,
    ENV_HEAD_SPECS,
    MAX_DEPTH,
    NODE_HEAD_DIMS,
    NODE_HEAD_SPECS,
    Q_HEAD_DIMS,
    Q_HEAD_SPECS,
    REC_VOCAB_SIZE,
    S2_HEAD_DIMS,
    S2_HEAD_SPECS,
    S3_HEAD_DIMS,
    S3_HEAD_SPECS,
    RecDoc,
    SyntaxVocab,
    _pack_docs,
    generate_rec_dataset,
    sample_rec_doc,
    swap_causal_roles,
    swap_first_two_nodes,
)

POINTER_KEYS = {
    "s2_cause_idx",
    "s2_eff_idx",
    "s3_cond_idx",
    "s3_tgt_idx",
    "q_q_arg_idx",
}
AUX_SPECS = [
    ("aux_s2_cause_kind", "s2_cause_idx"),
    ("aux_s2_eff_kind", "s2_eff_idx"),
    ("aux_s3_cond_kind", "s3_cond_idx"),
    ("aux_s3_tgt_kind", "s3_tgt_idx"),
    ("aux_q_arg_kind", "q_q_arg_idx"),
]


class PointerHead(nn.Module):
    """Scaled dot-product pointer over parsed S1 node anchor vectors (float32-safe under bf16)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.scale = d_model ** -0.5
        self.q_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.k_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        h_clause: torch.Tensor,            # [B, d_model]
        h_nodes: torch.Tensor,             # [B, 4, d_model]
        node_mask: torch.Tensor | None,    # [B, 4] bool
    ) -> torch.Tensor:
        q = self.q_proj(h_clause).float()
        k = self.k_proj(h_nodes).float()
        logits = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * self.scale
        if node_mask is not None:
            logits = logits.masked_fill(~node_mask, -1e9)
        return logits


class RecursiveSyntaxListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: RecursiveSyntaxConfig):
        super().__init__()
        self.cfg = cfg
        num_lm = len(AXIS_LOOKUP["landmark"][0])
        self.tok_emb = nn.Embedding(REC_VOCAB_SIZE, cfg.d_model, padding_idx=PAD_TOK)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)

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

        self.env_heads = nn.ModuleDict({k: nn.Linear(cfg.d_model, d) for k, d in ENV_HEAD_SPECS})
        # One shared decoder applied to every nested 'which' ('ri') anchor
        self.node_heads = nn.ModuleDict({k: nn.Linear(cfg.d_model, d) for k, d in NODE_HEAD_SPECS})
        self.s2_heads = nn.ModuleDict(
            {k: nn.Linear(cfg.d_model, d) for k, d in S2_HEAD_SPECS if f"s2_{k}" not in POINTER_KEYS}
        )
        self.s3_heads = nn.ModuleDict(
            {k: nn.Linear(cfg.d_model, d) for k, d in S3_HEAD_SPECS if f"s3_{k}" not in POINTER_KEYS}
        )
        self.q_heads = nn.ModuleDict(
            {k: nn.Linear(cfg.d_model, d) for k, d in Q_HEAD_SPECS if f"q_{k}" not in POINTER_KEYS}
        )
        self.a_heads = nn.ModuleDict({k: nn.Linear(cfg.d_model, d) for k, d in A_HEAD_SPECS})

        # Explicit bilinear pointer heads + auxiliary mention-kind heads for role-bound coreference
        self.pointers = nn.ModuleDict({k: PointerHead(cfg.d_model) for k in sorted(POINTER_KEYS)})
        self.aux_heads = nn.ModuleDict({ak: nn.Linear(cfg.d_model, num_lm) for ak, _ in AUX_SPECS})

        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len, dtype=torch.long))

    def forward(
        self,
        tok_ids: torch.Tensor,
        anchor_pos: torch.Tensor,
        node_mask: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        B = tok_ids.size(0)
        x = self.tok_emb(tok_ids) + self.pos_emb(self.pos_ids).unsqueeze(0)
        pad_mask = tok_ids == PAD_TOK
        enc = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        # Anchor layout: [sep_s1, ri_0, ri_1, ri_2, ri_3, sep_s2, sep_s3, sep_q, sep_a]
        b_idx = torch.arange(B, device=tok_ids.device).unsqueeze(1)
        h_anc = enc[b_idx, anchor_pos]  # [B, 9, d_model]

        out: Dict[str, torch.Tensor] = {}
        h_env = h_anc[:, 0, :]
        h_nodes = h_anc[:, 1:5, :]
        h_s2 = h_anc[:, 5, :]
        h_s3 = h_anc[:, 6, :]
        h_q = h_anc[:, 7, :]
        h_a = h_anc[:, 8, :]

        for k, head in self.env_heads.items():
            out[f"env_{k}"] = head(h_env)
        for k, head in self.node_heads.items():
            out[f"node_{k}"] = head(h_nodes)
        for k, head in self.s2_heads.items():
            out[f"s2_{k}"] = head(h_s2)
        for k, head in self.s3_heads.items():
            out[f"s3_{k}"] = head(h_s3)
        for k, head in self.q_heads.items():
            out[f"q_{k}"] = head(h_q)
        for k, head in self.a_heads.items():
            out[f"a_{k}"] = head(h_a)

        out["s2_cause_idx"] = self.pointers["s2_cause_idx"](h_s2, h_nodes, node_mask)
        out["s2_eff_idx"] = self.pointers["s2_eff_idx"](h_s2, h_nodes, node_mask)
        out["s3_cond_idx"] = self.pointers["s3_cond_idx"](h_s3, h_nodes, node_mask)
        out["s3_tgt_idx"] = self.pointers["s3_tgt_idx"](h_s3, h_nodes, node_mask)
        out["q_q_arg_idx"] = self.pointers["q_q_arg_idx"](h_q, h_nodes, node_mask)

        out["aux_s2_cause_kind"] = self.aux_heads["aux_s2_cause_kind"](h_s2)
        out["aux_s2_eff_kind"] = self.aux_heads["aux_s2_eff_kind"](h_s2)
        out["aux_s3_cond_kind"] = self.aux_heads["aux_s3_cond_kind"](h_s3)
        out["aux_s3_tgt_kind"] = self.aux_heads["aux_s3_tgt_kind"](h_s3)
        out["aux_q_arg_kind"] = self.aux_heads["aux_q_arg_kind"](h_q)
        return out


def _compute_loss(
    out: Dict[str, torch.Tensor],
    y_mb: Dict[str, torch.Tensor],
    nmask_mb: torch.Tensor,
) -> torch.Tensor:
    losses: List[torch.Tensor] = []
    mask_f = nmask_mb.float()
    denom = mask_f.sum().clamp(min=1.0)
    lm_mat = y_mb["node_landmark"]

    for k, lg in out.items():
        if k.startswith("aux_"):
            continue
        tgt = y_mb[k]
        if k.startswith("node_"):
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
            losses.append((ce.view_as(mask_f) * mask_f).sum() / denom)
        elif k in POINTER_KEYS:
            # Compute pointer CE in float32 for crisp dot-product gradients
            losses.append(2.0 * F.cross_entropy(lg.float(), tgt))
        else:
            losses.append(F.cross_entropy(lg, tgt))

    for aux_key, idx_key in AUX_SPECS:
        aux_tgt = lm_mat.gather(1, y_mb[idx_key].unsqueeze(1)).squeeze(1)
        losses.append(F.cross_entropy(out[aux_key], aux_tgt))

    return torch.stack(losses).sum()


@torch.no_grad()
def evaluate_recursive_listener(
    model: RecursiveSyntaxListener,
    x_ev: torch.Tensor,
    anc_ev: torch.Tensor,
    nm_ev: torch.Tensor,
    y_ev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    bs = 128
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    preds: Dict[str, List] = {k: [] for k in y_ev}

    for start in range(0, x_ev.size(0), bs):
        bx = x_ev[start : start + bs].to(device)
        ba = anc_ev[start : start + bs].to(device)
        bnm = nm_ev[start : start + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bx, ba, bnm)
        for k in y_ev:
            preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())

    n = x_ev.size(0)
    nm_cpu = nm_ev.tolist()

    def group_exact(keys: List[str], node_group: bool = False) -> float:
        hits = 0
        for i in range(n):
            ok = True
            for k in keys:
                if node_group:
                    t_row = y_ev[k][i].tolist()
                    p_row = preds[k][i]
                    if any(nm_cpu[i][ni] and p_row[ni] != t_row[ni] for ni in range(MAX_DEPTH)):
                        ok = False
                        break
                else:
                    if preds[k][i] != int(y_ev[k][i].item()):
                        ok = False
                        break
            hits += int(ok)
        return hits / max(1, n)

    env_keys = [f"env_{k}" for k in ENV_HEAD_DIMS]
    node_keys = [f"node_{k}" for k in NODE_HEAD_DIMS]
    s2_keys = [f"s2_{k}" for k in S2_HEAD_DIMS]
    s3_keys = [f"s3_{k}" for k in S3_HEAD_DIMS]
    q_keys = [f"q_{k}" for k in Q_HEAD_DIMS]
    a_keys = [f"a_{k}" for k in A_HEAD_DIMS]

    env_ex = group_exact(env_keys)
    node_ex = group_exact(node_keys, node_group=True)
    s2_ex = group_exact(s2_keys)
    s3_ex = group_exact(s3_keys)
    qa_ex = group_exact(q_keys + a_keys)

    doc_hits = 0
    rel_t: List[int] = []
    rel_p: List[int] = []
    ans_t: List[int] = []
    ans_p: List[int] = []
    for i in range(n):
        all_ok = True
        for k in env_keys + s2_keys + s3_keys + q_keys + a_keys:
            if preds[k][i] != int(y_ev[k][i].item()):
                all_ok = False
                break
        if all_ok:
            for k in node_keys:
                t_row = y_ev[k][i].tolist()
                p_row = preds[k][i]
                if any(nm_cpu[i][ni] and p_row[ni] != t_row[ni] for ni in range(MAX_DEPTH)):
                    all_ok = False
                    break
        doc_hits += int(all_ok)
        for ni in range(MAX_DEPTH):
            if nm_cpu[i][ni]:
                rel_t.append(int(y_ev["node_rel_dir"][i, ni].item()))
                rel_p.append(preds["node_rel_dir"][i][ni])
        ans_t.append(int(y_ev["a_ans_kind"][i].item()))
        ans_p.append(preds["a_ans_kind"][i])

    return {
        "doc_exact": doc_hits / max(1, n),
        "env_exact": env_ex,
        "node_exact": node_ex,
        "s2_exact": s2_ex,
        "s3_exact": s3_ex,
        "qa_exact": qa_ex,
        "rel_mcc": compute_mcc(rel_t, rel_p, 4),
        "ans_f1": compute_macro_f1(ans_t, ans_p, A_HEAD_DIMS["ans_kind"]),
    }


@torch.no_grad()
def evaluate_role_swaps(
    model: RecursiveSyntaxListener,
    sv: SyntaxVocab,
    cfg: RecursiveSyntaxConfig,
    device: torch.device,
    num_docs: int = 250,
) -> Dict[str, float]:
    model.eval()
    orig_docs = [sample_rec_doc(depth=4) for _ in range(num_docs)]
    c_swaps = [swap_causal_roles(d) for d in orig_docs]
    n_swaps = [swap_first_two_nodes(d) for d in orig_docs]

    def run_batch(docs: List[RecDoc]) -> Dict[str, List[int]]:
        x, anc, nm, y, _ = _pack_docs(sv, docs, cfg.max_seq_len)
        keys = ["s2_cause_idx", "s2_eff_idx", "s3_cond_idx", "s3_tgt_idx", "a_ans_kind"]
        preds: Dict[str, List[int]] = {k: [] for k in keys}
        for start in range(0, x.size(0), 128):
            out = model(
                x[start : start + 128].to(device),
                anc[start : start + 128].to(device),
                nm[start : start + 128].to(device),
            )
            for k in keys:
                preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())
        return {
            **{f"p_{k}": preds[k] for k in keys},
            **{f"t_{k}": y[k].tolist() for k in keys},
        }

    ro = run_batch(orig_docs)
    rc = run_batch(c_swaps)
    rn = run_batch(n_swaps)

    causal_flip = sum(
        1
        for i in range(num_docs)
        if ro["p_s2_cause_idx"][i] == ro["t_s2_cause_idx"][i]
        and ro["p_s2_eff_idx"][i] == ro["t_s2_eff_idx"][i]
        and rc["p_s2_cause_idx"][i] == rc["t_s2_cause_idx"][i]
        and rc["p_s2_eff_idx"][i] == rc["t_s2_eff_idx"][i]
    ) / max(1, num_docs)

    node_flip = sum(
        1
        for i in range(num_docs)
        if all(
            ro[f"p_{k}"][i] == ro[f"t_{k}"][i] and rn[f"p_{k}"][i] == rn[f"t_{k}"][i]
            for k in ("s2_cause_idx", "s2_eff_idx", "s3_cond_idx", "s3_tgt_idx", "a_ans_kind")
        )
    ) / max(1, num_docs)

    return {"causal_swap_ok": causal_flip, "node_swap_ok": node_flip}


def save_recursive_ckpt(model: RecursiveSyntaxListener, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": "recursive", "model": model.state_dict()}, path)
    print(f"Saved model binary to '{path}'")


def load_recursive_ckpt(
    cfg: RecursiveSyntaxConfig, device: torch.device, path: str
) -> RecursiveSyntaxListener:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = RecursiveSyntaxListener(cfg).to(device)
    model.load_state_dict(payload["model"])
    print(f"Loaded model binary from '{path}'")
    return model


def train_recursive_listener(
    sv: SyntaxVocab, cfg: RecursiveSyntaxConfig, device: torch.device
) -> RecursiveSyntaxListener:
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval recursive passages "
        f"(depth 2-4, 65 heads + pointer coref, max_seq_len={cfg.max_seq_len})..."
    )
    x_tr, anc_tr, nm_tr, y_tr, wc_tr = generate_rec_dataset(sv, cfg.train_docs, cfg)
    x_ev, anc_ev, nm_ev, y_ev, wc_ev = generate_rec_dataset(sv, cfg.eval_docs, cfg)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(
        f"Word counts: train min={min(wc_tr)}, avg={sum(wc_tr)/len(wc_tr):.1f}, max={max(wc_tr)} | "
        f"eval max={max(wc_ev)} | Max syllable+space len: {max_obs}/{cfg.max_seq_len}"
    )

    model = RecursiveSyntaxListener(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = x_tr.size(0)

    print(
        f"Training 4-layer Pre-LN RecursiveSyntaxListener on {device} "
        f"(vocab={REC_VOCAB_SIZE}, bf16={use_bf16})\n"
    )
    print(
        f"{'Epoch':<7} | {'DocAll':<7} | {'Env':<6} | {'Nodes':<6} | "
        f"{'S2Caus':<6} | {'S3Cond':<6} | {'S4QA':<6} | {'RelMCC':<6} | {'Time'}"
    )
    print("-" * 74)
    t0 = time.time()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, cfg.batch_size):
            mb = perm[start : start + cfg.batch_size]
            bx = x_tr[mb].to(device)
            ba = anc_tr[mb].to(device)
            bnm = nm_tr[mb].to(device)
            by = {k: v[mb].to(device) for k, v in y_tr.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx, ba, bnm)
                loss = _compute_loss(out, by, bnm)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        if ep % 2 == 0 or ep == cfg.epochs:
            st = evaluate_recursive_listener(model, x_ev, anc_ev, nm_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | {st['doc_exact']*100:5.1f}%  | "
                f"{st['env_exact']*100:5.1f}% | {st['node_exact']*100:5.1f}% | "
                f"{st['s2_exact']*100:5.1f}% | {st['s3_exact']*100:5.1f}% | "
                f"{st['qa_exact']*100:5.1f}% | {st['rel_mcc']:6.3f} | {time.time()-t0:4.1f}s"
            )

    save_recursive_ckpt(model, cfg.ckpt_path)
    return model