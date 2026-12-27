import os
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import AlleyPPOConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    PAD_TOK,
    PREFIX_MARKERS,
    SPACE_TOK,
    SYL_TO_ID,
    SYL_VOCAB_SIZE,
    parse_syllables,
)
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP
from src.v15_recursive_syntax.syntax_gen import SyntaxVocab
from src.v16_compact_lang.compact_codec import _glue

NUM_LM = len(AXIS_LOOKUP["landmark"][0])    # 16
NUM_NUM = len(NUMBER_KEYS)                  # 6
NUM_SZ = len(AXIS_LOOKUP["size"][0])        # 8
NUM_COL = len(AXIS_LOOKUP["color"][0]) + 1  # 9 (0=<none>)
NUM_VB = len(AXIS_LOOKUP["verb"][0])        # 6
NUM_AR = len(ARITY_KEYS)                    # 4
NUM_POS = len(AXIS_LOOKUP["position"][0])   # 8
NUM_DST = len(AXIS_LOOKUP["distance"][0])   # 4

ALLEY_HEAD_SPECS: List[Tuple[str, int]] = [
    ("has_sight", 2),
    ("landmark", NUM_LM),
    ("size", NUM_SZ),
    ("color", NUM_COL),
    ("verb", NUM_VB),
    ("polarity", 2),
    ("position", NUM_POS),
]
ALLEY_HEAD_NAMES = [n for n, _ in ALLEY_HEAD_SPECS]
ALLEY_HEAD_DIMS = dict(ALLEY_HEAD_SPECS)
ALLEY_PROB_DIM = sum(d for _, d in ALLEY_HEAD_SPECS)  # 51

def build_spec_replies(sv: SyntaxVocab) -> List[Tuple[str, str, str]]:
    """Build Specialist reply 3-tier dictionary dynamically from active grammar/lexicon."""
    fut = GRAMMAR_MARKERS["FUT"][0]
    neg = GRAMMAR_MARKERS["NEG"][0]
    aff = PREFIX_MARKERS["AFF"]
    go_w = sv.w("go")
    return [
        (".", ".", "(silent — keep going)"),
        (f"{go_w}{fut}", f"{fut} {go_w}", "Continue searching."),
        (neg, neg, "No, not the target — move on."),
        (aff, aff, "Confirmed! That matches the target!"),
    ]


def _word_ids(word: str, width: int) -> List[int]:
    ids = [SYL_TO_ID[s] for s in parse_syllables(word)]
    if len(ids) > width:
        raise ValueError(f"Word '{word}' ({len(ids)} syls) exceeds slot width {width}.")
    return ids + [PAD_TOK] * (width - len(ids))


class ScoutReportTables:
    """GPU syllable lookup tables guaranteeing 100% identical tokenization in Stage 1 & Stage 2."""

    def __init__(self, sv: SyntaxVocab, max_seq_len: int, device: torch.device):
        self.sv = sv
        self.max_seq_len = max_seq_len
        self.device = device

        lm_num = []
        for lm_w in AXIS_LOOKUP["landmark"][0]:
            row = []
            for ni, nk in enumerate(NUMBER_KEYS):
                aff = [GRAMMAR_MARKERS[nk][0]] if ni != 0 else []
                row.append(_word_ids(_glue(sv.w(lm_w), aff), 6))
            lm_num.append(row)
        self.lm_num_tbl = torch.tensor(lm_num, dtype=torch.long, device=device)  # [16, 6, 6]

        self.sz_tbl = torch.tensor(
            [_word_ids(sv.w(w), 5) for w in AXIS_LOOKUP["size"][0]],
            dtype=torch.long,
            device=device,
        )
        col_rows = [[PAD_TOK] * 5]
        for w in AXIS_LOOKUP["color"][0]:
            col_rows.append(_word_ids(sv.w(w), 5))
        self.col_tbl = torch.tensor(col_rows, dtype=torch.long, device=device)

        vb_full = []
        for vb_w in AXIS_LOOKUP["verb"][0]:
            r_ar = []
            for ai, ak in enumerate(ARITY_KEYS):
                r_vo = []
                for vo in (0, 1):
                    r_pl = []
                    for pl in (0, 1):
                        affs: List[str] = []
                        if ai != 0:
                            affs.append(GRAMMAR_MARKERS[ak][0])
                        if vo:
                            affs.append(GRAMMAR_MARKERS["PASS"][0])
                        if pl:
                            affs.append(GRAMMAR_MARKERS["NEG"][0])
                        r_pl.append(_word_ids(_glue(sv.w(vb_w), affs), 9))
                    r_vo.append(r_pl)
                r_ar.append(r_vo)
            vb_full.append(r_ar)
        self.vb_full_tbl = torch.tensor(vb_full, dtype=torch.long, device=device)  # [6,4,2,2,9]

        self.pos_tbl = torch.tensor(
            [_word_ids(sv.w(w), 5) for w in AXIS_LOOKUP["position"][0]],
            dtype=torch.long,
            device=device,
        )
        self.dst_tbl = torch.tensor(
            [_word_ids(sv.w(w), 5) for w in AXIS_LOOKUP["distance"][0]],
            dtype=torch.long,
            device=device,
        )
        self.see_neg_tok = torch.tensor(
            _word_ids(_glue(sv.w("see"), [GRAMMAR_MARKERS["NEG"][0]]), 5),
            dtype=torch.long,
            device=device,
        )
        self.go_q_tok = torch.tensor(
            _word_ids(_glue(sv.w("go"), [GRAMMAR_MARKERS["FUT"][0], GRAMMAR_MARKERS["Q"][0]]), 7),
            dtype=torch.long,
            device=device,
        )

    def encode_batch(
        self,
        has_sight: torch.Tensor,   # [B] bool
        lm: torch.Tensor,          # [B]
        num: torch.Tensor,         # [B]
        sz: torch.Tensor,          # [B]
        col: torch.Tensor,         # [B]
        vb: torch.Tensor,          # [B]
        ar: torch.Tensor,          # [B]
        voice: torch.Tensor,       # [B]
        pol: torch.Tensor,         # [B]
        pos: torch.Tensor,         # [B]
        dst: torch.Tensor,         # [B]
        q_pos: torch.Tensor,       # [B]
        q_dst: torch.Tensor,       # [B]
    ) -> torch.Tensor:
        B = has_sight.size(0)
        sp = torch.full((B, 1), SPACE_TOK, dtype=torch.long, device=self.device)
        z1 = torch.zeros((B, 1), dtype=torch.long, device=self.device)
        has_col = (col > 0).unsqueeze(-1)
        sp_col = torch.where(has_col, sp, z1)

        # Branch 1: Landmark sighting in Compact AlphaLang v2
        raw_sight = torch.cat(
            [
                self.lm_num_tbl[lm, num],
                sp,
                self.sz_tbl[sz],
                sp_col,
                self.col_tbl[col],
                sp,
                self.vb_full_tbl[vb, ar, voice, pol],
                sp,
                self.pos_tbl[pos],
                sp,
                self.dst_tbl[dst],
            ],
            dim=-1,
        )
        # Branch 2: Empty alley report ('eau keoukiune <pos> <dst>')
        raw_empty = torch.cat(
            [
                self.see_neg_tok.unsqueeze(0).expand(B, -1),
                sp,
                self.go_q_tok.unsqueeze(0).expand(B, -1),
                sp,
                self.pos_tbl[q_pos],
                sp,
                self.dst_tbl[q_dst],
            ],
            dim=-1,
        )

        # Stable left-pack: non-zero syllables + SPACE_TOK(1) move left; PAD_TOK(0) moves right
        def pack(raw: torch.Tensor) -> torch.Tensor:
            order = (raw == PAD_TOK).long().argsort(dim=-1, stable=True)
            packed = raw.gather(1, order)
            if packed.size(1) >= self.max_seq_len:
                return packed[:, : self.max_seq_len]
            pad_tail = torch.zeros(
                (B, self.max_seq_len - packed.size(1)), dtype=torch.long, device=self.device
            )
            return torch.cat([packed, pad_tail], dim=-1)

        return torch.where(has_sight.unsqueeze(-1), pack(raw_sight), pack(raw_empty))


def format_scout_report_3tier(
    sv: SyntaxVocab,
    has_sight: bool,
    attrs: List[int],  # [lm, num, sz, col, vb, ar, voice, pol]
    pos_i: int,
    dst_i: int,
    q_pos_i: int,
    q_dst_i: int,
) -> Tuple[str, str, str]:
    """Return (compact_v2, simplified_v1, english) for a single Scout radio message."""
    if not has_sight:
        qp = AXIS_LOOKUP["position"][0][q_pos_i]
        qd = AXIS_LOOKUP["distance"][0][q_dst_i]
        v2 = (
            f"{_glue(sv.w('see'), [GRAMMAR_MARKERS['NEG'][0]])} "
            f"{_glue(sv.w('go'), [GRAMMAR_MARKERS['FUT'][0], GRAMMAR_MARKERS['Q'][0]])} {sv.w(qp)} {sv.w(qd)}"
        )
        v1 = (
            f"{GRAMMAR_MARKERS['PRES'][0]} {GRAMMAR_MARKERS['NEG'][0]} {sv.w('see')}. "
            f"{GRAMMAR_MARKERS['Q'][0]} {GRAMMAR_MARKERS['FUT'][0]} {sv.w('go')} {sv.w(qp)} {sv.w(qd)}"
        )
        en = f"I see nothing here. Go {qp} ({qd}) to explore?"
        return v2, v1, en

    lm_i, num_i, sz_i, col_i, vb_i, ar_i, vo_i, pl_i = attrs
    lm_en = AXIS_LOOKUP["landmark"][0][lm_i]
    nm_k = NUMBER_KEYS[num_i]
    sz_en = AXIS_LOOKUP["size"][0][sz_i]
    col_en = AXIS_LOOKUP["color"][0][col_i - 1] if col_i > 0 else ""
    vb_en = AXIS_LOOKUP["verb"][0][vb_i]
    ar_k = ARITY_KEYS[ar_i]
    ps_en = AXIS_LOOKUP["position"][0][pos_i]
    ds_en = AXIS_LOOKUP["distance"][0][dst_i]

    n_aff = [GRAMMAR_MARKERS[nm_k][0]] if num_i != 0 else []
    v_aff: List[str] = []
    if ar_i != 0:
        v_aff.append(GRAMMAR_MARKERS[ar_k][0])
    if vo_i:
        v_aff.append(GRAMMAR_MARKERS["PASS"][0])
    if pl_i:
        v_aff.append(GRAMMAR_MARKERS["NEG"][0])

    v2_parts = [_glue(sv.w(lm_en), n_aff), sv.w(sz_en)]
    v1_parts = [sv.w(lm_en), GRAMMAR_MARKERS[nm_k][0], sv.w(sz_en)]
    if col_en:
        v2_parts.append(sv.w(col_en))
        v1_parts.append(sv.w(col_en))
    v2_parts.extend([_glue(sv.w(vb_en), v_aff), sv.w(ps_en), sv.w(ds_en)])
    v1_parts.extend([sv.w("which"), GRAMMAR_MARKERS[ar_k][0]])
    if vo_i:
        v1_parts.append(GRAMMAR_MARKERS["PASS"][0])
    if pl_i:
        v1_parts.append(GRAMMAR_MARKERS["NEG"][0])
    v1_parts.extend([sv.w(vb_en), sv.w(ps_en), sv.w(ds_en)])

    col_s = f"{col_en} " if col_en else ""
    neg_s = "does NOT " if pl_i else ""
    pass_s = "be " if vo_i else ""
    en = f"I see a {sz_en} {col_s}{lm_en} that {neg_s}{pass_s}{vb_en} {ps_en}, {ds_en}."
    return " ".join(v2_parts), " ".join(v1_parts), en


class AlleyCompactListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: AlleyPPOConfig):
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
            {n: nn.Linear(cfg.d_model, d) for n, d in ALLEY_HEAD_SPECS}
        )
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len + 1, dtype=torch.long))

    def forward(self, syl_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = syl_ids.size(0)
        cls = self.cls_tok.expand(B, -1, -1)
        x = torch.cat([cls, self.syl_emb(syl_ids)], dim=1) + self.pos_emb(self.pos_ids).unsqueeze(0)
        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=syl_ids.device)
        pad_mask = torch.cat([cls_mask, syl_ids == PAD_TOK], dim=1)
        feat = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))[:, 0, :]
        return {n: head(feat) for n, head in self.heads.items()}

    @torch.no_grad()
    def decode_flat_probs(self, syl_ids: torch.Tensor) -> torch.Tensor:
        out = self.forward(syl_ids)
        return torch.cat([F.softmax(out[n], dim=-1) for n in ALLEY_HEAD_NAMES], dim=-1)


def _sample_reports(
    tables: ScoutReportTables, n: int, device: torch.device
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    has_sight = torch.rand((n,), device=device) < 0.72
    lm = torch.randint(0, NUM_LM, (n,), device=device)
    num = torch.randint(0, NUM_NUM, (n,), device=device)
    sz = torch.randint(0, NUM_SZ, (n,), device=device)
    col = torch.where(
        torch.rand((n,), device=device) < 0.20,
        torch.zeros((n,), dtype=torch.long, device=device),
        torch.randint(1, NUM_COL, (n,), device=device),
    )
    vb = torch.randint(0, NUM_VB, (n,), device=device)
    ar = torch.randint(0, NUM_AR, (n,), device=device)
    vo = torch.randint(0, 2, (n,), device=device)
    pol = torch.randint(0, 2, (n,), device=device)
    pos = torch.randint(0, NUM_POS, (n,), device=device)
    dst = torch.randint(0, NUM_DST, (n,), device=device)
    q_pos = torch.randint(0, NUM_POS, (n,), device=device)
    q_dst = torch.randint(0, NUM_DST, (n,), device=device)

    x = tables.encode_batch(has_sight, lm, num, sz, col, vb, ar, vo, pol, pos, dst, q_pos, q_dst)
    y = {
        "has_sight": has_sight.long(),
        "landmark": lm,
        "size": sz,
        "color": col,
        "verb": vb,
        "polarity": pol,
        "position": pos,
    }
    return x, y


@torch.no_grad()
def evaluate_alley_listener(
    model: AlleyCompactListener, x_ev: torch.Tensor, y_ev: Dict[str, torch.Tensor]
) -> Dict[str, float]:
    model.eval()
    bs = 512
    preds: Dict[str, List[int]] = {k: [] for k in ALLEY_HEAD_NAMES}
    for s in range(0, x_ev.size(0), bs):
        out = model(x_ev[s : s + bs])
        for k in ALLEY_HEAD_NAMES:
            preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())

    y_cpu = {k: y_ev[k].cpu().tolist() for k in ALLEY_HEAD_NAMES}
    n = x_ev.size(0)
    sight_idx = [i for i in range(n) if y_cpu["has_sight"][i] == 1]
    exact = sum(
        1
        for i in sight_idx
        if all(preds[k][i] == y_cpu[k][i] for k in ALLEY_HEAD_NAMES)
    ) / max(1, len(sight_idx))
    has_acc = sum(1 for a, b in zip(y_cpu["has_sight"], preds["has_sight"]) if a == b) / max(1, n)
    lm_mcc = compute_mcc(
        [y_cpu["landmark"][i] for i in sight_idx],
        [preds["landmark"][i] for i in sight_idx],
        NUM_LM,
    )
    pol_f1 = compute_macro_f1(
        [y_cpu["polarity"][i] for i in sight_idx],
        [preds["polarity"][i] for i in sight_idx],
        2,
    )
    return {"exact7": exact, "has_acc": has_acc, "lm_mcc": lm_mcc, "pol_f1": pol_f1}


def get_or_train_alley_listener(
    tables: ScoutReportTables, cfg: AlleyPPOConfig, device: torch.device
) -> AlleyCompactListener:
    if os.path.exists(cfg.listener_ckpt_path):
        model = AlleyCompactListener(cfg).to(device)
        model.load_state_dict(
            torch.load(cfg.listener_ckpt_path, map_location=device, weights_only=True)
        )
        x_ev, y_ev = _sample_reports(tables, cfg.eval_reports, device)
        st = evaluate_alley_listener(model, x_ev, y_ev)
        if st["exact7"] >= 0.90:
            print(
                f"\nReused cached AlleyCompactListener '{cfg.listener_ckpt_path}': "
                f"Exact7={st['exact7']*100:.1f}% | HasSight={st['has_acc']*100:.1f}% | "
                f"LmMCC={st['lm_mcc']:.3f} | PolF1={st['pol_f1']:.3f}"
            )
            return model
        print(
            f"\n[WARN] Cached AlleyCompactListener '{cfg.listener_ckpt_path}' is stale "
            f"(Exact7={st['exact7']*100:.1f}%, PolF1={st['pol_f1']:.3f}) — retraining Stage 1..."
        )

    print(
        f"\nStage 1: AlleyCompactListener ({cfg.train_reports:,} Compact v2 radio reports, "
        f"7 heads, max_len={cfg.max_seq_len})"
    )
    x_tr, y_tr = _sample_reports(tables, cfg.train_reports, device)
    x_ev, y_ev = _sample_reports(tables, cfg.eval_reports, device)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(f"Observed max report syllable+space length: {max_obs}/{cfg.max_seq_len}")

    model = AlleyCompactListener(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.listener_lr)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = x_tr.size(0)
    t0 = time.time()

    print(f"{'Epoch':<7} | {'Exact7':<7} | {'Sight':<6} | {'LmMCC':<6} | {'PolF1':<6} | {'Time'}")
    print("-" * 52)
    for ep in range(1, cfg.listener_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, cfg.listener_bs):
            mb = perm[s : s + cfg.listener_bs]
            bx = x_tr[mb]
            hm = y_tr["has_sight"][mb].float()
            hd = hm.sum().clamp(min=1.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx)
                losses = [F.cross_entropy(out["has_sight"], y_tr["has_sight"][mb])]
                for k in ALLEY_HEAD_NAMES:
                    if k == "has_sight":
                        continue
                    ce = F.cross_entropy(out[k], y_tr[k][mb], reduction="none")
                    losses.append((ce * hm).sum() / hd)
                loss = torch.stack(losses).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % 2 == 0 or ep == cfg.listener_epochs:
            st = evaluate_alley_listener(model, x_ev, y_ev)
            print(
                f"{f'{ep}/{cfg.listener_epochs}':<7} | {st['exact7']*100:5.1f}%  | "
                f"{st['has_acc']*100:5.1f}% | {st['lm_mcc']:6.3f} | "
                f"{st['pol_f1']:6.3f} | {time.time()-t0:4.1f}s"
            )

    parent = os.path.dirname(cfg.listener_ckpt_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(model.state_dict(), cfg.listener_ckpt_path)
    print(f"Cached AlleyCompactListener to '{cfg.listener_ckpt_path}'")
    return model