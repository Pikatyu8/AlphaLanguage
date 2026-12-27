import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import CoinageConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.grammar import (
    GRAMMAR_MARKERS,
    PAD_TOK,
    SPACE_TOK,
    SYL_TO_ID,
    parse_syllables,
)
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP
from src.v15_recursive_syntax.syntax_gen import CLAUSE_SEP_TOK, REC_VOCAB_SIZE, SyntaxVocab
from src.v15_recursive_syntax.syntax_net import PointerHead
from src.v16_compact_lang.compact_codec import _glue
from src.v18_word_coinage.neologism_store import make_minimal_pair_triple

NUM_DEFS = 3
DEF_POS_WORDS = ["ahead", "behind", "left", "right"]
CMD_TYPES = ["GO_IMP", "SEE_PAST", "Q_LOC"]

OBJ_HEAD_SPECS: List[Tuple[str, int]] = [
    ("size", len(AXIS_LOOKUP["size"][0])),
    ("color", len(AXIS_LOOKUP["color"][0]) + 1),  # 0=<none>
    ("verb", len(AXIS_LOOKUP["verb"][0])),
    ("polarity", 2),
    ("position", len(DEF_POS_WORDS)),
    ("distance", len(AXIS_LOOKUP["distance"][0])),
]
CMD_HEAD_SPECS: List[Tuple[str, int]] = [
    ("cmd_type", len(CMD_TYPES)),
    ("cmd_pol", 2),
]
ALL_HEAD_DIMS: Dict[str, int] = {
    "ptr_idx": NUM_DEFS,
    **dict(OBJ_HEAD_SPECS),
    **dict(CMD_HEAD_SPECS),
}


@dataclass
class NeoDef:
    word: str
    size: int
    color: int      # 0=<none>
    verb: int
    polarity: int
    position: int   # 0..3 (ahead/behind/left/right)
    distance: int   # 0..3 (here/near/far/remote)


@dataclass
class CoinageDoc:
    defs: List[NeoDef]
    ref_idx: int
    cmd_type: int   # 0=GO_IMP, 1=SEE_PAST, 2=Q_LOC
    cmd_pol: int    # 0=AFF, 1=NEG (0 for Q_LOC)


def format_def_3tier(sv: SyntaxVocab, nd: NeoDef) -> Tuple[List[str], List[str], str]:
    sz_en = AXIS_LOOKUP["size"][0][nd.size]
    col_en = AXIS_LOOKUP["color"][0][nd.color - 1] if nd.color > 0 else ""
    vb_en = AXIS_LOOKUP["verb"][0][nd.verb]
    ps_en = DEF_POS_WORDS[nd.position]
    ds_en = AXIS_LOOKUP["distance"][0][nd.distance]

    v2: List[str] = [nd.word, sv.w(sz_en)]
    v1: List[str] = [nd.word, sv.w("be"), sv.w("new"), sv.w(sz_en)]
    if col_en:
        v2.append(sv.w(col_en))
        v1.append(sv.w(col_en))
    v2.extend([_glue(sv.w(vb_en), ["u"] if nd.polarity else []), sv.w(ps_en), sv.w(ds_en)])
    v1.append(sv.w("which"))
    if nd.polarity:
        v1.append(GRAMMAR_MARKERS["NEG"][0])
    v1.extend([sv.w(vb_en), sv.w(ps_en), sv.w(ds_en)])

    col_s = f"{col_en} " if col_en else ""
    neg_s = "does NOT " if nd.polarity else ""
    en = f"'{nd.word}' = new {sz_en} {col_s}object that {neg_s}{vb_en} {ps_en}, {ds_en}."
    return v2, v1, en


def format_ref_3tier(sv: SyntaxVocab, doc: CoinageDoc) -> Tuple[List[str], List[str], str]:
    wq = doc.defs[doc.ref_idx].word
    if doc.cmd_type == 0:
        aff = [GRAMMAR_MARKERS["IMP"][0]] + ([GRAMMAR_MARKERS["NEG"][0]] if doc.cmd_pol else [])
        v2 = [wq, _glue(sv.w("go"), aff)]
        v1 = [GRAMMAR_MARKERS["IMP"][0]] + ([GRAMMAR_MARKERS["NEG"][0]] if doc.cmd_pol else []) + [sv.w("go"), sv.w("to"), wq]
        en = f"{'Do NOT go' if doc.cmd_pol else 'Go'} to '{wq}'!"
    elif doc.cmd_type == 1:
        aff = [GRAMMAR_MARKERS["PAST"][0]] + ([GRAMMAR_MARKERS["NEG"][0]] if doc.cmd_pol else [])
        v2 = [wq, _glue(sv.w("see"), aff)]
        v1 = [GRAMMAR_MARKERS["PAST"][0]] + ([GRAMMAR_MARKERS["NEG"][0]] if doc.cmd_pol else []) + [sv.w("see"), wq]
        en = f"I {'did NOT see' if doc.cmd_pol else 'saw'} '{wq}' earlier."
    else:
        v2 = [_glue(wq, [GRAMMAR_MARKERS["Q"][0]]), sv.w("where")]
        v1 = [GRAMMAR_MARKERS["Q"][0], wq, sv.w("be"), sv.w("where")]
        en = f"Where is '{wq}'?"
    return v2, v1, en


def sample_coinage_doc(
    pool: List[str],
    pool_set: Set[str],
    minimal_pair: bool = False,
    custom_words: List[str] | None = None,
) -> CoinageDoc:
    if custom_words is not None:
        words = custom_words[:NUM_DEFS]
    elif minimal_pair:
        words = make_minimal_pair_triple(pool, pool_set)
    else:
        words = random.sample(pool, NUM_DEFS)

    defs: List[NeoDef] = []
    for w in words:
        col = 0 if random.random() < 0.20 else random.randint(1, len(AXIS_LOOKUP["color"][0]))
        defs.append(
            NeoDef(
                word=w,
                size=random.randrange(len(AXIS_LOOKUP["size"][0])),
                color=col,
                verb=random.randrange(len(AXIS_LOOKUP["verb"][0])),
                polarity=random.randrange(2),
                position=random.randrange(len(DEF_POS_WORDS)),
                distance=random.randrange(len(AXIS_LOOKUP["distance"][0])),
            )
        )
    cmd_type = random.randrange(len(CMD_TYPES))
    cmd_pol = 0 if cmd_type == 2 else random.randrange(2)
    return CoinageDoc(defs=defs, ref_idx=random.randrange(NUM_DEFS), cmd_type=cmd_type, cmd_pol=cmd_pol)


def encode_coinage_doc(
    sv: SyntaxVocab, doc: CoinageDoc, max_seq_len: int
) -> Tuple[List[int], List[int]]:
    clauses: List[List[str]] = [format_def_3tier(sv, nd)[0] for nd in doc.defs]
    clauses.append(format_ref_3tier(sv, doc)[0])

    ids: List[int] = []
    sep_pos: List[int] = []
    for words in clauses:
        sep_pos.append(len(ids))
        ids.append(CLAUSE_SEP_TOK)
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(SPACE_TOK)
            for syl in parse_syllables(w):
                ids.append(SYL_TO_ID[syl])
    if len(ids) > max_seq_len:
        raise ValueError(f"Coinage doc length {len(ids)} exceeds max_seq_len={max_seq_len}.")
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))
    return ids, sep_pos


def pack_coinage_docs(
    sv: SyntaxVocab, docs: List[CoinageDoc], max_seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    seqs: List[List[int]] = []
    seps: List[List[int]] = []
    labels: Dict[str, List[int]] = {k: [] for k in ALL_HEAD_DIMS}

    for doc in docs:
        ids, sp = encode_coinage_doc(sv, doc, max_seq_len)
        seqs.append(ids)
        seps.append(sp)
        ref = doc.defs[doc.ref_idx]
        labels["ptr_idx"].append(doc.ref_idx)
        labels["size"].append(ref.size)
        labels["color"].append(ref.color)
        labels["verb"].append(ref.verb)
        labels["polarity"].append(ref.polarity)
        labels["position"].append(ref.position)
        labels["distance"].append(ref.distance)
        labels["cmd_type"].append(doc.cmd_type)
        labels["cmd_pol"].append(doc.cmd_pol)

    return (
        torch.tensor(seqs, dtype=torch.long),
        torch.tensor(seps, dtype=torch.long),
        {k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()},
    )


def generate_coinage_dataset(
    sv: SyntaxVocab,
    pool: List[str],
    n: int,
    max_seq_len: int,
    minimal_pair_prob: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    pool_set = set(pool)
    docs = [
        sample_coinage_doc(pool, pool_set, minimal_pair=(random.random() < minimal_pair_prob))
        for _ in range(n)
    ]
    return pack_coinage_docs(sv, docs, max_seq_len)


def extract_first_root_spans(
    tok_ids: torch.Tensor, sep_pos: torch.Tensor, max_root: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract first root word syllables from raw token IDs (stops at SPACE, PAD, or grammar 'u')."""
    B, L = tok_ids.shape
    offs = torch.arange(1, max_root + 1, device=tok_ids.device).view(1, 1, max_root)
    pos = (sep_pos.unsqueeze(-1) + offs).clamp(max=L - 1)
    toks = tok_ids.gather(1, pos.view(B, -1)).view(B, NUM_DEFS + 1, max_root)
    u_id = SYL_TO_ID["u"]
    is_stop = (toks == PAD_TOK) | (toks == SPACE_TOK) | (toks == u_id)
    valid = is_stop.long().cumsum(dim=-1) == 0
    return torch.where(valid, toks, torch.zeros_like(toks)), valid


class FastMapListener(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: CoinageConfig):
        super().__init__()
        self.cfg = cfg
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

        # Differentiable syllable-level induction head + PointerHead refinement for unseen neologisms
        self.syl_match_emb = nn.Embedding(REC_VOCAB_SIZE, 64, padding_idx=PAD_TOK)
        self.match_temp = nn.Parameter(torch.tensor(8.0))
        self.len_pen = nn.Parameter(torch.tensor(2.0))
        self.ptr_head = PointerHead(cfg.d_model)
        self.obj_heads = nn.ModuleDict({k: nn.Linear(cfg.d_model, d) for k, d in OBJ_HEAD_SPECS})
        self.cmd_heads = nn.ModuleDict({k: nn.Linear(cfg.d_model, d) for k, d in CMD_HEAD_SPECS})
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len, dtype=torch.long))

    def forward(self, tok_ids: torch.Tensor, sep_pos: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = tok_ids.size(0)
        x = self.tok_emb(tok_ids) + self.pos_emb(self.pos_ids).unsqueeze(0)
        pad_mask = tok_ids == PAD_TOK
        enc = self.norm(self.encoder(x, src_key_padding_mask=pad_mask))

        b_idx = torch.arange(B, device=tok_ids.device).unsqueeze(1)
        h_anc = enc[b_idx, sep_pos]  # [B, 4, d_model]
        h_defs = h_anc[:, :NUM_DEFS, :]
        h_ref = h_anc[:, NUM_DEFS, :]

        root_toks, root_mask = extract_first_root_spans(tok_ids, sep_pos, max_root=4)
        e_defs = F.normalize(self.syl_match_emb(root_toks[:, :NUM_DEFS]).float(), dim=-1, eps=1e-6)
        e_ref = F.normalize(self.syl_match_emb(root_toks[:, NUM_DEFS]).float(), dim=-1, eps=1e-6)
        m_defs = root_mask[:, :NUM_DEFS]
        m_ref = root_mask[:, NUM_DEFS : NUM_DEFS + 1]
        both_v = (m_defs & m_ref).float()
        diff_len = (m_defs ^ m_ref).float().sum(dim=-1)
        sim = ((e_defs * e_ref.unsqueeze(1)).sum(dim=-1) * both_v).sum(dim=-1)
        ptr_match_lg = self.match_temp.float().clamp(1.0, 25.0) * (
            sim - self.len_pen.float().clamp(0.5, 5.0) * diff_len
        )
        ptr_lg = ptr_match_lg + 0.25 * self.ptr_head(h_ref, h_defs, node_mask=None)
        ptr_w = F.softmax(ptr_lg, dim=-1).to(h_defs.dtype)
        h_att = torch.bmm(ptr_w.unsqueeze(1), h_defs).squeeze(1)

        out: Dict[str, torch.Tensor] = {"ptr_idx": ptr_lg}
        for k, head in self.obj_heads.items():
            out[k] = head(h_att)
        for k, head in self.cmd_heads.items():
            out[k] = head(h_ref)
        return out


@torch.no_grad()
def evaluate_fastmap(
    model: FastMapListener,
    x_ev: torch.Tensor,
    sep_ev: torch.Tensor,
    y_ev: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    bs = 256
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    preds: Dict[str, List[int]] = {k: [] for k in ALL_HEAD_DIMS}

    for s in range(0, x_ev.size(0), bs):
        bx = x_ev[s : s + bs].to(device)
        bs_p = sep_ev[s : s + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bx, bs_p)
        for k in ALL_HEAD_DIMS:
            preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())

    n = x_ev.size(0)
    y_cpu = {k: y_ev[k].tolist() for k in ALL_HEAD_DIMS}
    ptr_acc = sum(1 for a, b in zip(y_cpu["ptr_idx"], preds["ptr_idx"]) if a == b) / max(1, n)
    all_ok = sum(
        1 for i in range(n) if all(preds[k][i] == y_cpu[k][i] for k in ALL_HEAD_DIMS)
    ) / max(1, n)
    ptr_mcc = compute_mcc(y_cpu["ptr_idx"], preds["ptr_idx"], NUM_DEFS)
    mean_f1 = sum(
        compute_macro_f1(y_cpu[k], preds[k], ALL_HEAD_DIMS[k]) for k in ALL_HEAD_DIMS
    ) / len(ALL_HEAD_DIMS)
    return {"exact9": all_ok, "ptr_acc": ptr_acc, "ptr_mcc": ptr_mcc, "mean_f1": mean_f1}


@torch.no_grad()
def evaluate_def_swap(
    model: FastMapListener,
    sv: SyntaxVocab,
    unseen_pool: List[str],
    cfg: CoinageConfig,
    device: torch.device,
    num_docs: int = 250,
) -> float:
    model.eval()
    pset = set(unseen_pool)
    orig = [sample_coinage_doc(unseen_pool, pset, minimal_pair=True) for _ in range(num_docs)]
    swapped = []
    for d in orig:
        ds = [d.defs[1], d.defs[0], d.defs[2]]
        r_new = 1 if d.ref_idx == 0 else (0 if d.ref_idx == 1 else 2)
        swapped.append(CoinageDoc(defs=ds, ref_idx=r_new, cmd_type=d.cmd_type, cmd_pol=d.cmd_pol))

    xo, so, yo = pack_coinage_docs(sv, orig, cfg.max_seq_len)
    xs, ss, ys = pack_coinage_docs(sv, swapped, cfg.max_seq_len)
    po = model(xo.to(device), so.to(device))["ptr_idx"].argmax(dim=-1).cpu().tolist()
    ps = model(xs.to(device), ss.to(device))["ptr_idx"].argmax(dim=-1).cpu().tolist()
    hits = sum(
        1
        for i in range(num_docs)
        if po[i] == int(yo["ptr_idx"][i].item()) and ps[i] == int(ys["ptr_idx"][i].item())
    )
    return hits / max(1, num_docs)


def train_fastmap_listener(
    sv: SyntaxVocab,
    train_pool: List[str],
    unseen_pool: List[str],
    cfg: CoinageConfig,
    device: torch.device,
) -> FastMapListener:
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} UNSEEN-word eval dialogues "
        f"(train_pool={len(train_pool):,}, held-out unseen_pool={len(unseen_pool):,})..."
    )
    x_tr, s_tr, y_tr = generate_coinage_dataset(sv, train_pool, cfg.train_docs, cfg.max_seq_len, minimal_pair_prob=0.35)
    x_ev, s_ev, y_ev = generate_coinage_dataset(sv, unseen_pool, cfg.eval_docs, cfg.max_seq_len, minimal_pair_prob=0.0)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(f"Observed max dialogue syllable+space length: {max_obs}/{cfg.max_seq_len}")

    model = FastMapListener(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = x_tr.size(0)
    t0 = time.time()

    print(f"\nTraining 4-layer Pre-LN FastMapListener on {device} (bf16={use_bf16})\n")
    print(f"{'Epoch':<7} | {'Unseen9':<8} | {'PtrAcc':<7} | {'PtrMCC':<7} | {'MeanF1':<7} | {'Time'}")
    print("-" * 56)

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, cfg.batch_size):
            mb = perm[s : s + cfg.batch_size]
            bx = x_tr[mb].to(device)
            bs_p = s_tr[mb].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx, bs_p)
                losses = [
                    (2.0 if k == "ptr_idx" else 1.0) * F.cross_entropy(out[k].float() if k == "ptr_idx" else out[k], y_tr[k][mb].to(device))
                    for k in ALL_HEAD_DIMS
                ]
                loss = torch.stack(losses).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        if ep % 2 == 0 or ep == cfg.epochs:
            st = evaluate_fastmap(model, x_ev, s_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | {st['exact9']*100:6.1f}%  | "
                f"{st['ptr_acc']*100:6.1f}% | {st['ptr_mcc']:7.3f} | "
                f"{st['mean_f1']:7.3f} | {time.time()-t0:4.1f}s"
            )

    parent = os.path.dirname(cfg.ckpt_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": "coinage", "model": model.state_dict()}, cfg.ckpt_path)
    print(f"Saved model binary to '{cfg.ckpt_path}'")
    return model