from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

from src.v9_lexicon2k.grammar import (
    GRAMMAR_MARKERS,
    PAD_TOK,
    SPACE_TOK,
    SYL_TO_ID,
    parse_syllables,
)
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP, MOOD_KEYS
from src.v15_recursive_syntax.syntax_gen import (
    A_HEAD_SPECS,
    CLAUSE_SEP_TOK,
    ENV_HEAD_SPECS,
    MAX_DEPTH,
    MIN_DEPTH,
    NODE_HEAD_SPECS,
    Q_HEAD_SPECS,
    S2_HEAD_SPECS,
    S3_HEAD_SPECS,
    RecDoc,
    SyntaxVocab,
    render_rec_doc,
    sample_rec_doc,
)
from src.v16_compact_lang.compact_codec import (
    compress_doc,
    split_root_affixes,
    translate_compact_to_simplified,
)

_SENTINELS: Set[str] = {
    GRAMMAR_MARKERS["NEG"][0],   # "u"
    GRAMMAR_MARKERS["Q"][0],     # "une"
    GRAMMAR_MARKERS["IMP"][0],   # "uni"
}
_VOWELS: Set[str] = {"a", "e", "i", "o", "u"}


def _ends_vv(word: str) -> bool:
    return len(word) >= 2 and word[-1] in _VOWELS and word[-2] in _VOWELS


def _has_3vowels(word: str) -> bool:
    run = 0
    for ch in word:
        if ch in _VOWELS:
            run += 1
            if run >= 3:
                return True
        else:
            run = 0
    return False


def _frame_and_split_words(words: List[str]) -> List[str]:
    # 1. Pre-pose standalone 'u' before any negated Compact v2 word.
    # 2. Break >=3-vowel agglutination seams: split root + u-affixes when root ends in >=2 vowels.
    neg_m = GRAMMAR_MARKERS["NEG"][0]
    out: List[str] = []
    for w in words:
        root, affs = split_root_affixes(w)
        if neg_m in affs:
            out.append(neg_m)
        if affs and _ends_vv(root):
            out.append(root)
            out.append("".join(affs))
        else:
            out.append(w)
    return out


def _unframe_and_reglue(words: List[str]) -> List[str]:
    # Exact lossless inverse of _frame_and_split_words
    neg_m = GRAMMAR_MARKERS["NEG"][0]
    out: List[str] = []
    framed = False
    await_neg_suffix = False
    for w in words:
        if w == neg_m:
            if await_neg_suffix:
                out[-1] = out[-1] + neg_m
                await_neg_suffix = False
            else:
                framed = True
        elif w.startswith(neg_m):
            # Split multi-char u-affix blob (e.g. 'uni', 'uniu', 'ukiune') glues back onto VV-root
            out[-1] = out[-1] + w
            framed = False
            await_neg_suffix = False
        else:
            out.append(w)
            await_neg_suffix = framed and _ends_vv(w)
            framed = False
    return out


def render_radio_doc(sv: SyntaxVocab, doc: RecDoc) -> List[List[str]]:
    """Render RecDoc in Compact-R (noise-robust radio dialect of Compact AlphaLang v2).

    Rules (built strictly on top of Compact v2 SOV / agglutinative / zero-marked clauses):
    - Negated Compact v2 words are double-marked: standalone 'u' before the word + native trailing 'u'.
    - Non-DECL mood echoes at end of S1 ('une' / 'uni'); 'une' echoes at end of Q.
    - S3 appends a compact aviation readback: '<tgt> [u] <go-IMP[-NOT]>'.
    """
    v2_clauses, _ = compress_doc(sv, doc)
    s1_v2, s2_v2, s3_v2, q_v2, a_v2 = v2_clauses
    neg_m = GRAMMAR_MARKERS["NEG"][0]
    q_m = GRAMMAR_MARKERS["Q"][0]

    # S1: frame negated verbs + split VV+u seams + echo non-DECL mood at clause end
    s1_r = _frame_and_split_words(s1_v2)
    if doc.mood != 0:
        s1_r.append(GRAMMAR_MARKERS[MOOD_KEYS[doc.mood]][0])

    # S2: frame negated cause verb / 'change' + split VV+u seams
    s2_r = _frame_and_split_words(s2_v2)

    # S3: frame negated cond_adj / 'go' + split VV+u seams + compact action readback
    s3_r = _frame_and_split_words(s3_v2)
    s3_r.extend(_frame_and_split_words([s3_v2[3], s3_v2[4]]))

    # S4 Q: split VV+u seams + echo 'une' at end; S4 A: frame negated verb + split VV+u seams
    q_r = _frame_and_split_words(q_v2) + [q_m]
    a_r = _frame_and_split_words(a_v2)
    return [s1_r, s2_r, s3_r, q_r, a_r]


def strip_radio_to_compact(radio_clauses: List[List[str]]) -> List[List[str]]:
    """Losslessly convert Compact-R back into exact Compact AlphaLang v2."""
    q_m = GRAMMAR_MARKERS["Q"][0]
    imp_m = GRAMMAR_MARKERS["IMP"][0]
    r1, r2, r3, rq, ra = radio_clauses

    r1_core = r1[:-1] if r1 and r1[-1] in (q_m, imp_m) else r1
    rq_core = rq[:-1] if rq and rq[-1] == q_m else rq

    s1_out = _unframe_and_reglue(r1_core)
    s2_out = _unframe_and_reglue(r2)
    s3_out = _unframe_and_reglue(r3)[:7]
    q_out = _unframe_and_reglue(rq_core)
    a_out = _unframe_and_reglue(ra)
    return [s1_out, s2_out, s3_out, q_out, a_out]


def strip_radio_to_v1(sv: SyntaxVocab, radio_clauses: List[List[str]]) -> List[List[str]]:
    """Losslessly convert Compact-R -> Compact v2 -> Simplified AlphaLang v1."""
    c2 = strip_radio_to_compact(radio_clauses)
    _, v1_al, _ = translate_compact_to_simplified(sv, c2)
    return v1_al


def encode_radio_doc(
    sv: SyntaxVocab, doc: RecDoc, max_seq_len: int
) -> Tuple[List[int], List[int], List[bool], int]:
    clauses = render_radio_doc(sv, doc)
    lm_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    ids: List[int] = []
    sep_pos: List[int] = []
    node_pos: List[int] = []
    word_count = sum(len(c) for c in clauses)

    for ci, words in enumerate(clauses):
        sep_pos.append(len(ids))
        ids.append(CLAUSE_SEP_TOK)
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(SPACE_TOK)
            if ci == 0 and w not in _SENTINELS:
                root, _ = split_root_affixes(w)
                if root in lm_set:
                    node_pos.append(len(ids))
            for syl in parse_syllables(w):
                ids.append(SYL_TO_ID[syl])

    if len(node_pos) != doc.depth:
        raise RuntimeError(
            f"Expected {doc.depth} landmark roots in Compact-R S1, got {len(node_pos)}."
        )
    if len(ids) > max_seq_len:
        raise ValueError(
            f"Compact-R doc length {len(ids)} ({word_count} words) exceeds max_seq_len={max_seq_len}."
        )
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))

    node_anchors = node_pos + [0] * (MAX_DEPTH - doc.depth)
    node_mask = [k < doc.depth for k in range(MAX_DEPTH)]
    anchors = [sep_pos[0], *node_anchors, sep_pos[1], sep_pos[2], sep_pos[3], sep_pos[4]]
    return ids, anchors, node_mask, word_count


def pack_radio_docs(
    sv: SyntaxVocab, docs: List[RecDoc], max_seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[int]]:
    seqs: List[List[int]] = []
    ancs: List[List[int]] = []
    masks: List[List[bool]] = []
    wcs: List[int] = []

    env_l: Dict[str, List[int]] = {k: [] for k, _ in ENV_HEAD_SPECS}
    node_l: Dict[str, List[List[int]]] = {k: [] for k, _ in NODE_HEAD_SPECS}
    s2_l: Dict[str, List[int]] = {k: [] for k, _ in S2_HEAD_SPECS}
    s3_l: Dict[str, List[int]] = {k: [] for k, _ in S3_HEAD_SPECS}
    q_l: Dict[str, List[int]] = {k: [] for k, _ in Q_HEAD_SPECS}
    a_l: Dict[str, List[int]] = {k: [] for k, _ in A_HEAD_SPECS}

    for doc in docs:
        ids, anc, nmask, wc = encode_radio_doc(sv, doc, max_seq_len)
        seqs.append(ids)
        ancs.append(anc)
        masks.append(nmask)
        wcs.append(wc)

        env_l["depth"].append(doc.depth - MIN_DEPTH)
        env_l["mood"].append(doc.mood)
        env_l["tense"].append(doc.tense)
        env_l["time"].append(doc.time)
        env_l["weather"].append(doc.weather)
        env_l["temperature"].append(doc.temperature)
        env_l["light"].append(doc.light)
        for k, _ in NODE_HEAD_SPECS:
            node_l[k].append([getattr(doc.nodes[ni], k) if ni < doc.depth else 0 for ni in range(MAX_DEPTH)])
        for k, _ in S2_HEAD_SPECS:
            s2_l[k].append(getattr(doc, k))
        for k, _ in S3_HEAD_SPECS:
            s3_l[k].append(getattr(doc, k))
        for k, _ in Q_HEAD_SPECS:
            q_l[k].append(getattr(doc, k))
        for k, _ in A_HEAD_SPECS:
            a_l[k].append(getattr(doc, k))

    y: Dict[str, torch.Tensor] = {}
    for k, v in env_l.items():
        y[f"env_{k}"] = torch.tensor(v, dtype=torch.long)
    for k, v in node_l.items():
        y[f"node_{k}"] = torch.tensor(v, dtype=torch.long)
    for k, v in s2_l.items():
        y[f"s2_{k}"] = torch.tensor(v, dtype=torch.long)
    for k, v in s3_l.items():
        y[f"s3_{k}"] = torch.tensor(v, dtype=torch.long)
    for k, v in q_l.items():
        y[f"q_{k}"] = torch.tensor(v, dtype=torch.long)
    for k, v in a_l.items():
        y[f"a_{k}"] = torch.tensor(v, dtype=torch.long)

    return (
        torch.tensor(seqs, dtype=torch.long),
        torch.tensor(ancs, dtype=torch.long),
        torch.tensor(masks, dtype=torch.bool),
        y,
        wcs,
    )


def generate_radio_dataset(
    sv: SyntaxVocab, n: int, max_seq_len: int, fixed_depth: int | None = None
):
    docs = [sample_rec_doc(depth=fixed_depth) for _ in range(n)]
    x, anc, nm, y, wc = pack_radio_docs(sv, docs, max_seq_len)
    return x, anc, nm, y, wc, docs


def _compact_keep(
    toks: torch.Tensor, ancs: torch.Tensor, keep: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    order = (~keep).long().argsort(dim=1, stable=True)
    out_toks = toks.gather(1, order)
    out_toks = torch.where(keep.gather(1, order), out_toks, torch.zeros_like(out_toks))
    prefix_before = keep.long().cumsum(dim=1) - keep.long()
    max_idx = (keep.long().sum(dim=1, keepdim=True) - 1).clamp(min=0)
    out_ancs = torch.minimum(prefix_before.gather(1, ancs), max_idx)
    return out_toks, out_ancs


def apply_real_deletion(
    tok_ids: torch.Tensor,
    anchor_pos: torch.Tensor,
    drop_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Delete random syllables and shift remaining tokens left (no PAD-hole or double-space leak)."""
    if drop_prob <= 0.0:
        return tok_ids, anchor_pos
    B, L = tok_ids.shape
    non_pad = tok_ids != PAD_TOK
    droppable = non_pad & (tok_ids != CLAUSE_SEP_TOK) & (tok_ids != SPACE_TOK)
    drop_mask = droppable & (torch.rand((B, L), device=tok_ids.device) < drop_prob)
    keep1 = non_pad & (~drop_mask)
    toks, ancs = _compact_keep(tok_ids, anchor_pos, keep1)

    # Collapse repeated / leading spaces left when a 1-syllable word (e.g. standalone 'u') drops
    prev_t = F.pad(toks[:, :-1], (1, 0), value=PAD_TOK)
    keep2 = (toks != PAD_TOK) & ~(
        (toks == SPACE_TOK)
        & ((prev_t == SPACE_TOK) | (prev_t == CLAUSE_SEP_TOK) | (prev_t == PAD_TOK))
    )
    toks, ancs = _compact_keep(toks, ancs, keep2)

    # Strip trailing space right before CLAUSE_SEP_TOK or PAD_TOK
    next_t = F.pad(toks[:, 1:], (0, 1), value=PAD_TOK)
    keep3 = (toks != PAD_TOK) & ~(
        (toks == SPACE_TOK)
        & ((next_t == CLAUSE_SEP_TOK) | (next_t == PAD_TOK))
    )
    return _compact_keep(toks, ancs, keep3)


def measure_radio_stats(sv: SyntaxVocab, docs: List[RecDoc]) -> Dict[str, float]:
    v2_w = v1_w = vr_w = 0
    v2_s = v1_s = vr_s = 0
    v2_3v = vr_3v = seam_3v = 0
    rt_v2 = rt_v1 = 0
    for doc in docs:
        v1_al, _ = render_rec_doc(sv, doc)
        v2_al, _ = compress_doc(sv, doc)
        vr_al = render_radio_doc(sv, doc)
        if strip_radio_to_compact(vr_al) == v2_al:
            rt_v2 += 1
        if strip_radio_to_v1(sv, vr_al) == v1_al:
            rt_v1 += 1
        fv1 = [w for c in v1_al for w in c]
        fv2 = [w for c in v2_al for w in c]
        fvr = [w for c in vr_al for w in c]
        v1_w += len(fv1)
        v2_w += len(fv2)
        vr_w += len(fvr)
        v1_s += sum(len(parse_syllables(w)) for w in fv1)
        v2_s += sum(len(parse_syllables(w)) for w in fv2)
        vr_s += sum(len(parse_syllables(w)) for w in fvr)
        v2_3v += sum(1 for w in fv2 if _has_3vowels(w))
        for w in fvr:
            if _has_3vowels(w):
                vr_3v += 1
                if split_root_affixes(w)[1]:
                    seam_3v += 1

    n = max(1, len(docs))
    return {
        "v2_w": v2_w / n,
        "v1_w": v1_w / n,
        "vr_w": vr_w / n,
        "v2_s": v2_s / n,
        "v1_s": v1_s / n,
        "vr_s": vr_s / n,
        "overhead_vs_v2": 100.0 * (vr_w / max(1, v2_w) - 1.0),
        "overhead_vs_v1": 100.0 * (vr_w / max(1, v1_w) - 1.0),
        "rt_v2": rt_v2 / n,
        "rt_v1": rt_v1 / n,
        "v2_3v": float(v2_3v),
        "vr_3v": float(vr_3v),
        "seam_3v": float(seam_3v),
    }