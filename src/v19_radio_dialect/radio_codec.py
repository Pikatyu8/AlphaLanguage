from typing import Dict, List, Set, Tuple

import torch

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
    COND_ADJS,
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


def render_radio_doc(sv: SyntaxVocab, doc: RecDoc) -> List[List[str]]:
    """Render RecDoc in AlphaLang-R (noise-robust / fast-speech dialect).

    Rules:
    - Zero agglutination (no vowel-hiatus words like 'keoukiune' or 'anorousaunou').
    - NEG ('u') brackets every negated verb/adjective: 'u <word> u'.
    - Mood markers (IMP 'uni' / Q 'une') echo at clause boundary.
    - S3 appends an aviation-style action readback: '<tgt> [u?] go [u?] uni'.
    """
    v1_clauses, _ = render_rec_doc(sv, doc)
    s1_v1, s2_v1, s3_v1, q_v1, a_v1 = v1_clauses
    neg_m = GRAMMAR_MARKERS["NEG"][0]
    imp_m = GRAMMAR_MARKERS["IMP"][0]
    q_m = GRAMMAR_MARKERS["Q"][0]

    lm_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    vb_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["verb"][0]}
    cadj_set: Set[str] = {sv.w(w) for w in COND_ADJS}
    chg_w = sv.w("change")
    go_w = sv.w("go")

    # S1: echo non-DECL mood before first landmark + bracket negated verbs with 'u'
    s1_r: List[str] = []
    mood_tok = GRAMMAR_MARKERS[MOOD_KEYS[doc.mood]][0] if doc.mood != 0 else ""
    mood_echoed = False
    prev_neg = False
    for tok in s1_v1:
        if mood_tok and not mood_echoed and tok in lm_set:
            s1_r.append(mood_tok)
            mood_echoed = True
        s1_r.append(tok)
        if prev_neg and tok in vb_set:
            s1_r.append(neg_m)
        prev_neg = tok == neg_m

    # S2: bracket negated verbs / 'change' with 'u'
    s2_r: List[str] = []
    prev_neg = False
    for tok in s2_v1:
        s2_r.append(tok)
        if prev_neg and (tok in vb_set or tok == chg_w):
            s2_r.append(neg_m)
        prev_neg = tok == neg_m

    # S3: bracket negated cond_adj and 'go' with 'u' + append action readback
    s3_r: List[str] = []
    prev_neg = False
    for tok in s3_v1:
        s3_r.append(tok)
        if prev_neg and (tok in cadj_set or tok == go_w):
            s3_r.append(neg_m)
        prev_neg = tok == neg_m

    tgt_w = sv.w(AXIS_LOOKUP["landmark"][0][doc.nodes[doc.tgt_idx].landmark])
    s3_r.append(tgt_w)
    if doc.act_neg:
        s3_r.extend([neg_m, go_w, neg_m, imp_m])
    else:
        s3_r.extend([go_w, imp_m])

    # S4 Q: echo 'une' at end of question; S4 A: bracket negated verb with 'u'
    q_r = list(q_v1) + [q_m]
    a_r: List[str] = []
    prev_neg = False
    for tok in a_v1:
        a_r.append(tok)
        if prev_neg and tok in vb_set:
            a_r.append(neg_m)
        prev_neg = tok == neg_m

    return [s1_r, s2_r, s3_r, q_r, a_r]


def strip_radio_to_v1(sv: SyntaxVocab, radio_clauses: List[List[str]]) -> List[List[str]]:
    """Losslessly convert AlphaLang-R back into Simplified AlphaLang v1."""
    neg_m = GRAMMAR_MARKERS["NEG"][0]
    imp_m = GRAMMAR_MARKERS["IMP"][0]
    q_m = GRAMMAR_MARKERS["Q"][0]
    mood_set = {imp_m, q_m}

    lm_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    vb_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["verb"][0]}
    cadj_set: Set[str] = {sv.w(w) for w in COND_ADJS}
    dst_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["distance"][0]}
    chg_w = sv.w("change")
    go_w = sv.w("go")

    r1, r2, r3, rq, ra = radio_clauses

    # S1: strip mood echo right before first landmark + trailing 'u' after verbs
    s1_tmp = list(r1)
    if s1_tmp and s1_tmp[0] in mood_set:
        first_lm = next((i for i, t in enumerate(s1_tmp) if t in lm_set), -1)
        if first_lm > 0 and s1_tmp[first_lm - 1] == s1_tmp[0]:
            del s1_tmp[first_lm - 1]
    s1_out: List[str] = []
    skip_u = False
    for tok in s1_tmp:
        if skip_u and tok == neg_m:
            skip_u = False
            continue
        skip_u = False
        s1_out.append(tok)
        if tok in vb_set:
            skip_u = True

    # S2: strip trailing 'u' after verb / 'change'
    s2_out: List[str] = []
    skip_u = False
    for tok in r2:
        if skip_u and tok == neg_m:
            skip_u = False
            continue
        skip_u = False
        s2_out.append(tok)
        if tok in vb_set or tok == chg_w:
            skip_u = True

    # S3: cut off readback right after first distance token + strip trailing 'u' after adj / 'go'
    cut_idx = next((i + 1 for i, t in enumerate(r3) if t in dst_set), len(r3))
    s3_out: List[str] = []
    skip_u = False
    for tok in r3[:cut_idx]:
        if skip_u and tok == neg_m:
            skip_u = False
            continue
        skip_u = False
        s3_out.append(tok)
        if tok in cadj_set or tok == go_w:
            skip_u = True

    # S4 Q: strip trailing 'une' echo; S4 A: strip trailing 'u' after verb
    q_out = rq[:-1] if rq and rq[-1] == q_m else list(rq)
    a_out: List[str] = []
    skip_u = False
    for tok in ra:
        if skip_u and tok == neg_m:
            skip_u = False
            continue
        skip_u = False
        a_out.append(tok)
        if tok in vb_set:
            skip_u = True

    return [s1_out, s2_out, s3_out, q_out, a_out]


def encode_radio_doc(
    sv: SyntaxVocab, doc: RecDoc, max_seq_len: int
) -> Tuple[List[int], List[int], List[bool], int]:
    clauses = render_radio_doc(sv, doc)
    which_w = sv.w("which")
    ids: List[int] = []
    sep_pos: List[int] = []
    ri_pos: List[int] = []
    word_count = sum(len(c) for c in clauses)

    for ci, words in enumerate(clauses):
        sep_pos.append(len(ids))
        ids.append(CLAUSE_SEP_TOK)
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(SPACE_TOK)
            if ci == 0 and w == which_w:
                ri_pos.append(len(ids))
            for syl in parse_syllables(w):
                ids.append(SYL_TO_ID[syl])

    if len(ri_pos) != doc.depth:
        raise RuntimeError(f"Expected {doc.depth} 'which' markers in Radio S1, got {len(ri_pos)}.")
    if len(ids) > max_seq_len:
        raise ValueError(
            f"Radio doc length {len(ids)} ({word_count} words) exceeds max_seq_len={max_seq_len}."
        )
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))

    node_anchors = ri_pos + [0] * (MAX_DEPTH - doc.depth)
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


def apply_channel_noise(tok_ids: torch.Tensor, drop_prob: float) -> torch.Tensor:
    """Drop random non-PAD, non-SEP syllables (mask to PAD_TOK) to simulate radio static / fast speech."""
    if drop_prob <= 0.0:
        return tok_ids
    droppable = (tok_ids != PAD_TOK) & (tok_ids != CLAUSE_SEP_TOK)
    drop_mask = droppable & (torch.rand(tok_ids.shape, device=tok_ids.device) < drop_prob)
    return torch.where(drop_mask, torch.zeros_like(tok_ids), tok_ids)


def measure_radio_stats(sv: SyntaxVocab, docs: List[RecDoc]) -> Dict[str, float]:
    from src.v16_compact_lang.compact_codec import compress_doc

    v2_w = v1_w = vr_w = 0
    v2_s = v1_s = vr_s = 0
    rt_ok = 0
    for doc in docs:
        v1_al, _ = render_rec_doc(sv, doc)
        v2_al, _ = compress_doc(sv, doc)
        vr_al = render_radio_doc(sv, doc)
        if strip_radio_to_v1(sv, vr_al) == v1_al:
            rt_ok += 1
        fv1 = [w for c in v1_al for w in c]
        fv2 = [w for c in v2_al for w in c]
        fvr = [w for c in vr_al for w in c]
        v1_w += len(fv1)
        v2_w += len(fv2)
        vr_w += len(fvr)
        v1_s += sum(len(parse_syllables(w)) for w in fv1)
        v2_s += sum(len(parse_syllables(w)) for w in fv2)
        vr_s += sum(len(parse_syllables(w)) for w in fvr)

    n = max(1, len(docs))
    return {
        "v2_w": v2_w / n,
        "v1_w": v1_w / n,
        "vr_w": vr_w / n,
        "v2_s": v2_s / n,
        "v1_s": v1_s / n,
        "vr_s": vr_s / n,
        "overhead_vs_v1": 100.0 * (vr_w / max(1, v1_w) - 1.0),
        "overhead_vs_v2": 100.0 * (vr_w / max(1, v2_w) - 1.0),
        "roundtrip": rt_ok / n,
    }