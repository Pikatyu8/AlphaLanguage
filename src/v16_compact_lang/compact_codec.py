from typing import Dict, List, Set, Tuple

import torch

from src.v9_lexicon2k.grammar import (
    ALL_PREFIX_VALUES,
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    PAD_TOK,
    PREFIX_MARKERS,
    SPACE_TOK,
    SYL_TO_ID,
    TENSE_KEYS,
    parse_syllables,
)
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP, MOOD_KEYS
from src.v15_recursive_syntax.syntax_gen import (
    A_HEAD_SPECS,
    CAUSAL_CONNS,
    CLAUSE_SEP_TOK,
    COND_ADJS,
    ENV_HEAD_SPECS,
    MAX_DEPTH,
    MIN_DEPTH,
    NODE_HEAD_SPECS,
    Q_HEAD_SPECS,
    REL_WORDS,
    S2_HEAD_SPECS,
    S3_HEAD_SPECS,
    RecDoc,
    RecNode,
    SyntaxVocab,
    _compute_qa_answer,
    render_rec_doc,
    sample_rec_doc,
)

# Zero-marked defaults (0 syllables on the wire in Compact v2):
# DECL (mood=0), PRES (tense=1), SG (number=0), REL_1_1 (arity=0), ACT (voice=0), AFF (pol=0)
_DEFAULT_MOOD = 0
_DEFAULT_TENSE = TENSE_KEYS.index("PRES")  # 1
_DEFAULT_NUMBER = 0
_DEFAULT_ARITY = 0

_MOOD_BY_M = {GRAMMAR_MARKERS[k][0]: i for i, k in enumerate(MOOD_KEYS) if i != _DEFAULT_MOOD}
_TENSE_BY_M = {GRAMMAR_MARKERS[k][0]: i for i, k in enumerate(TENSE_KEYS) if i != _DEFAULT_TENSE}
_NUM_BY_M = {GRAMMAR_MARKERS[k][0]: i for i, k in enumerate(NUMBER_KEYS) if i != _DEFAULT_NUMBER}
_ARITY_BY_M = {GRAMMAR_MARKERS[k][0]: i for i, k in enumerate(ARITY_KEYS) if i != _DEFAULT_ARITY}

_CAUS_PFX = GRAMMAR_MARKERS["CAUS"][0]  # "uni"
_TGT_PFX = GRAMMAR_MARKERS["TGT"][0]    # "uno"
_EFF_PFX = PREFIX_MARKERS["EFF"]        # "ue"

def _glue(
    root: str,
    affixes: List[str],
    prefixes: List[str] | None = None,
) -> str:
    # Prefix-free rule:
    # - 2-syl u-prefixes (role/scope) appear before the root
    # - all non-NEG suffixes are 2-syl u+X; NEG ('u') is ALWAYS placed last
    pfx = "".join(p for p in (prefixes or []) if p)
    non_neg = [a for a in affixes if a and a != "u"]
    has_neg = any(a == "u" for a in affixes)
    return pfx + root + "".join(non_neg) + ("u" if has_neg else "")

def split_word_parts(word: str) -> Tuple[List[str], str, List[str]]:
    """Losslessly split any prefixed/suffixed AlphaLang word into (prefixes, root, suffixes)."""
    syls = parse_syllables(word)
    prefixes: List[str] = []
    i = 0
    # Consume leading 2-syllable prefixes only when a root syllable follows (avoids misreading standalone markers)
    while i + 2 < len(syls) and syls[i] == "u" and syls[i + 1] != "u":
        cand = "u" + syls[i + 1]
        if cand in ALL_PREFIX_VALUES:
            prefixes.append(cand)
            i += 2
        else:
            break

    first_u = next((j for j in range(i, len(syls)) if syls[j] == "u"), len(syls))
    root = "".join(syls[i:first_u])
    suffixes: List[str] = []
    j = first_u
    while j < len(syls):
        if syls[j] != "u":
            raise ValueError(f"Unexpected syllable '{syls[j]}' after 'u' in '{word}'.")
        if j + 1 < len(syls) and syls[j + 1] != "u":
            suffixes.append("u" + syls[j + 1])
            j += 2
        else:
            suffixes.append("u")
            j += 1
    return prefixes, root, suffixes

def split_root_affixes(word: str) -> Tuple[str, List[str]]:
    """Backwards-compatible helper returning (root, prefixes + suffixes)."""
    pfxs, root, sfxs = split_word_parts(word)
    return root, pfxs + sfxs

def compress_doc(sv: SyntaxVocab, doc: RecDoc) -> Tuple[List[List[str]], List[List[str]]]:
    """Encode RecDoc into SOV / prefix-role / agglutinative-suffix / zero-marked Compact v2."""
    # S1: [time(+tense)(+mood)] [weather] [hum?] [temp(+NOM)] [light(+ADV)] [atmo?]  [N0..N_{d-1}]
    env_affs: List[str] = []
    if doc.tense != _DEFAULT_TENSE:
        env_affs.append(GRAMMAR_MARKERS[TENSE_KEYS[doc.tense]][0])
    if doc.mood != _DEFAULT_MOOD:
        env_affs.append(GRAMMAR_MARKERS[MOOD_KEYS[doc.mood]][0])

    time_en = AXIS_LOOKUP["time"][0][doc.time]
    w_en = AXIS_LOOKUP["weather"][0][doc.weather]
    temp_en = AXIS_LOOKUP["temperature"][0][doc.temperature]
    light_en = AXIS_LOOKUP["light"][0][doc.light]

    s1_al: List[str] = [_glue(sv.w(time_en), env_affs), sv.w(w_en)]
    s1_en: List[str] = [
        f"{time_en}"
        + (f"-{TENSE_KEYS[doc.tense]}" if doc.tense != _DEFAULT_TENSE else "")
        + (f"-{MOOD_KEYS[doc.mood]}" if doc.mood != _DEFAULT_MOOD else ""),
        w_en,
    ]
    if doc.humidity:
        h_en = AXIS_LOOKUP["humidity"][0][doc.humidity - 1]
        s1_al.append(sv.w(h_en))
        s1_en.append(h_en)
    s1_al.append(_glue(sv.w(temp_en), [GRAMMAR_MARKERS["NOM"][0]] if doc.temp_nom else []))
    s1_en.append(f"{temp_en}-NOM" if doc.temp_nom else temp_en)
    s1_al.append(_glue(sv.w(light_en), [GRAMMAR_MARKERS["ADV"][0]] if doc.light_adv else []))
    s1_en.append(f"{light_en}-ADV" if doc.light_adv else light_en)
    if doc.atmosphere:
        a_en = AXIS_LOOKUP["atmosphere"][0][doc.atmosphere - 1]
        s1_al.append(sv.w(a_en))
        s1_en.append(a_en)

    # Nodes: [lm(+num)] [size] [color?]  [verb(+arity)(+PASS)(+NEG)] [pos] [dist] [rel?]
    for k, nd in enumerate(doc.nodes):
        lm_en = AXIS_LOOKUP["landmark"][0][nd.landmark]
        sz_en = AXIS_LOOKUP["size"][0][nd.size]
        vb_en = AXIS_LOOKUP["verb"][0][nd.verb]
        ps_en = AXIS_LOOKUP["position"][0][nd.position]
        ds_en = AXIS_LOOKUP["distance"][0][nd.distance]

        n_aff = [GRAMMAR_MARKERS[NUMBER_KEYS[nd.number]][0]] if nd.number != _DEFAULT_NUMBER else []
        s1_al.extend([_glue(sv.w(lm_en), n_aff), sv.w(sz_en)])
        s1_en.extend([lm_en + (f"-{NUMBER_KEYS[nd.number]}" if n_aff else ""), sz_en])
        if nd.color:
            c_en = AXIS_LOOKUP["color"][0][nd.color - 1]
            s1_al.append(sv.w(c_en))
            s1_en.append(c_en)

        v_aff: List[str] = []
        v_gl: List[str] = [vb_en]
        if nd.arity != _DEFAULT_ARITY:
            v_aff.append(GRAMMAR_MARKERS[ARITY_KEYS[nd.arity]][0])
            v_gl.append(ARITY_KEYS[nd.arity].replace("REL_", ""))
        if nd.voice:
            v_aff.append(GRAMMAR_MARKERS["PASS"][0])
            v_gl.append("PASS")
        if nd.polarity:
            v_aff.append(GRAMMAR_MARKERS["NEG"][0])
            v_gl.append("NOT")

        s1_al.extend([_glue(sv.w(vb_en), v_aff), sv.w(ps_en), sv.w(ds_en)])
        s1_en.extend(["-".join(v_gl), ps_en, ds_en])
        if k < doc.depth - 1:
            rw = REL_WORDS[nd.rel_dir]
            s1_al.append(sv.w(rw))
            s1_en.append(rw)

    # S2 (SOV, explicit CAUS 'uni-' / EFF 'ue-' role prefixes, zero-marked 'then'):
    c_nd = doc.nodes[doc.cause_idx]
    e_nd = doc.nodes[doc.eff_idx]
    cc_en = CAUSAL_CONNS[doc.causal_conn]
    c_lm_en = AXIS_LOOKUP["landmark"][0][c_nd.landmark]
    e_lm_en = AXIS_LOOKUP["landmark"][0][e_nd.landmark]
    cv_en = AXIS_LOOKUP["verb"][0][c_nd.verb]

    ca_aff: List[str] = []
    ca_gl = [cv_en]
    if doc.cause_tense != _DEFAULT_TENSE:
        ca_aff.append(GRAMMAR_MARKERS[TENSE_KEYS[doc.cause_tense]][0])
        ca_gl.append(TENSE_KEYS[doc.cause_tense])
    if doc.cause_neg:
        ca_aff.append(GRAMMAR_MARKERS["NEG"][0])
        ca_gl.append("NOT")

    ef_aff: List[str] = []
    ef_gl = ["change"]
    if doc.eff_tense != _DEFAULT_TENSE:
        ef_aff.append(GRAMMAR_MARKERS[TENSE_KEYS[doc.eff_tense]][0])
        ef_gl.append(TENSE_KEYS[doc.eff_tense])
    if doc.eff_neg:
        ef_aff.append(GRAMMAR_MARKERS["NEG"][0])
        ef_gl.append("NOT")

    s2_al = [
        sv.w(cc_en),
        _glue(sv.w(c_lm_en), [], [_CAUS_PFX]),
        _glue(sv.w(cv_en), ca_aff),
    ]
    s2_en = [cc_en, f"CAUS-{c_lm_en}", "-".join(ca_gl)]
    if doc.eff_conn == 1:  # 'then' is zero-marked; 'therefore' explicit
        s2_al.append(sv.w("therefore"))
        s2_en.append("therefore")
    s2_al.extend([_glue(sv.w(e_lm_en), [], [_EFF_PFX]), _glue(sv.w("change"), ef_aff)])
    s2_en.extend([f"EFF-{e_lm_en}", "-".join(ef_gl)])

    # S3 (SOV, explicit CAUS/COND 'uni-' / TGT 'uno-' role prefixes, no 'be'/'PRES'/'then'/'to'):
    cd_nd = doc.nodes[doc.cond_idx]
    tg_nd = doc.nodes[doc.tgt_idx]
    cd_en = AXIS_LOOKUP["landmark"][0][cd_nd.landmark]
    tg_en = AXIS_LOOKUP["landmark"][0][tg_nd.landmark]
    cadj_en = COND_ADJS[doc.cond_adj]
    tpos_en = AXIS_LOOKUP["position"][0][tg_nd.position]
    tdist_en = AXIS_LOOKUP["distance"][0][tg_nd.distance]

    go_aff = [GRAMMAR_MARKERS["IMP"][0]] + ([GRAMMAR_MARKERS["NEG"][0]] if doc.act_neg else [])
    s3_al = [
        sv.w("if"),
        _glue(sv.w(cd_en), [], [_CAUS_PFX]),
        _glue(sv.w(cadj_en), [GRAMMAR_MARKERS["NEG"][0]] if doc.cond_neg else []),
        _glue(sv.w(tg_en), [], [_TGT_PFX]),
        _glue(sv.w("go"), go_aff),
        sv.w(tpos_en),
        sv.w(tdist_en),
    ]
    s3_en = [
        "if",
        f"CAUS-{cd_en}",
        cadj_en + ("-NOT" if doc.cond_neg else ""),
        f"TGT-{tg_en}",
        "go-IMP" + ("-NOT" if doc.act_neg else ""),
        tpos_en,
        tdist_en,
    ]

    # S4 Q&A (head-final, role-prefixed, zero-marked PRES/where/because/to)
    if doc.q_type == 0:
        ch_nd = doc.nodes[doc.q_arg_idx]
        pr_nd = doc.nodes[doc.q_arg_idx - 1]
        rw = REL_WORDS[pr_nd.rel_dir]
        ch_en = AXIS_LOOKUP["landmark"][0][ch_nd.landmark]
        pr_en = AXIS_LOOKUP["landmark"][0][pr_nd.landmark]
        psz_en = AXIS_LOOKUP["size"][0][pr_nd.size]
        q_al = [_glue(sv.w(ch_en), [GRAMMAR_MARKERS["Q"][0]]), sv.w(rw)]
        q_en = [f"{ch_en}-Q", rw]
        a_al = [sv.w(pr_en), sv.w(psz_en)]
        a_en = [pr_en, psz_en]
        if pr_nd.color:
            pc_en = AXIS_LOOKUP["color"][0][pr_nd.color - 1]
            a_al.append(sv.w(pc_en))
            a_en.append(pc_en)
    elif doc.q_type == 1:
        q_al = [
            _glue(sv.w(e_lm_en), [], [_EFF_PFX]),
            _glue(sv.w("why"), [GRAMMAR_MARKERS["Q"][0]]),
        ]
        q_en = [f"EFF-{e_lm_en}", "why-Q"]
        a_al = [
            _glue(sv.w(c_lm_en), [], [_CAUS_PFX]),
            _glue(sv.w(cv_en), [GRAMMAR_MARKERS["NEG"][0]] if doc.cause_neg else []),
        ]
        a_en = [f"CAUS-{c_lm_en}", cv_en + ("-NOT" if doc.cause_neg else "")]
    else:
        q_al = [
            _glue(sv.w(cd_en), [], [_CAUS_PFX]),
            _glue(sv.w(tg_en), [], [_TGT_PFX]),
            _glue(sv.w("go"), [GRAMMAR_MARKERS["FUT"][0], GRAMMAR_MARKERS["Q"][0]]),
        ]
        q_en = [f"CAUS-{cd_en}", f"TGT-{tg_en}", "go-FUT-Q"]
        a_aff = [GRAMMAR_MARKERS["FUT"][0]] + ([GRAMMAR_MARKERS["NEG"][0]] if doc.act_neg else [])
        a_al = [
            _glue(sv.w(tg_en), [], [_TGT_PFX]),
            _glue(sv.w("go"), a_aff),
            sv.w(tpos_en),
            sv.w(tdist_en),
        ]
        a_en = [f"TGT-{tg_en}", "go-FUT" + ("-NOT" if doc.act_neg else ""), tpos_en, tdist_en]

    return [s1_al, s2_al, s3_al, q_al, a_al], [s1_en, s2_en, s3_en, q_en, a_en]

def decompress_compact_to_doc(sv: SyntaxVocab, al_clauses: List[List[str]]) -> RecDoc:
    """Losslessly parse raw Compact AlphaLang v2 text directly back into a full RecDoc."""
    inv = lambda axis: {sv.w(w): i for i, w in enumerate(AXIS_LOOKUP[axis][0])}
    time_m = inv("time")
    wea_m = inv("weather")
    hum_m = {sv.w(w): i + 1 for i, w in enumerate(AXIS_LOOKUP["humidity"][0])}
    tmp_m = inv("temperature")
    lgt_m = inv("light")
    atm_m = {sv.w(w): i + 1 for i, w in enumerate(AXIS_LOOKUP["atmosphere"][0])}
    lm_m = inv("landmark")
    sz_m = inv("size")
    col_m = {sv.w(w): i + 1 for i, w in enumerate(AXIS_LOOKUP["color"][0])}
    vb_m = inv("verb")
    pos_m = inv("position")
    dst_m = inv("distance")
    rel_m = {sv.w(w): i for i, w in enumerate(REL_WORDS)}
    cc_m = {sv.w(w): i for i, w in enumerate(CAUSAL_CONNS)}
    cadj_m = {sv.w(w): i for i, w in enumerate(COND_ADJS)}

    s1, s2, s3, sq, _ = al_clauses
    p = 0
    _, r0, a0 = split_word_parts(s1[p])
    p += 1
    time_i = time_m[r0]
    tense_i = next((_TENSE_BY_M[a] for a in a0 if a in _TENSE_BY_M), _DEFAULT_TENSE)
    mood_i = next((_MOOD_BY_M[a] for a in a0 if a in _MOOD_BY_M), _DEFAULT_MOOD)

    wea_i = wea_m[s1[p]]
    p += 1
    hum_i = 0
    if s1[p] in hum_m:
        hum_i = hum_m[s1[p]]
        p += 1
    _, rt, at = split_word_parts(s1[p])
    p += 1
    tmp_i = tmp_m[rt]
    temp_nom = 1 if GRAMMAR_MARKERS["NOM"][0] in at else 0

    _, rl, al_a = split_word_parts(s1[p])
    p += 1
    lgt_i = lgt_m[rl]
    light_adv = 1 if GRAMMAR_MARKERS["ADV"][0] in al_a else 0

    atm_i = 0
    if s1[p] in atm_m:
        atm_i = atm_m[s1[p]]
        p += 1

    nodes: List[RecNode] = []
    while p < len(s1):
        _, rn, an = split_word_parts(s1[p])
        p += 1
        lm_i = lm_m[rn]
        num_i = next((_NUM_BY_M[a] for a in an if a in _NUM_BY_M), _DEFAULT_NUMBER)
        sz_i = sz_m[s1[p]]
        p += 1
        col_i = 0
        if s1[p] in col_m:
            col_i = col_m[s1[p]]
            p += 1
        _, rv, av = split_word_parts(s1[p])
        p += 1
        vb_i = vb_m[rv]
        ar_i = next((_ARITY_BY_M[a] for a in av if a in _ARITY_BY_M), _DEFAULT_ARITY)
        voice_i = 1 if GRAMMAR_MARKERS["PASS"][0] in av else 0
        pol_i = 1 if "u" in av else 0
        pos_i = pos_m[s1[p]]
        p += 1
        dst_i = dst_m[s1[p]]
        p += 1
        if p < len(s1):
            rel_i = rel_m[s1[p]]
            p += 1
        else:
            rel_i = 3
        nodes.append(
            RecNode(lm_i, num_i, sz_i, col_i, ar_i, voice_i, pol_i, vb_i, pos_i, dst_i, rel_i)
        )

    lm_to_idx = {nd.landmark: idx for idx, nd in enumerate(nodes)}

    # S2
    q = 0
    cc_i = cc_m[s2[q]]
    q += 1
    _, rc_lm, _ = split_word_parts(s2[q])
    cause_idx = lm_to_idx[lm_m[rc_lm]]
    q += 1
    _, _, acv = split_word_parts(s2[q])
    q += 1
    cause_tense = next((_TENSE_BY_M[a] for a in acv if a in _TENSE_BY_M), _DEFAULT_TENSE)
    cause_neg = 1 if "u" in acv else 0
    eff_conn = 0
    if s2[q] == sv.w("therefore"):
        eff_conn = 1
        q += 1
    _, re_lm, _ = split_word_parts(s2[q])
    eff_idx = lm_to_idx[lm_m[re_lm]]
    q += 1
    _, _, aef = split_word_parts(s2[q])
    eff_tense = next((_TENSE_BY_M[a] for a in aef if a in _TENSE_BY_M), _DEFAULT_TENSE)
    eff_neg = 1 if "u" in aef else 0

    # S3
    _, rcd_lm, _ = split_word_parts(s3[1])
    cond_idx = lm_to_idx[lm_m[rcd_lm]]
    _, rcj, acj = split_word_parts(s3[2])
    cond_adj = cadj_m[rcj]
    cond_neg = 1 if "u" in acj else 0
    _, rtg_lm, _ = split_word_parts(s3[3])
    tgt_idx = lm_to_idx[lm_m[rtg_lm]]
    _, _, ago = split_word_parts(s3[4])
    act_neg = 1 if "u" in ago else 0

    # S4
    if len(sq) == 3:
        q_type = 2
        _, rq_tg, _ = split_word_parts(sq[1])
        q_arg_idx = lm_to_idx[lm_m[rq_tg]]
    elif split_word_parts(sq[1])[1] == sv.w("why"):
        q_type = 1
        _, rq_ef, _ = split_word_parts(sq[0])
        q_arg_idx = lm_to_idx[lm_m[rq_ef]]
    else:
        q_type = 0
        _, rq_ch, _ = split_word_parts(sq[0])
        q_arg_idx = lm_to_idx[lm_m[rq_ch]]

    doc = RecDoc(
        depth=len(nodes),
        mood=mood_i,
        tense=tense_i,
        time=time_i,
        weather=wea_i,
        humidity=hum_i,
        temperature=tmp_i,
        temp_nom=temp_nom,
        light=lgt_i,
        light_adv=light_adv,
        atmosphere=atm_i,
        nodes=nodes,
        causal_conn=cc_i,
        eff_conn=eff_conn,
        cause_idx=cause_idx,
        eff_idx=eff_idx,
        cause_tense=cause_tense,
        eff_tense=eff_tense,
        cause_neg=cause_neg,
        eff_neg=eff_neg,
        cond_idx=cond_idx,
        cond_adj=cond_adj,
        cond_neg=cond_neg,
        act_neg=act_neg,
        tgt_idx=tgt_idx,
        q_type=q_type,
        q_arg_idx=q_arg_idx,
        ans_kind=0,
        ans_pol=0,
    )
    doc.ans_kind, doc.ans_pol = _compute_qa_answer(doc)
    return doc

def translate_compact_to_simplified(
    sv: SyntaxVocab, compact_clauses: List[List[str]]
) -> Tuple[RecDoc, List[List[str]], List[List[str]]]:
    doc = decompress_compact_to_doc(sv, compact_clauses)
    v1_al, v1_en = render_rec_doc(sv, doc)
    return doc, v1_al, v1_en

def encode_compact_doc(
    sv: SyntaxVocab, doc: RecDoc, max_seq_len: int
) -> Tuple[List[int], List[int], List[bool], int]:
    al_clauses, _ = compress_doc(sv, doc)
    lm_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    ids: List[int] = []
    sep_pos: List[int] = []
    node_pos: List[int] = []
    word_count = sum(len(c) for c in al_clauses)

    for ci, words in enumerate(al_clauses):
        sep_pos.append(len(ids))
        ids.append(CLAUSE_SEP_TOK)
        for wi, w in enumerate(words):
            if wi > 0:
                ids.append(SPACE_TOK)
            if ci == 0:
                _, root, _ = split_word_parts(w)
                if root in lm_set:
                    node_pos.append(len(ids))
            for syl in parse_syllables(w):
                ids.append(SYL_TO_ID[syl])

    if len(node_pos) != doc.depth:
        raise RuntimeError(f"Expected {doc.depth} landmark roots in S1, found {len(node_pos)}.")
    if len(ids) > max_seq_len:
        raise ValueError(
            f"Compact doc length {len(ids)} ({word_count} words) exceeds max_seq_len={max_seq_len}."
        )
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))

    node_anchors = node_pos + [0] * (MAX_DEPTH - doc.depth)
    node_mask = [k < doc.depth for k in range(MAX_DEPTH)]
    anchors = [sep_pos[0], *node_anchors, sep_pos[1], sep_pos[2], sep_pos[3], sep_pos[4]]
    return ids, anchors, node_mask, word_count

def pack_compact_docs(
    sv: SyntaxVocab, docs: List[RecDoc], max_seq_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[int]]:
    seqs: List[List[int]] = []
    anchors_all: List[List[int]] = []
    masks_all: List[List[bool]] = []
    word_counts: List[int] = []

    env_l: Dict[str, List[int]] = {k: [] for k, _ in ENV_HEAD_SPECS}
    node_l: Dict[str, List[List[int]]] = {k: [] for k, _ in NODE_HEAD_SPECS}
    s2_l: Dict[str, List[int]] = {k: [] for k, _ in S2_HEAD_SPECS}
    s3_l: Dict[str, List[int]] = {k: [] for k, _ in S3_HEAD_SPECS}
    q_l: Dict[str, List[int]] = {k: [] for k, _ in Q_HEAD_SPECS}
    a_l: Dict[str, List[int]] = {k: [] for k, _ in A_HEAD_SPECS}

    for doc in docs:
        ids, anc, nmask, wc = encode_compact_doc(sv, doc, max_seq_len)
        seqs.append(ids)
        anchors_all.append(anc)
        masks_all.append(nmask)
        word_counts.append(wc)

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
        torch.tensor(anchors_all, dtype=torch.long),
        torch.tensor(masks_all, dtype=torch.bool),
        y,
        word_counts,
    )

def generate_compact_dataset(
    sv: SyntaxVocab,
    n: int,
    max_seq_len: int,
    fixed_depth: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[int], List[RecDoc]]:
    docs = [sample_rec_doc(depth=fixed_depth) for _ in range(n)]
    x, anc, nm, y, wc = pack_compact_docs(sv, docs, max_seq_len)
    return x, anc, nm, y, wc, docs

def measure_compression(sv: SyntaxVocab, docs: List[RecDoc]) -> Dict[str, float]:
    v1_w = v2_w = en_w = 0
    v1_ch = v2_ch = en_ch = 0
    v1_syl = v2_syl = 0
    rt_ok = 0

    drop_en_tags = {"DECL", "PRES", "SG", "REL_1_1", "NOM", "ADJ", "ADV", "IMP", "Q"}
    for doc in docs:
        v1_al, v1_en = render_rec_doc(sv, doc)
        v2_al, _ = compress_doc(sv, doc)

        # Verify 100% lossless round-trip Compact v2 -> RecDoc -> Simplified v1
        _, rt_al, _ = translate_compact_to_simplified(sv, v2_al)
        if rt_al == v1_al:
            rt_ok += 1

        flat_v1 = [w for c in v1_al for w in c]
        flat_v2 = [w for c in v2_al for w in c]
        flat_en = [w for c in v1_en for w in c if w not in drop_en_tags]

        v1_w += len(flat_v1)
        v2_w += len(flat_v2)
        en_w += len(flat_en)
        v1_ch += sum(len(w) for w in flat_v1)
        v2_ch += sum(len(w) for w in flat_v2)
        en_ch += sum(len(w) for w in flat_en)
        v1_syl += sum(len(parse_syllables(w)) for w in flat_v1)
        v2_syl += sum(len(parse_syllables(w)) for w in flat_v2)

    n = max(1, len(docs))
    return {
        "v1_words": v1_w / n,
        "v2_words": v2_w / n,
        "en_words": en_w / n,
        "v1_chars": v1_ch / n,
        "v2_chars": v2_ch / n,
        "en_chars": en_ch / n,
        "v1_syls": v1_syl / n,
        "v2_syls": v2_syl / n,
        "word_vs_v1": 100.0 * (v2_w / max(1, v1_w) - 1.0),
        "word_vs_en": 100.0 * (v2_w / max(1, en_w) - 1.0),
        "char_vs_en": 100.0 * (v2_ch / max(1, en_ch) - 1.0),
        "syl_vs_v1": 100.0 * (v2_syl / max(1, v1_syl) - 1.0),
        "roundtrip": rt_ok / n,
    }