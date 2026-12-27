from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    PAD_TOK,
    PREFIX_MARKERS,
    RADIO_ACT,
    RADIO_AFF,
    RADIO_CONTROL_TOKENS,
    RADIO_NEG,
    RADIO_PASS,
    RADIO_RB,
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
    SyntaxVocab,
    render_rec_doc,
    sample_rec_doc,
)
from src.v16_compact_lang.compact_codec import (
    _glue,
    compress_doc,
    split_word_parts,
    translate_compact_to_simplified,
)

_VOWELS: Set[str] = {"a", "e", "i", "o", "u"}
_CLASS_PFX = PREFIX_MARKERS["CLASS"]     # "ui"
_CAUS_PFX = GRAMMAR_MARKERS["CAUS"][0]   # "uni"
_TGT_PFX = GRAMMAR_MARKERS["TGT"][0]     # "uno"
_EFF_PFX = PREFIX_MARKERS["EFF"]         # "ue"

_MOOD_DECL = GRAMMAR_MARKERS["DECL"][0]  # "usa"
_MOOD_Q = GRAMMAR_MARKERS["Q"][0]        # "use"
_MOOD_IMP = GRAMMAR_MARKERS["IMP"][0]    # "usi"
_PRES_M = GRAMMAR_MARKERS["PRES"][0]     # "uke"
_SG_M = GRAMMAR_MARKERS["SG"][0]         # "ula"
_REL11_M = GRAMMAR_MARKERS["REL_1_1"][0] # "uta"
_NEG_M = GRAMMAR_MARKERS["NEG"][0]       # "u"

_STRIP_ROLE_SIMPLE = {_CAUS_PFX, _TGT_PFX, _EFF_PFX}
_STRIP_CTRL_POL = {RADIO_AFF, RADIO_NEG}
_STRIP_CTRL_ALL = {RADIO_AFF, RADIO_NEG, RADIO_ACT, RADIO_PASS}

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

def _is_class_echo(word: str) -> bool:
    return len(word) > 2 and word.startswith(_CLASS_PFX)

def _class_echo_for(root: str) -> str:
    """Bantu-style phonosemantic class concord token: 'ui' + leading content syllable."""
    syls = parse_syllables(root)
    return _CLASS_PFX + syls[0]

def _pol_token(is_neg: int) -> str:
    return RADIO_NEG if is_neg else RADIO_AFF

def _voice_token(is_pass: int) -> str:
    return RADIO_PASS if is_pass else RADIO_ACT

def _split_hiatus(word: str) -> List[str]:
    """Break >=3-vowel seams across prefix+root and root+u-suffix boundaries."""
    pfxs, root, sfxs = split_word_parts(word)
    out: List[str] = []
    head = "".join(pfxs)
    if pfxs and root and len(pfxs[-1]) == 2 and pfxs[-1][1] in _VOWELS and root[0] in _VOWELS:
        out.append(head)
        stem = root
    else:
        stem = head + root

    if sfxs and _ends_vv(root):
        out.append(stem)
        out.append("".join(sfxs))
    else:
        out.append(stem + "".join(sfxs))
    return out

def frame_compact_word_radio(word: str) -> List[str]:
    """Frame a Compact v2 word for Compact-R (orthogonal polarity + VV+u hiatus splitting)."""
    _, _, sfxs = split_word_parts(word)
    out: List[str] = []
    if _NEG_M in sfxs:
        out.append(RADIO_NEG)
    out.extend(_split_hiatus(word))
    return out

def _strip_default_suffix(word: str, target_suf: str) -> str:
    pfxs, root, sfxs = split_word_parts(word)
    kept = [s for s in sfxs if s != target_suf]
    return _glue(root, kept, pfxs)

def _is_suffix_blob(tok: str) -> bool:
    """Return True iff `tok` consists purely of split u-suffixes (never a role-prefixed root)."""
    if not tok or not tok.startswith(_NEG_M):
        return False
    syls = parse_syllables(tok)
    i = 0
    while i < len(syls):
        if syls[i] != _NEG_M:
            return False
        i += 2 if (i + 1 < len(syls) and syls[i + 1] != _NEG_M) else 1
    return True

def _reglue_compact_tokens(tokens: List[str]) -> List[str]:
    """Drop radio control/class tokens and reglue split hiatus suffix blobs."""
    out: List[str] = []
    for tok in tokens:
        if tok in _STRIP_CTRL_ALL or _is_class_echo(tok):
            continue
        if out and _is_suffix_blob(tok):
            out[-1] = out[-1] + tok
        else:
            out.append(tok)
    return out

# ---------------------------------------------------------------------------
# Compact-R (radio dialect built on upgraded prefix/suffix Compact v2)
# ---------------------------------------------------------------------------
def _build_compact_radio_segments(
    sv: SyntaxVocab, doc: RecDoc
) -> List[List[Tuple[str, List[str]]]]:
    mood_m = GRAMMAR_MARKERS[MOOD_KEYS[doc.mood]][0]
    tense_m = GRAMMAR_MARKERS[TENSE_KEYS[doc.tense]][0]
    time_en = AXIS_LOOKUP["time"][0][doc.time]
    w_en = AXIS_LOOKUP["weather"][0][doc.weather]
    temp_en = AXIS_LOOKUP["temperature"][0][doc.temperature]
    light_en = AXIS_LOOKUP["light"][0][doc.light]

    # S1: explicit mood bracket, explicit PRES/SG/REL_1_1, orthogonal pol/voice words
    env_affs = [tense_m]
    if doc.mood != 0:
        env_affs.append(mood_m)
    env_w: List[str] = [mood_m] + _split_hiatus(_glue(sv.w(time_en), env_affs)) + [sv.w(w_en)]
    if doc.humidity:
        env_w.append(sv.w(AXIS_LOOKUP["humidity"][0][doc.humidity - 1]))
    env_w.extend(_split_hiatus(_glue(sv.w(temp_en), [GRAMMAR_MARKERS["NOM"][0]] if doc.temp_nom else [])))
    env_w.extend(_split_hiatus(_glue(sv.w(light_en), [GRAMMAR_MARKERS["ADV"][0]] if doc.light_adv else [])))
    if doc.atmosphere:
        env_w.append(sv.w(AXIS_LOOKUP["atmosphere"][0][doc.atmosphere - 1]))

    s1_segs: List[Tuple[str, List[str]]] = [("s1_env", env_w)]
    for k, nd in enumerate(doc.nodes):
        lm_root = sv.w(AXIS_LOOKUP["landmark"][0][nd.landmark])
        sz_w = sv.w(AXIS_LOOKUP["size"][0][nd.size])
        vb_root = sv.w(AXIS_LOOKUP["verb"][0][nd.verb])
        ps_w = sv.w(AXIS_LOOKUP["position"][0][nd.position])
        ds_w = sv.w(AXIS_LOOKUP["distance"][0][nd.distance])

        n_aff = [GRAMMAR_MARKERS[NUMBER_KEYS[nd.number]][0]]  # SG explicit in radio
        nw: List[str] = _split_hiatus(_glue(lm_root, n_aff)) + [sz_w]
        if nd.color:
            nw.append(sv.w(AXIS_LOOKUP["color"][0][nd.color - 1]))

        v_aff = [GRAMMAR_MARKERS[ARITY_KEYS[nd.arity]][0]]  # REL_1_1 explicit in radio
        if nd.voice:
            v_aff.append(GRAMMAR_MARKERS["PASS"][0])
        if nd.polarity:
            v_aff.append(_NEG_M)
        nw.extend([_pol_token(nd.polarity), _voice_token(nd.voice)])
        nw.extend(_split_hiatus(_glue(vb_root, v_aff)))
        nw.extend([ps_w, ds_w])
        if k < doc.depth - 1:
            nw.append(sv.w(REL_WORDS[nd.rel_dir]))
        s1_segs.append((f"s1_n{k}", nw))
    s1_segs.append(("s1_env", [mood_m]))

    # S2: explicit CAUS/EFF prefixes + class echo + orthogonal polarity + tactical readback
    c_nd = doc.nodes[doc.cause_idx]
    e_nd = doc.nodes[doc.eff_idx]
    cc_w = sv.w(CAUSAL_CONNS[doc.causal_conn])
    ec_w = sv.w("therefore" if doc.eff_conn == 1 else "then")
    c_root = sv.w(AXIS_LOOKUP["landmark"][0][c_nd.landmark])
    e_root = sv.w(AXIS_LOOKUP["landmark"][0][e_nd.landmark])
    cv_root = sv.w(AXIS_LOOKUP["verb"][0][c_nd.verb])
    chg_root = sv.w("change")

    c_t_m = GRAMMAR_MARKERS[TENSE_KEYS[doc.cause_tense]][0]
    e_t_m = GRAMMAR_MARKERS[TENSE_KEYS[doc.eff_tense]][0]
    c_vb_aff = [c_t_m] + ([_NEG_M] if doc.cause_neg else [])
    e_vb_aff = [e_t_m] + ([_NEG_M] if doc.eff_neg else [])

    s2_cause = (
        [_glue(c_root, [], [_CAUS_PFX]), _class_echo_for(c_root), _pol_token(doc.cause_neg)]
        + _split_hiatus(_glue(cv_root, c_vb_aff))
    )
    s2_eff = (
        [ec_w, _glue(e_root, [], [_EFF_PFX]), _class_echo_for(e_root), _pol_token(doc.eff_neg)]
        + _split_hiatus(_glue(chg_root, e_vb_aff))
    )
    s2_rb = [
        RADIO_RB,
        _glue(c_root, [], [_CAUS_PFX]),
        _class_echo_for(c_root),
        _pol_token(doc.cause_neg),
        *_split_hiatus(_glue(cv_root, c_vb_aff)),
        _glue(e_root, [], [_EFF_PFX]),
        _class_echo_for(e_root),
        _pol_token(doc.eff_neg),
        *_split_hiatus(_glue(chg_root, e_vb_aff)),
    ]
    s2_segs: List[Tuple[str, List[str]]] = [
        ("s2_conn", [cc_w]),
        ("s2_cause", s2_cause),
        ("s2_eff", s2_eff),
        ("s2_rb", s2_rb),
    ]

    # S3: explicit CAUS/COND & TGT prefixes + class echo + orthogonal polarity + full readback
    cd_nd = doc.nodes[doc.cond_idx]
    tg_nd = doc.nodes[doc.tgt_idx]
    cd_root = sv.w(AXIS_LOOKUP["landmark"][0][cd_nd.landmark])
    tg_root = sv.w(AXIS_LOOKUP["landmark"][0][tg_nd.landmark])
    cadj_root = sv.w(COND_ADJS[doc.cond_adj])
    go_root = sv.w("go")
    tpos_w = sv.w(AXIS_LOOKUP["position"][0][tg_nd.position])
    tdist_w = sv.w(AXIS_LOOKUP["distance"][0][tg_nd.distance])

    go_aff = [_MOOD_IMP] + ([_NEG_M] if doc.act_neg else [])
    s3_cond = (
        [sv.w("if"), _glue(cd_root, [], [_CAUS_PFX]), _class_echo_for(cd_root), _pol_token(doc.cond_neg)]
        + _split_hiatus(_glue(cadj_root, [_NEG_M] if doc.cond_neg else []))
    )
    s3_act = (
        [_glue(tg_root, [], [_TGT_PFX]), _class_echo_for(tg_root), _pol_token(doc.act_neg)]
        + _split_hiatus(_glue(go_root, go_aff))
        + [tpos_w, tdist_w]
    )
    s3_rb = [
        RADIO_RB,
        _glue(cd_root, [], [_CAUS_PFX]),
        _class_echo_for(cd_root),
        _pol_token(doc.cond_neg),
        *_split_hiatus(_glue(cadj_root, [_NEG_M] if doc.cond_neg else [])),
        _glue(tg_root, [], [_TGT_PFX]),
        _class_echo_for(tg_root),
        _pol_token(doc.act_neg),
        *_split_hiatus(_glue(go_root, go_aff)),
    ]
    s3_segs: List[Tuple[str, List[str]]] = [
        ("s3_cond", s3_cond),
        ("s3_act", s3_act),
        ("s3_rb", s3_rb),
    ]

    # S4 Q & A (do NOT leak s2_eff_neg, s3_cond_neg, or node_polarity!)
    if doc.q_type == 0:
        ch_nd = doc.nodes[doc.q_arg_idx]
        pr_nd = doc.nodes[doc.q_arg_idx - 1]
        ch_root = sv.w(AXIS_LOOKUP["landmark"][0][ch_nd.landmark])
        pr_root = sv.w(AXIS_LOOKUP["landmark"][0][pr_nd.landmark])
        q_w = _split_hiatus(_glue(ch_root, [_MOOD_Q])) + [sv.w(REL_WORDS[pr_nd.rel_dir]), _MOOD_Q]
        a_w = [pr_root, sv.w(AXIS_LOOKUP["size"][0][pr_nd.size])]
        if pr_nd.color:
            a_w.append(sv.w(AXIS_LOOKUP["color"][0][pr_nd.color - 1]))
    elif doc.q_type == 1:
        q_w = [
            _glue(e_root, [], [_EFF_PFX]),
            *_split_hiatus(_glue(sv.w("why"), [_MOOD_Q])),
            _MOOD_Q,
        ]
        a_w = [
            _glue(c_root, [], [_CAUS_PFX]),
            _pol_token(doc.cause_neg),
            *_split_hiatus(_glue(cv_root, [_NEG_M] if doc.cause_neg else [])),
        ]
    else:
        q_w = [
            _glue(cd_root, [], [_CAUS_PFX]),
            _glue(tg_root, [], [_TGT_PFX]),
            *_split_hiatus(_glue(go_root, [GRAMMAR_MARKERS["FUT"][0], _MOOD_Q])),
            _MOOD_Q,
        ]
        a_aff = [GRAMMAR_MARKERS["FUT"][0]] + ([_NEG_M] if doc.act_neg else [])
        a_w = [
            _glue(tg_root, [], [_TGT_PFX]),
            _pol_token(doc.act_neg),
            *_split_hiatus(_glue(go_root, a_aff)),
            tpos_w,
            tdist_w,
        ]

    return [
        s1_segs,
        s2_segs,
        s3_segs,
        [("s4_q", q_w)],
        [("s4_a", a_w)],
    ]

def render_radio_doc(sv: SyntaxVocab, doc: RecDoc) -> List[List[str]]:
    """Render RecDoc in Compact-R (prefix/suffix + orthogonal polarity + class echo + readback)."""
    return [[w for _, ws in c for w in ws] for c in _build_compact_radio_segments(sv, doc)]

def strip_radio_to_compact(sv: SyntaxVocab, radio_clauses: List[List[str]]) -> List[List[str]]:
    """Losslessly convert Compact-R back into exact Compact AlphaLang v2."""
    time_set = {sv.w(w) for w in AXIS_LOOKUP["time"][0]}
    lm_set = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    vb_set = {sv.w(w) for w in AXIS_LOOKUP["verb"][0]}
    then_w = sv.w("then")
    chg_w = sv.w("change")

    r1, r2, r3, rq, ra = radio_clauses

    # S1: strip explicit mood bracket, control/class tokens, reglue hiatus, drop zero-marked defaults
    r1_core = r1[1:-1] if len(r1) >= 2 and r1[0] in (_MOOD_DECL, _MOOD_Q, _MOOD_IMP) else r1
    s1_raw = _reglue_compact_tokens(r1_core)
    s1_out: List[str] = []
    for wi, w in enumerate(s1_raw):
        _, root, _ = split_word_parts(w)
        if wi == 0 and root in time_set:
            s1_out.append(_strip_default_suffix(w, _PRES_M))
        elif root in lm_set:
            s1_out.append(_strip_default_suffix(w, _SG_M))
        elif root in vb_set:
            s1_out.append(_strip_default_suffix(w, _REL11_M))
        else:
            s1_out.append(w)

    # S2: drop readback from RADIO_RB onwards, strip explicit 'then' & default PRES
    r2_body = r2[: r2.index(RADIO_RB)] if RADIO_RB in r2 else r2
    s2_raw = _reglue_compact_tokens(r2_body)
    s2_out: List[str] = []
    for w in s2_raw:
        if w == then_w:
            continue
        _, root, _ = split_word_parts(w)
        if root in vb_set or root == chg_w:
            s2_out.append(_strip_default_suffix(w, _PRES_M))
        else:
            s2_out.append(w)

    # S3: drop readback from RADIO_RB onwards
    r3_body = r3[: r3.index(RADIO_RB)] if RADIO_RB in r3 else r3
    s3_out = _reglue_compact_tokens(r3_body)

    # Q: strip trailing mood echo
    rq_core = rq[:-1] if rq and rq[-1] == _MOOD_Q else rq
    q_out = _reglue_compact_tokens(rq_core)

    # A: strip polarity token & reglue
    a_out = _reglue_compact_tokens(ra)
    return [s1_out, s2_out, s3_out, q_out, a_out]

def strip_radio_to_v1(sv: SyntaxVocab, radio_clauses: List[List[str]]) -> List[List[str]]:
    """Losslessly convert Compact-R -> Compact v2 -> Simplified AlphaLang v1."""
    c2 = strip_radio_to_compact(sv, radio_clauses)
    _, v1_al, _ = translate_compact_to_simplified(sv, c2)
    return v1_al

# ---------------------------------------------------------------------------
# Simple-R (radio dialect built directly on analytic Simple v1)
# ---------------------------------------------------------------------------
def _build_simple_radio_segments(
    sv: SyntaxVocab, doc: RecDoc
) -> List[List[Tuple[str, List[str]]]]:
    v1_clauses, _ = render_rec_doc(sv, doc)
    s1_v1, _, _, q_v1, _ = v1_clauses
    mood_m = GRAMMAR_MARKERS[MOOD_KEYS[doc.mood]][0]
    which_w = sv.w("which")

    # S1: explicit DECL/Q/IMP bracket + orthogonal polarity/voice before each node verb
    # Find env slice up to first landmark in s1_v1
    lm_set = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    first_lm = next(i for i, w in enumerate(s1_v1) if w in lm_set)
    env_w: List[str] = list(s1_v1[:first_lm])
    if doc.mood == 0:
        env_w = [_MOOD_DECL] + env_w

    s1_segs: List[Tuple[str, List[str]]] = [("s1_env", env_w)]
    pos = first_lm
    for k, nd in enumerate(doc.nodes):
        # Slice node chunk up to and including trailing rel word (if k < depth-1)
        rel_idx = s1_v1.index(which_w, pos)
        vb_w = sv.w(AXIS_LOOKUP["verb"][0][nd.verb])
        # Move from 'which' -> [arity] [PASS?] [NEG?] [verb] [pos] [dist] [rel?]
        cur = rel_idx + 2  # past 'which' + arity
        pre_vb = s1_v1[pos : cur]
        node_tail: List[str] = []
        if nd.voice:
            cur += 1  # PASS
        if nd.polarity:
            cur += 1  # NEG
        node_tail.extend([_voice_token(nd.voice), _pol_token(nd.polarity)])
        if nd.voice:
            node_tail.append(GRAMMAR_MARKERS["PASS"][0])
        if nd.polarity:
            node_tail.append(_NEG_M)
        end_cur = cur + 3 + (1 if k < doc.depth - 1 else 0)
        assert s1_v1[cur] == vb_w
        s1_segs.append((f"s1_n{k}", pre_vb + node_tail + s1_v1[cur:end_cur]))
        pos = end_cur
    s1_segs.append(("s1_env", [mood_m]))

    # S2: analytic Simple v1 order + role tags + class echo + orthogonal polarity + readback
    c_nd = doc.nodes[doc.cause_idx]
    e_nd = doc.nodes[doc.eff_idx]
    c_root = sv.w(AXIS_LOOKUP["landmark"][0][c_nd.landmark])
    e_root = sv.w(AXIS_LOOKUP["landmark"][0][e_nd.landmark])
    cv_w = sv.w(AXIS_LOOKUP["verb"][0][c_nd.verb])
    chg_w = sv.w("change")
    cc_w = sv.w(CAUSAL_CONNS[doc.causal_conn])
    ec_w = sv.w("therefore" if doc.eff_conn == 1 else "then")
    ct_m = GRAMMAR_MARKERS[TENSE_KEYS[doc.cause_tense]][0]
    et_m = GRAMMAR_MARKERS[TENSE_KEYS[doc.eff_tense]][0]

    s2_cause = [_CAUS_PFX, c_root, _class_echo_for(c_root), ct_m, _pol_token(doc.cause_neg)]
    if doc.cause_neg:
        s2_cause.append(_NEG_M)
    s2_cause.append(cv_w)

    s2_eff = [ec_w, _EFF_PFX, e_root, _class_echo_for(e_root), et_m, _pol_token(doc.eff_neg)]
    if doc.eff_neg:
        s2_eff.append(_NEG_M)
    s2_eff.append(chg_w)

    s2_rb = [
        RADIO_RB,
        _CAUS_PFX, c_root, _class_echo_for(c_root), _pol_token(doc.cause_neg), cv_w,
        _EFF_PFX, e_root, _class_echo_for(e_root), _pol_token(doc.eff_neg), chg_w,
    ]
    s2_segs: List[Tuple[str, List[str]]] = [
        ("s2_conn", [cc_w]),
        ("s2_cause", s2_cause),
        ("s2_eff", s2_eff),
        ("s2_rb", s2_rb),
    ]

    # S3: analytic Simple v1 order + role tags + class echo + orthogonal polarity + readback
    cd_nd = doc.nodes[doc.cond_idx]
    tg_nd = doc.nodes[doc.tgt_idx]
    cd_root = sv.w(AXIS_LOOKUP["landmark"][0][cd_nd.landmark])
    tg_root = sv.w(AXIS_LOOKUP["landmark"][0][tg_nd.landmark])
    cadj_w = sv.w(COND_ADJS[doc.cond_adj])
    go_w = sv.w("go")
    tpos_w = sv.w(AXIS_LOOKUP["position"][0][tg_nd.position])
    tdist_w = sv.w(AXIS_LOOKUP["distance"][0][tg_nd.distance])

    s3_cond = [sv.w("if"), _CAUS_PFX, cd_root, _class_echo_for(cd_root), _PRES_M, _pol_token(doc.cond_neg)]
    if doc.cond_neg:
        s3_cond.append(_NEG_M)
    s3_cond.extend([sv.w("be"), cadj_w])

    s3_act = [sv.w("then"), _MOOD_IMP, _pol_token(doc.act_neg)]
    if doc.act_neg:
        s3_act.append(_NEG_M)
    s3_act.extend([go_w, sv.w("to"), _TGT_PFX, tg_root, _class_echo_for(tg_root), tpos_w, tdist_w])

    s3_rb = [
        RADIO_RB,
        _CAUS_PFX, cd_root, _class_echo_for(cd_root), _pol_token(doc.cond_neg), cadj_w,
        _TGT_PFX, tg_root, _class_echo_for(tg_root), _pol_token(doc.act_neg), _MOOD_IMP, go_w,
    ]
    s3_segs: List[Tuple[str, List[str]]] = [
        ("s3_cond", s3_cond),
        ("s3_act", s3_act),
        ("s3_rb", s3_rb),
    ]

    # S4 Q & A (same non-leaking contract as Simple v1)
    q_w = list(q_v1) + [_MOOD_Q]
    if doc.q_type == 0:
        pr_nd = doc.nodes[doc.q_arg_idx - 1]
        pr_root = sv.w(AXIS_LOOKUP["landmark"][0][pr_nd.landmark])
        a_w = [_PRES_M, pr_root, _class_echo_for(pr_root), sv.w(AXIS_LOOKUP["size"][0][pr_nd.size])]
        if pr_nd.color:
            a_w.append(sv.w(AXIS_LOOKUP["color"][0][pr_nd.color - 1]))
    elif doc.q_type == 1:
        a_w = [sv.w("because"), _CAUS_PFX, c_root, _class_echo_for(c_root), _pol_token(doc.cause_neg)]
        if doc.cause_neg:
            a_w.append(_NEG_M)
        a_w.append(cv_w)
    else:
        a_w = [GRAMMAR_MARKERS["FUT"][0], _pol_token(doc.act_neg)]
        if doc.act_neg:
            a_w.append(_NEG_M)
        a_w.extend([go_w, sv.w("to"), _TGT_PFX, tg_root, _class_echo_for(tg_root), tpos_w, tdist_w])

    return [
        s1_segs,
        s2_segs,
        s3_segs,
        [("s4_q", q_w)],
        [("s4_a", a_w)],
    ]

def render_simple_radio_doc(sv: SyntaxVocab, doc: RecDoc) -> List[List[str]]:
    """Render RecDoc in Simple-R (analytic Simple v1 + heavy-noise radio redundancy)."""
    return [[w for _, ws in c for w in ws] for c in _build_simple_radio_segments(sv, doc)]

def strip_simple_radio_to_v1(radio_clauses: List[List[str]]) -> List[List[str]]:
    """Losslessly convert Simple-R back into exact Simplified AlphaLang v1."""
    r1, r2, r3, rq, ra = radio_clauses

    r1_mid = r1[1:-1] if r1 and r1[0] == _MOOD_DECL else (r1[:-1] if r1 else r1)
    s1_out = [w for w in r1_mid if w not in _STRIP_CTRL_ALL]

    r2_body = r2[: r2.index(RADIO_RB)] if RADIO_RB in r2 else r2
    s2_out = [
        w for w in r2_body
        if w not in _STRIP_CTRL_POL and w not in _STRIP_ROLE_SIMPLE and not _is_class_echo(w)
    ]

    r3_body = r3[: r3.index(RADIO_RB)] if RADIO_RB in r3 else r3
    s3_out = [
        w for w in r3_body
        if w not in _STRIP_CTRL_POL and w not in _STRIP_ROLE_SIMPLE and not _is_class_echo(w)
    ]

    q_out = rq[:-1] if rq and rq[-1] == _MOOD_Q else list(rq)
    a_out = [
        w for w in ra
        if w not in _STRIP_CTRL_POL and w not in _STRIP_ROLE_SIMPLE and not _is_class_echo(w)
    ]
    return [s1_out, s2_out, s3_out, q_out, a_out]

# ---------------------------------------------------------------------------
# Encoding, packing & span tracking (shared by Compact-R and Simple-R)
# ---------------------------------------------------------------------------
def _encode_segments(
    sv: SyntaxVocab,
    doc: RecDoc,
    clause_segs: List[List[Tuple[str, List[str]]]],
    max_seq_len: int,
    variant: str,
) -> Tuple[List[int], List[int], List[bool], int, Dict[str, List[Tuple[int, int]]]]:
    lm_set: Set[str] = {sv.w(w) for w in AXIS_LOOKUP["landmark"][0]}
    which_w = sv.w("which")
    ids: List[int] = []
    sep_pos: List[int] = []
    node_pos: List[int] = []
    spans: Dict[str, List[Tuple[int, int]]] = {}
    word_count = 0

    for ci, segs in enumerate(clause_segs):
        sep_pos.append(len(ids))
        ids.append(CLAUSE_SEP_TOK)
        first_in_clause = True
        s3_start = len(ids)

        for part_name, words in segs:
            if not words:
                continue
            seg_start = len(ids)
            for w in words:
                if not first_in_clause:
                    ids.append(SPACE_TOK)
                first_in_clause = False
                word_count += 1
                if ci == 0:
                    if variant == "simple":
                        if w == which_w:
                            node_pos.append(len(ids))
                    elif w not in RADIO_CONTROL_TOKENS and not _is_class_echo(w) and w not in (_MOOD_DECL, _MOOD_Q, _MOOD_IMP):
                        _, root, _ = split_word_parts(w)
                        if root in lm_set:
                            node_pos.append(len(ids))
                for syl in parse_syllables(w):
                    ids.append(SYL_TO_ID[syl])
            spans.setdefault(part_name, []).append((seg_start, len(ids)))

        if ci == 2:
            spans["s3_all"] = [(s3_start, len(ids))]

    if len(node_pos) != doc.depth:
        raise RuntimeError(
            f"Expected {doc.depth} node anchors in {variant}-R S1, got {len(node_pos)}."
        )
    if len(ids) > max_seq_len:
        raise ValueError(
            f"{variant}-R doc length {len(ids)} ({word_count} words) exceeds max_seq_len={max_seq_len}."
        )
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))

    node_anchors = node_pos + [0] * (MAX_DEPTH - doc.depth)
    node_mask = [k < doc.depth for k in range(MAX_DEPTH)]
    anchors = [sep_pos[0], *node_anchors, sep_pos[1], sep_pos[2], sep_pos[3], sep_pos[4]]
    return ids, anchors, node_mask, word_count, spans

def pack_radio_docs(
    sv: SyntaxVocab,
    docs: List[RecDoc],
    max_seq_len: int,
    variant: str = "compact",
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Dict[str, torch.Tensor],
    List[int],
    List[Dict[str, List[Tuple[int, int]]]],
]:
    seqs: List[List[int]] = []
    ancs: List[List[int]] = []
    masks: List[List[bool]] = []
    wcs: List[int] = []
    spans_all: List[Dict[str, List[Tuple[int, int]]]] = []

    env_l: Dict[str, List[int]] = {k: [] for k, _ in ENV_HEAD_SPECS}
    node_l: Dict[str, List[List[int]]] = {k: [] for k, _ in NODE_HEAD_SPECS}
    s2_l: Dict[str, List[int]] = {k: [] for k, _ in S2_HEAD_SPECS}
    s3_l: Dict[str, List[int]] = {k: [] for k, _ in S3_HEAD_SPECS}
    q_l: Dict[str, List[int]] = {k: [] for k, _ in Q_HEAD_SPECS}
    a_l: Dict[str, List[int]] = {k: [] for k, _ in A_HEAD_SPECS}

    for doc in docs:
        segs = (
            _build_simple_radio_segments(sv, doc)
            if variant == "simple"
            else _build_compact_radio_segments(sv, doc)
        )
        ids, anc, nmask, wc, sp = _encode_segments(sv, doc, segs, max_seq_len, variant)
        seqs.append(ids)
        ancs.append(anc)
        masks.append(nmask)
        wcs.append(wc)
        spans_all.append(sp)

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
        spans_all,
    )

def generate_radio_dataset(
    sv: SyntaxVocab,
    n: int,
    max_seq_len: int,
    variant: str = "compact",
    fixed_depth: int | None = None,
):
    docs = [sample_rec_doc(depth=fixed_depth) for _ in range(n)]
    x, anc, nm, y, wc, sp = pack_radio_docs(sv, docs, max_seq_len, variant=variant)
    return x, anc, nm, y, wc, docs, sp

# ---------------------------------------------------------------------------
# True left-shift corruption operators (zero PAD-hole or double-space leak)
# ---------------------------------------------------------------------------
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

def _cleanup_and_compact(
    tok_ids: torch.Tensor, anchor_pos: torch.Tensor, keep1: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    toks, ancs = _compact_keep(tok_ids, anchor_pos, keep1)
    # Collapse repeated / leading spaces after deleted words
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
    return _cleanup_and_compact(tok_ids, anchor_pos, non_pad & (~drop_mask))

def apply_word_deletion(
    tok_ids: torch.Tensor,
    anchor_pos: torch.Tensor,
    word_drop_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Delete random whole words (all syllables in a word together) and shift left."""
    if word_drop_prob <= 0.0:
        return tok_ids, anchor_pos
    B, L = tok_ids.shape
    is_bound = (tok_ids == SPACE_TOK) | (tok_ids == CLAUSE_SEP_TOK) | (tok_ids == PAD_TOK)
    word_id = is_bound.long().cumsum(dim=1)
    drop_w = torch.rand((B, L + 1), device=tok_ids.device) < word_drop_prob
    drop_tok = (~is_bound) & drop_w.gather(1, word_id)
    return _cleanup_and_compact(tok_ids, anchor_pos, (tok_ids != PAD_TOK) & (~drop_tok))

def apply_burst_deletion(
    tok_ids: torch.Tensor,
    anchor_pos: torch.Tensor,
    burst_frac: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Delete one random contiguous static burst inside each passage (keeping CLAUSE_SEP_TOK)."""
    if burst_frac <= 0.0:
        return tok_ids, anchor_pos
    B, L = tok_ids.shape
    lengths = (tok_ids != PAD_TOK).long().sum(dim=1).clamp(min=1)
    span_lens = (lengths.float() * burst_frac).long().clamp(min=1)
    max_start = (lengths - span_lens).clamp(min=0)
    starts = (torch.rand((B,), device=tok_ids.device) * (max_start.float() + 1.0)).long()
    starts = torch.minimum(starts, max_start)
    ends = starts + span_lens

    pos = torch.arange(L, device=tok_ids.device).unsqueeze(0)
    in_burst = (pos >= starts.unsqueeze(1)) & (pos < ends.unsqueeze(1))
    non_pad = tok_ids != PAD_TOK
    droppable = non_pad & (tok_ids != CLAUSE_SEP_TOK)
    return _cleanup_and_compact(tok_ids, anchor_pos, non_pad & (~(in_burst & droppable)))

def apply_part_deletion(
    tok_ids: torch.Tensor,
    anchor_pos: torch.Tensor,
    part_spans_batch: List[Dict[str, List[Tuple[int, int]]]],
    part_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Delete all spans belonging to `part_name` (keeping CLAUSE_SEP_TOK) and shift left."""
    B, L = tok_ids.shape
    drop = torch.zeros((B, L), dtype=torch.bool, device=tok_ids.device)
    for b, sp_map in enumerate(part_spans_batch):
        for s_i, e_i in sp_map.get(part_name, []):
            if e_i > s_i:
                drop[b, s_i : min(e_i, L)] = True
    non_pad = tok_ids != PAD_TOK
    droppable = non_pad & (tok_ids != CLAUSE_SEP_TOK)
    return _cleanup_and_compact(tok_ids, anchor_pos, non_pad & (~(drop & droppable)))

def measure_radio_stats(sv: SyntaxVocab, docs: List[RecDoc]) -> Dict[str, float]:
    v2_w = v1_w = cr_w = sr_w = 0
    v2_s = v1_s = cr_s = sr_s = 0
    v2_3v = cr_3v = sr_3v = seam_3v = 0
    rt_cr_v2 = rt_cr_v1 = rt_sr_v1 = 0

    for doc in docs:
        v1_al, _ = render_rec_doc(sv, doc)
        v2_al, _ = compress_doc(sv, doc)
        cr_al = render_radio_doc(sv, doc)
        sr_al = render_simple_radio_doc(sv, doc)

        if strip_radio_to_compact(sv, cr_al) == v2_al:
            rt_cr_v2 += 1
        if strip_radio_to_v1(sv, cr_al) == v1_al:
            rt_cr_v1 += 1
        if strip_simple_radio_to_v1(sr_al) == v1_al:
            rt_sr_v1 += 1

        fv1 = [w for c in v1_al for w in c]
        fv2 = [w for c in v2_al for w in c]
        fcr = [w for c in cr_al for w in c]
        fsr = [w for c in sr_al for w in c]
        v1_w += len(fv1)
        v2_w += len(fv2)
        cr_w += len(fcr)
        sr_w += len(fsr)
        v1_s += sum(len(parse_syllables(w)) for w in fv1)
        v2_s += sum(len(parse_syllables(w)) for w in fv2)
        cr_s += sum(len(parse_syllables(w)) for w in fcr)
        sr_s += sum(len(parse_syllables(w)) for w in fsr)
        v2_3v += sum(1 for w in fv2 if _has_3vowels(w))
        sr_3v += sum(1 for w in fsr if _has_3vowels(w))
        for w in fcr:
            if _has_3vowels(w):
                cr_3v += 1
                if w not in RADIO_CONTROL_TOKENS and split_word_parts(w)[2]:
                    seam_3v += 1

    n = max(1, len(docs))
    return {
        "v2_w": v2_w / n,
        "v1_w": v1_w / n,
        "cr_w": cr_w / n,
        "sr_w": sr_w / n,
        "v2_s": v2_s / n,
        "v1_s": v1_s / n,
        "cr_s": cr_s / n,
        "sr_s": sr_s / n,
        "cr_ratio_v2": cr_w / max(1, v2_w),
        "sr_ratio_v1": sr_w / max(1, v1_w),
        "rt_cr_v2": rt_cr_v2 / n,
        "rt_cr_v1": rt_cr_v1 / n,
        "rt_sr_v1": rt_sr_v1 / n,
        "v2_3v": float(v2_3v),
        "cr_3v": float(cr_3v),
        "sr_3v": float(sr_3v),
        "seam_3v": float(seam_3v),
    }