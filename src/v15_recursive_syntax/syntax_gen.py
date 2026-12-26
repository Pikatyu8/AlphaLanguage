import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from src.core.config import Lexicon2KConfig, RecursiveSyntaxConfig
from src.v9_lexicon2k.build_lexicon import load_lexicon_2k
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    PAD_TOK,
    SPACE_TOK,
    SYL_TO_ID,
    SYL_VOCAB_SIZE,
    TENSE_KEYS,
    parse_syllables,
)
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP, MOOD_KEYS, AmbientLexicon, load_ambient_lexicon

CLAUSE_SEP_TOK = SYL_VOCAB_SIZE       # 35
REC_VOCAB_SIZE = SYL_VOCAB_SIZE + 1   # 36

MAX_DEPTH = 4
MIN_DEPTH = 2

REL_WORDS = ["from", "to", "between"]          # 0=from, 1=to, 2=between, 3=END
CAUSAL_CONNS = ["because", "when", "although", "after"]
EFF_CONNS = ["then", "therefore"]
Q_TYPES = ["PARENT", "CAUSE", "COND_GO"]
COND_ADJS = ["hot", "warm", "cool", "cold", "bright", "dark", "pale", "soft", "sharp"]

REQUIRED_SYNTAX_WORDS = [
    "which", "because", "when", "although", "after", "then", "therefore",
    "if", "be", "go", "to", "from", "between", "where", "why", "change",
]

# Structured multi-head specification (65 tasks total per depth-4 passage)
ENV_HEAD_SPECS: List[Tuple[str, int]] = [
    ("depth", 3),  # 0->depth 2, 1->depth 3, 2->depth 4
    ("mood", len(MOOD_KEYS)),
    ("tense", len(TENSE_KEYS)),
    ("time", len(AXIS_LOOKUP["time"][0])),
    ("weather", len(AXIS_LOOKUP["weather"][0])),
    ("temperature", len(AXIS_LOOKUP["temperature"][0])),
    ("light", len(AXIS_LOOKUP["light"][0])),
]

NODE_HEAD_SPECS: List[Tuple[str, int]] = [
    ("landmark", len(AXIS_LOOKUP["landmark"][0])),
    ("number", len(NUMBER_KEYS)),
    ("size", len(AXIS_LOOKUP["size"][0])),
    ("color", len(AXIS_LOOKUP["color"][0]) + 1),  # 0=<none>
    ("arity", len(ARITY_KEYS)),
    ("voice", 2),
    ("polarity", 2),
    ("verb", len(AXIS_LOOKUP["verb"][0])),
    ("position", len(AXIS_LOOKUP["position"][0])),
    ("distance", len(AXIS_LOOKUP["distance"][0])),
    ("rel_dir", 4),  # 0=from, 1=to, 2=between, 3=END
]

S2_HEAD_SPECS: List[Tuple[str, int]] = [
    ("causal_conn", len(CAUSAL_CONNS)),
    ("eff_conn", len(EFF_CONNS)),
    ("cause_idx", MAX_DEPTH),
    ("eff_idx", MAX_DEPTH),
    ("cause_neg", 2),
    ("eff_neg", 2),
]

S3_HEAD_SPECS: List[Tuple[str, int]] = [
    ("cond_idx", MAX_DEPTH),
    ("cond_neg", 2),
    ("act_neg", 2),
    ("tgt_idx", MAX_DEPTH),
]

Q_HEAD_SPECS: List[Tuple[str, int]] = [
    ("q_type", len(Q_TYPES)),
    ("q_arg_idx", MAX_DEPTH),
]

A_HEAD_SPECS: List[Tuple[str, int]] = [
    ("ans_kind", len(AXIS_LOOKUP["landmark"][0])),
    ("ans_pol", 2),
]

ENV_HEAD_DIMS = dict(ENV_HEAD_SPECS)
NODE_HEAD_DIMS = dict(NODE_HEAD_SPECS)
S2_HEAD_DIMS = dict(S2_HEAD_SPECS)
S3_HEAD_DIMS = dict(S3_HEAD_SPECS)
Q_HEAD_DIMS = dict(Q_HEAD_SPECS)
A_HEAD_DIMS = dict(A_HEAD_SPECS)


@dataclass
class SyntaxVocab:
    amb: AmbientLexicon
    extra: Dict[str, str]

    def w(self, english: str) -> str:
        if english in self.extra:
            return self.extra[english]
        return self.amb.word_for(english)


@dataclass
class RecNode:
    landmark: int
    number: int
    size: int
    color: int      # 0 = omitted
    arity: int
    voice: int
    polarity: int
    verb: int
    position: int
    distance: int
    rel_dir: int    # 0=from, 1=to, 2=between, 3=END


@dataclass
class RecDoc:
    depth: int
    mood: int
    tense: int
    time: int
    weather: int
    humidity: int   # 0 = omitted
    temperature: int
    temp_nom: int
    light: int
    light_adv: int
    atmosphere: int # 0 = omitted
    nodes: List[RecNode]
    # S2: Causal / temporal embedded clause
    causal_conn: int
    eff_conn: int
    cause_idx: int
    eff_idx: int
    cause_tense: int
    eff_tense: int
    cause_neg: int
    eff_neg: int
    # S3: Conditional rule
    cond_idx: int
    cond_adj: int
    cond_neg: int
    act_neg: int
    tgt_idx: int
    # S4: Question & Answer
    q_type: int
    q_arg_idx: int
    ans_kind: int
    ans_pol: int


def load_syntax_vocab(lex_cfg: Lexicon2KConfig | None = None) -> SyntaxVocab:
    cfg = lex_cfg if lex_cfg is not None else Lexicon2KConfig()
    amb = load_ambient_lexicon(cfg)
    by_en = {e.english: e.word for e in load_lexicon_2k(cfg)}
    missing = [w for w in REQUIRED_SYNTAX_WORDS if w not in by_en]
    if missing:
        raise KeyError(f"Missing recursive-syntax word(s) in '{cfg.wiki_json}': {missing}")
    extra = {w: by_en[w] for w in REQUIRED_SYNTAX_WORDS}
    return SyntaxVocab(amb=amb, extra=extra)


def _node_kind_word(sv: SyntaxVocab, node: RecNode) -> str:
    return sv.w(AXIS_LOOKUP["landmark"][0][node.landmark])


def _append_opt(
    al: List[str], en: List[str], sv: SyntaxVocab, axis: str, idx: int
):
    words, omit, adj_set = AXIS_LOOKUP[axis]
    if omit:
        if idx == 0:
            return
        w_en = words[idx - 1]
    else:
        w_en = words[idx]
    al.append(sv.w(w_en))
    en.append(w_en)
    if w_en in adj_set:
        al.append(GRAMMAR_MARKERS["ADJ"][0])
        en.append("ADJ")


def _compute_qa_answer(doc: RecDoc) -> Tuple[int, int]:
    if doc.q_type == 0:  # PARENT of node q_arg_idx (1..depth-1)
        parent = doc.nodes[doc.q_arg_idx - 1]
        return parent.landmark, 0
    if doc.q_type == 1:  # CAUSE of eff_idx
        return doc.nodes[doc.cause_idx].landmark, doc.cause_neg
    # q_type == 2: COND_GO
    return doc.nodes[doc.tgt_idx].landmark, doc.act_neg


def sample_rec_doc(depth: int | None = None) -> RecDoc:
    if depth is None:
        depth = random.choices([2, 3, 4], weights=[15, 30, 55], k=1)[0]

    lm_ids = random.sample(range(len(AXIS_LOOKUP["landmark"][0])), depth)
    nodes: List[RecNode] = []
    for k in range(depth):
        col = 0 if random.random() < 0.25 else random.randint(1, len(AXIS_LOOKUP["color"][0]))
        rel = random.randrange(len(REL_WORDS)) if k < depth - 1 else 3
        nodes.append(
            RecNode(
                landmark=lm_ids[k],
                number=random.randrange(len(NUMBER_KEYS)),
                size=random.randrange(len(AXIS_LOOKUP["size"][0])),
                color=col,
                arity=random.randrange(len(ARITY_KEYS)),
                voice=random.randrange(2),
                polarity=random.randrange(2),
                verb=random.randrange(len(AXIS_LOOKUP["verb"][0])),
                position=random.randrange(len(AXIS_LOOKUP["position"][0])),
                distance=random.randrange(len(AXIS_LOOKUP["distance"][0])),
                rel_dir=rel,
            )
        )

    cause_idx, eff_idx = random.sample(range(depth), 2)
    cond_idx, tgt_idx = random.sample(range(depth), 2)
    q_type = random.randrange(len(Q_TYPES))
    if q_type == 0:
        q_arg_idx = random.randint(1, depth - 1)
    elif q_type == 1:
        q_arg_idx = eff_idx
    else:
        q_arg_idx = tgt_idx

    hum = 0 if random.random() < 0.4 else random.randint(1, len(AXIS_LOOKUP["humidity"][0]))
    atmo = 0 if random.random() < 0.4 else random.randint(1, len(AXIS_LOOKUP["atmosphere"][0]))

    doc = RecDoc(
        depth=depth,
        mood=random.randrange(len(MOOD_KEYS)),
        tense=random.randrange(len(TENSE_KEYS)),
        time=random.randrange(len(AXIS_LOOKUP["time"][0])),
        weather=random.randrange(len(AXIS_LOOKUP["weather"][0])),
        humidity=hum,
        temperature=random.randrange(len(AXIS_LOOKUP["temperature"][0])),
        temp_nom=random.randrange(2),
        light=random.randrange(len(AXIS_LOOKUP["light"][0])),
        light_adv=random.randrange(2),
        atmosphere=atmo,
        nodes=nodes,
        causal_conn=random.randrange(len(CAUSAL_CONNS)),
        eff_conn=random.randrange(len(EFF_CONNS)),
        cause_idx=cause_idx,
        eff_idx=eff_idx,
        cause_tense=random.randrange(len(TENSE_KEYS)),
        eff_tense=random.randrange(len(TENSE_KEYS)),
        cause_neg=random.randrange(2),
        eff_neg=random.randrange(2),
        cond_idx=cond_idx,
        cond_adj=random.randrange(len(COND_ADJS)),
        cond_neg=random.randrange(2),
        act_neg=random.randrange(2),
        tgt_idx=tgt_idx,
        q_type=q_type,
        q_arg_idx=q_arg_idx,
        ans_kind=0,
        ans_pol=0,
    )
    doc.ans_kind, doc.ans_pol = _compute_qa_answer(doc)
    return doc


def render_rec_doc(
    sv: SyntaxVocab, doc: RecDoc
) -> Tuple[List[List[str]], List[List[str]]]:
    """Return 5 clauses (al_clauses, en_clauses): [S1_Recursive, S2_Causal, S3_Cond, S4_Q, S4_A]."""
    # S1: Env header + nested right-branching relative clauses (which = 'ri')
    s1_al: List[str] = []
    s1_en: List[str] = []
    mk = MOOD_KEYS[doc.mood]
    if mk != "DECL":
        s1_al.append(GRAMMAR_MARKERS[mk][0])
        s1_en.append(mk)
    tk = TENSE_KEYS[doc.tense]
    s1_al.append(GRAMMAR_MARKERS[tk][0])
    s1_en.append(tk)

    _append_opt(s1_al, s1_en, sv, "time", doc.time)
    _append_opt(s1_al, s1_en, sv, "weather", doc.weather)
    _append_opt(s1_al, s1_en, sv, "humidity", doc.humidity)
    _append_opt(s1_al, s1_en, sv, "temperature", doc.temperature)
    if doc.temp_nom:
        s1_al.append(GRAMMAR_MARKERS["NOM"][0])
        s1_en.append("NOM")
    _append_opt(s1_al, s1_en, sv, "light", doc.light)
    if doc.light_adv:
        s1_al.append(GRAMMAR_MARKERS["ADV"][0])
        s1_en.append("ADV")
    _append_opt(s1_al, s1_en, sv, "atmosphere", doc.atmosphere)

    for k, nd in enumerate(doc.nodes):
        _append_opt(s1_al, s1_en, sv, "landmark", nd.landmark)
        nk = NUMBER_KEYS[nd.number]
        s1_al.append(GRAMMAR_MARKERS[nk][0])
        s1_en.append(nk)
        _append_opt(s1_al, s1_en, sv, "size", nd.size)
        _append_opt(s1_al, s1_en, sv, "color", nd.color)

        # Embedded relative clause anchor
        s1_al.append(sv.w("which"))
        s1_en.append("which")
        ak = ARITY_KEYS[nd.arity]
        s1_al.append(GRAMMAR_MARKERS[ak][0])
        s1_en.append(ak)
        if nd.voice:
            s1_al.append(GRAMMAR_MARKERS["PASS"][0])
            s1_en.append("PASS")
        if nd.polarity:
            s1_al.append(GRAMMAR_MARKERS["NEG"][0])
            s1_en.append("NOT")
        _append_opt(s1_al, s1_en, sv, "verb", nd.verb)
        _append_opt(s1_al, s1_en, sv, "position", nd.position)
        _append_opt(s1_al, s1_en, sv, "distance", nd.distance)
        if k < doc.depth - 1:
            rw = REL_WORDS[nd.rel_dir]
            s1_al.append(sv.w(rw))
            s1_en.append(rw)

    # S2: Embedded causal / temporal clause linking two distinct nodes in the tree
    c_nd = doc.nodes[doc.cause_idx]
    e_nd = doc.nodes[doc.eff_idx]
    cc_en = CAUSAL_CONNS[doc.causal_conn]
    ec_en = EFF_CONNS[doc.eff_conn]
    ct_k = TENSE_KEYS[doc.cause_tense]
    et_k = TENSE_KEYS[doc.eff_tense]
    c_verb_en = AXIS_LOOKUP["verb"][0][c_nd.verb]

    s2_al: List[str] = [sv.w(cc_en), _node_kind_word(sv, c_nd), GRAMMAR_MARKERS[ct_k][0]]
    s2_en: List[str] = [cc_en, AXIS_LOOKUP["landmark"][0][c_nd.landmark], ct_k]
    if doc.cause_neg:
        s2_al.append(GRAMMAR_MARKERS["NEG"][0])
        s2_en.append("NOT")
    s2_al.extend([sv.w(c_verb_en), sv.w(ec_en), _node_kind_word(sv, e_nd), GRAMMAR_MARKERS[et_k][0]])
    s2_en.extend([c_verb_en, ec_en, AXIS_LOOKUP["landmark"][0][e_nd.landmark], et_k])
    if doc.eff_neg:
        s2_al.append(GRAMMAR_MARKERS["NEG"][0])
        s2_en.append("NOT")
    s2_al.append(sv.w("change"))
    s2_en.append("change")

    # S3: Conditional rule referencing nodes in the tree
    cd_nd = doc.nodes[doc.cond_idx]
    tg_nd = doc.nodes[doc.tgt_idx]
    cadj_en = COND_ADJS[doc.cond_adj]
    tpos_en = AXIS_LOOKUP["position"][0][tg_nd.position]
    tdist_en = AXIS_LOOKUP["distance"][0][tg_nd.distance]

    s3_al: List[str] = [sv.w("if"), _node_kind_word(sv, cd_nd), GRAMMAR_MARKERS["PRES"][0]]
    s3_en: List[str] = ["if", AXIS_LOOKUP["landmark"][0][cd_nd.landmark], "PRES"]
    if doc.cond_neg:
        s3_al.append(GRAMMAR_MARKERS["NEG"][0])
        s3_en.append("NOT")
    s3_al.extend([sv.w("be"), sv.w(cadj_en), sv.w("then"), GRAMMAR_MARKERS["IMP"][0]])
    s3_en.extend(["be", cadj_en, "then", "IMP"])
    if doc.act_neg:
        s3_al.append(GRAMMAR_MARKERS["NEG"][0])
        s3_en.append("NOT")
    s3_al.extend([sv.w("go"), sv.w("to"), _node_kind_word(sv, tg_nd), sv.w(tpos_en), sv.w(tdist_en)])
    s3_en.extend(["go", "to", AXIS_LOOKUP["landmark"][0][tg_nd.landmark], tpos_en, tdist_en])

    # S4: Question + Answer dialogue
    if doc.q_type == 0:
        child_nd = doc.nodes[doc.q_arg_idx]
        par_nd = doc.nodes[doc.q_arg_idx - 1]
        rw = REL_WORDS[par_nd.rel_dir]
        q_al = [GRAMMAR_MARKERS["Q"][0], GRAMMAR_MARKERS["PRES"][0], _node_kind_word(sv, child_nd), sv.w(rw), sv.w("where")]
        q_en = ["Q", "PRES", AXIS_LOOKUP["landmark"][0][child_nd.landmark], rw, "where"]
        a_al = [GRAMMAR_MARKERS["PRES"][0], _node_kind_word(sv, par_nd), sv.w(AXIS_LOOKUP["size"][0][par_nd.size])]
        a_en = ["PRES", AXIS_LOOKUP["landmark"][0][par_nd.landmark], AXIS_LOOKUP["size"][0][par_nd.size]]
        if par_nd.color:
            col_w = AXIS_LOOKUP["color"][0][par_nd.color - 1]
            a_al.append(sv.w(col_w))
            a_en.append(col_w)
    elif doc.q_type == 1:
        q_al = [GRAMMAR_MARKERS["Q"][0], sv.w("why"), GRAMMAR_MARKERS["PAST"][0], _node_kind_word(sv, e_nd), sv.w("change")]
        q_en = ["Q", "why", "PAST", AXIS_LOOKUP["landmark"][0][e_nd.landmark], "change"]
        a_al = [sv.w("because"), _node_kind_word(sv, c_nd)]
        a_en = ["because", AXIS_LOOKUP["landmark"][0][c_nd.landmark]]
        if doc.cause_neg:
            a_al.append(GRAMMAR_MARKERS["NEG"][0])
            a_en.append("NOT")
        a_al.append(sv.w(c_verb_en))
        a_en.append(c_verb_en)
    else:
        q_al = [
            GRAMMAR_MARKERS["Q"][0], sv.w("if"), _node_kind_word(sv, cd_nd),
            GRAMMAR_MARKERS["FUT"][0], sv.w("go"), sv.w("to"), _node_kind_word(sv, tg_nd),
        ]
        q_en = [
            "Q", "if", AXIS_LOOKUP["landmark"][0][cd_nd.landmark],
            "FUT", "go", "to", AXIS_LOOKUP["landmark"][0][tg_nd.landmark],
        ]
        a_al = [GRAMMAR_MARKERS["FUT"][0]]
        a_en = ["FUT"]
        if doc.act_neg:
            a_al.append(GRAMMAR_MARKERS["NEG"][0])
            a_en.append("NOT")
        a_al.extend([sv.w("go"), sv.w("to"), _node_kind_word(sv, tg_nd), sv.w(tpos_en), sv.w(tdist_en)])
        a_en.extend(["go", "to", AXIS_LOOKUP["landmark"][0][tg_nd.landmark], tpos_en, tdist_en])

    return [s1_al, s2_al, s3_al, q_al, a_al], [s1_en, s2_en, s3_en, q_en, a_en]


def encode_rec_doc(
    sv: SyntaxVocab, doc: RecDoc, max_seq_len: int
) -> Tuple[List[int], List[int], List[bool], int]:
    """Encode 5 clauses at syllable level and return (tok_ids, anchor_pos[9], node_mask[4], word_count)."""
    al_clauses, _ = render_rec_doc(sv, doc)
    which_w = sv.w("which")
    ids: List[int] = []
    sep_pos: List[int] = []
    ri_pos: List[int] = []
    word_count = sum(len(c) for c in al_clauses)

    for ci, words in enumerate(al_clauses):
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
        raise RuntimeError(f"Expected {doc.depth} 'which' markers in S1, found {len(ri_pos)}.")
    if len(ids) > max_seq_len:
        raise ValueError(
            f"Recursive doc length {len(ids)} ({word_count} words) exceeds max_seq_len={max_seq_len}."
        )
    ids.extend([PAD_TOK] * (max_seq_len - len(ids)))

    node_anchors = ri_pos + [0] * (MAX_DEPTH - doc.depth)
    node_mask = [k < doc.depth for k in range(MAX_DEPTH)]
    anchors = [sep_pos[0], *node_anchors, sep_pos[1], sep_pos[2], sep_pos[3], sep_pos[4]]
    return ids, anchors, node_mask, word_count


def _pack_docs(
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
        ids, anc, nmask, wc = encode_rec_doc(sv, doc, max_seq_len)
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
            vals: List[int] = []
            for ni in range(MAX_DEPTH):
                vals.append(getattr(doc.nodes[ni], k) if ni < doc.depth else 0)
            node_l[k].append(vals)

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


def generate_rec_dataset(
    sv: SyntaxVocab,
    n: int,
    cfg: RecursiveSyntaxConfig,
    fixed_depth: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor], List[int]]:
    docs = [sample_rec_doc(depth=fixed_depth) for _ in range(n)]
    return _pack_docs(sv, docs, cfg.max_seq_len)


def swap_causal_roles(doc: RecDoc) -> RecDoc:
    # Flip cause <-> eff in S2 while preserving exact bag of words
    sw = RecDoc(**{**doc.__dict__, "nodes": list(doc.nodes)})
    sw.cause_idx, sw.eff_idx = doc.eff_idx, doc.cause_idx
    if sw.q_type == 1:
        sw.q_arg_idx = sw.eff_idx
    sw.ans_kind, sw.ans_pol = _compute_qa_answer(sw)
    return sw


def swap_first_two_nodes(doc: RecDoc) -> RecDoc:
    # Swap N0 <-> N1 in the S1 relative-clause tree and update pointers to follow the same landmarks
    nodes = [RecNode(**n.__dict__) for n in doc.nodes]
    r0, r1 = nodes[0].rel_dir, nodes[1].rel_dir
    nodes[0], nodes[1] = nodes[1], nodes[0]
    nodes[0].rel_dir, nodes[1].rel_dir = r0, r1

    def remap(idx: int) -> int:
        if idx == 0:
            return 1
        if idx == 1:
            return 0
        return idx

    sw = RecDoc(**{**doc.__dict__, "nodes": nodes})
    sw.cause_idx = remap(doc.cause_idx)
    sw.eff_idx = remap(doc.eff_idx)
    sw.cond_idx = remap(doc.cond_idx)
    sw.tgt_idx = remap(doc.tgt_idx)
    if sw.q_type == 1:
        sw.q_arg_idx = sw.eff_idx
    elif sw.q_type == 2:
        sw.q_arg_idx = sw.tgt_idx
    sw.ans_kind, sw.ans_pol = _compute_qa_answer(sw)
    return sw


def format_syntax_tree(doc: RecDoc) -> str:
    lines: List[str] = [
        f"S1 [depth={doc.depth}, {MOOD_KEYS[doc.mood]}/{TENSE_KEYS[doc.tense]}]: "
        f"{AXIS_LOOKUP['time'][0][doc.time]}, {AXIS_LOOKUP['weather'][0][doc.weather]}, "
        f"{AXIS_LOOKUP['temperature'][0][doc.temperature]}, {AXIS_LOOKUP['light'][0][doc.light]}"
    ]
    for k, nd in enumerate(doc.nodes):
        indent = "  " * (k + 1)
        col = f"{AXIS_LOOKUP['color'][0][nd.color - 1]} " if nd.color else ""
        neg = "NOT " if nd.polarity else ""
        pss = "PASS " if nd.voice else ""
        rel = f" --{REL_WORDS[nd.rel_dir]}-->" if k < doc.depth - 1 else ""
        lines.append(
            f"{indent}N{k}: {AXIS_LOOKUP['size'][0][nd.size]} {col}{AXIS_LOOKUP['landmark'][0][nd.landmark]} "
            f"({NUMBER_KEYS[nd.number]}) [which {ARITY_KEYS[nd.arity]} {pss}{neg}"
            f"{AXIS_LOOKUP['verb'][0][nd.verb]} {AXIS_LOOKUP['position'][0][nd.position]} "
            f"{AXIS_LOOKUP['distance'][0][nd.distance]}]{rel}"
        )
    c_neg = "NOT " if doc.cause_neg else ""
    e_neg = "NOT " if doc.eff_neg else ""
    lines.append(
        f"S2 [causal]: {CAUSAL_CONNS[doc.causal_conn]} N{doc.cause_idx} {c_neg}verb "
        f"{EFF_CONNS[doc.eff_conn]} N{doc.eff_idx} {e_neg}change"
    )
    cn = "NOT " if doc.cond_neg else ""
    an = "NOT " if doc.act_neg else ""
    lines.append(
        f"S3 [cond]:   if N{doc.cond_idx} {cn}be {COND_ADJS[doc.cond_adj]} "
        f"then IMP {an}go to N{doc.tgt_idx}"
    )
    ak_en = AXIS_LOOKUP["landmark"][0][doc.ans_kind]
    ap_en = "NOT " if doc.ans_pol else ""
    lines.append(
        f"S4 [Q&A]:    {Q_TYPES[doc.q_type]}(N{doc.q_arg_idx}) -> {ap_en}{ak_en}"
    )
    return "\n".join(lines)