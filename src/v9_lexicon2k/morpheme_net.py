import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import Lexicon2KConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v9_lexicon2k.build_lexicon import Lex2KEntry
from src.v9_lexicon2k.grammar import (
    ARITY_KEYS,
    GRAMMAR_MARKERS,
    NUMBER_KEYS,
    PAD_TOK,
    SYL_VOCAB_SIZE,
    TENSE_KEYS,
    encode_phrase_syllables,
)


class MorphemeTransformer(nn.Module):
    pos_ids: torch.Tensor

    def __init__(self, cfg: Lexicon2KConfig, num_roots: int):
        super().__init__()
        self.cfg = cfg
        self.word_emb = nn.Embedding(SYL_VOCAB_SIZE, cfg.d_model, padding_idx=PAD_TOK)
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
            {
                "polarity": nn.Linear(cfg.d_model, 2),
                "tense": nn.Linear(cfg.d_model, len(TENSE_KEYS)),
                "subj_num": nn.Linear(cfg.d_model, len(NUMBER_KEYS)),
                "obj_num": nn.Linear(cfg.d_model, len(NUMBER_KEYS)),
                "arity": nn.Linear(cfg.d_model, len(ARITY_KEYS)),
                "voice": nn.Linear(cfg.d_model, 2),  # 0=active, 1=passive
                "subj_root": nn.Linear(cfg.d_model, num_roots),
                "verb_root": nn.Linear(cfg.d_model, num_roots),
                "obj_root": nn.Linear(cfg.d_model, num_roots),
            }
        )
        self.register_buffer("pos_ids", torch.arange(cfg.max_seq_len + 1, dtype=torch.long))

    def forward(self, syl_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = syl_ids.size(0)
        cls = self.cls_tok.expand(B, -1, -1)
        x = torch.cat([cls, self.word_emb(syl_ids)], dim=1) + self.pos_emb(self.pos_ids).unsqueeze(0)

        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=syl_ids.device)
        pad_mask = torch.cat([cls_mask, syl_ids == PAD_TOK], dim=1)
        enc = self.encoder(x, src_key_padding_mask=pad_mask)
        feat = self.norm(enc[:, 0, :])
        return {name: head(feat) for name, head in self.heads.items()}


def _split_noun_verb_pools(entries: List[Lex2KEntry]) -> Tuple[List[int], List[int]]:
    nouns = [i for i, e in enumerate(entries) if e.pos == "noun"]
    verbs = [i for i, e in enumerate(entries) if e.pos == "verb"]
    if len(nouns) < 10:
        nouns = list(range(len(entries)))
    if len(verbs) < 10:
        verbs = list(range(len(entries)))
    return nouns, verbs


def compose_sentence_words(
    entries: List[Lex2KEntry],
    subj_i: int,
    verb_i: int,
    obj_i: int,
    polarity: int,
    tense_i: int,
    snum_i: int,
    onum_i: int,
    arity_i: int,
    voice: int,
) -> List[str]:
    words: List[str] = []
    if polarity == 1:
        words.append(GRAMMAR_MARKERS["NEG"][0])
    words.append(GRAMMAR_MARKERS[TENSE_KEYS[tense_i]][0])

    s_w = entries[subj_i].word
    v_w = entries[verb_i].word
    o_w = entries[obj_i].word
    sn_w = GRAMMAR_MARKERS[NUMBER_KEYS[snum_i]][0]
    on_w = GRAMMAR_MARKERS[NUMBER_KEYS[onum_i]][0]
    ar_w = GRAMMAR_MARKERS[ARITY_KEYS[arity_i]][0]

    if voice == 0:
        # Active: [polarity] [tense] [subj] [subj_num] [arity] [verb] [obj] [obj_num]
        words.extend([s_w, sn_w, ar_w, v_w, o_w, on_w])
    else:
        # Passive: [polarity] [tense] [obj] [obj_num] PASS [arity] [verb] [subj] [subj_num]
        words.extend([o_w, on_w, GRAMMAR_MARKERS["PASS"][0], ar_w, v_w, s_w, sn_w])
    return words


def generate_morpheme_dataset(
    entries: List[Lex2KEntry], n: int, max_seq_len: int
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    nouns, verbs = _split_noun_verb_pools(entries)
    seq_list: List[List[int]] = []
    labels: Dict[str, List[int]] = {
        "polarity": [],
        "tense": [],
        "subj_num": [],
        "obj_num": [],
        "arity": [],
        "voice": [],
        "subj_root": [],
        "verb_root": [],
        "obj_root": [],
    }

    for _ in range(n):
        subj_i = random.choice(nouns)
        obj_i = random.choice(nouns)
        verb_i = random.choice(verbs)
        pol = random.randrange(2)
        tense_i = random.randrange(len(TENSE_KEYS))
        snum_i = random.randrange(len(NUMBER_KEYS))
        onum_i = random.randrange(len(NUMBER_KEYS))
        arity_i = random.randrange(len(ARITY_KEYS))
        voice = random.randrange(2)

        words = compose_sentence_words(
            entries, subj_i, verb_i, obj_i, pol, tense_i, snum_i, onum_i, arity_i, voice
        )
        seq_list.append(encode_phrase_syllables(words, max_seq_len))
        labels["polarity"].append(pol)
        labels["tense"].append(tense_i)
        labels["subj_num"].append(snum_i)
        labels["obj_num"].append(onum_i)
        labels["arity"].append(arity_i)
        labels["voice"].append(voice)
        labels["subj_root"].append(subj_i)
        labels["verb_root"].append(verb_i)
        labels["obj_root"].append(obj_i)

    x = torch.tensor(seq_list, dtype=torch.long)
    y = {k: torch.tensor(v, dtype=torch.long) for k, v in labels.items()}
    return x, y


@torch.no_grad()
def evaluate_morpheme_net(
    model: MorphemeTransformer,
    x_eval: torch.Tensor,
    y_eval: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    bs = 512
    preds_all: Dict[str, List[int]] = {k: [] for k in y_eval}

    for start in range(0, x_eval.size(0), bs):
        bx = x_eval[start : start + bs].to(device)
        out = model(bx)
        for k, lg in out.items():
            preds_all[k].extend(lg.argmax(dim=-1).cpu().tolist())

    def acc(k: str) -> float:
        t = y_eval[k].tolist()
        p = preds_all[k]
        return sum(1 for a, b in zip(t, p) if a == b) / max(1, len(t))

    arity_t = y_eval["arity"].tolist()
    arity_p = preds_all["arity"]
    return {
        "gram_acc": (acc("polarity") + acc("tense") + acc("subj_num") + acc("obj_num") + acc("arity") + acc("voice")) / 6.0,
        "arity_acc": acc("arity"),
        "arity_mcc": compute_mcc(arity_t, arity_p, len(ARITY_KEYS)),
        "tense_f1": compute_macro_f1(y_eval["tense"].tolist(), preds_all["tense"], len(TENSE_KEYS)),
        "subj_acc": acc("subj_root"),
        "verb_acc": acc("verb_root"),
        "obj_acc": acc("obj_root"),
        "voice_acc": acc("voice"),
    }


def save_lex2k_ckpt(model: MorphemeTransformer, num_roots: int, path: str):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {"mode": "lex2k", "num_roots": num_roots, "model": model.state_dict()},
        path,
    )
    print(f"Saved model binary to '{path}'")


def load_lex2k_ckpt(
    cfg: Lexicon2KConfig, num_roots: int, device: torch.device, path: str
) -> MorphemeTransformer:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = MorphemeTransformer(cfg, num_roots).to(device)
    model.load_state_dict(payload["model"])
    print(f"Loaded model binary from '{path}'")
    return model


def train_morpheme_transformer(
    entries: List[Lex2KEntry], cfg: Lexicon2KConfig, device: torch.device
) -> MorphemeTransformer:
    print(
        f"\nBuilding {cfg.train_sentences:,} train / {cfg.eval_sentences:,} unseen eval "
        f"syllable sequences over {len(entries)} roots..."
    )
    x_tr, y_tr = generate_morpheme_dataset(entries, cfg.train_sentences, cfg.max_seq_len)
    x_ev, y_ev = generate_morpheme_dataset(entries, cfg.eval_sentences, cfg.max_seq_len)

    model = MorphemeTransformer(cfg, len(entries)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    n = x_tr.size(0)

    print(
        f"Training 3-layer Pre-LN MorphemeTransformer on {device} "
        f"(syl_vocab={SYL_VOCAB_SIZE}, roots={len(entries)})\n"
    )
    print(
        f"{'Epoch':<7} | {'GramAcc':<7} | {'Voice':<6} | {'ArityMCC':<8} | "
        f"{'TenseF1':<7} | {'SubjR':<6} | {'VerbR':<6} | {'ObjR':<6} | {'Time'}"
    )
    print("-" * 82)
    t0 = time.time()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, cfg.batch_size):
            mb = perm[start : start + cfg.batch_size]
            bx = x_tr[mb].to(device)
            out = model(bx)
            losses = [
                F.cross_entropy(out[k], y_tr[k][mb].to(device))
                for k in out
            ]
            loss = torch.stack(losses).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep % 2 == 0 or ep == cfg.epochs:
            st = evaluate_morpheme_net(model, x_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | {st['gram_acc']*100:6.1f}% | "
                f"{st['voice_acc']*100:5.1f}% | {st['arity_mcc']:8.3f} | "
                f"{st['tense_f1']:7.3f} | {st['subj_acc']*100:5.1f}% | "
                f"{st['verb_acc']*100:5.1f}% | {st['obj_acc']*100:5.1f}% | {time.time()-t0:4.1f}s"
            )

    save_lex2k_ckpt(model, len(entries), cfg.ckpt_path)
    return model