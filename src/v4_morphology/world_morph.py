import itertools
import random
from typing import List, Tuple

import torch
import torch.nn.functional as F

from src.core.config import MorphologyConfig


def build_morph_dataset(
    cfg: MorphologyConfig, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    all_combos = list(itertools.product(*[range(d) for d in cfg.attr_dims]))
    random.shuffle(all_combos)
    subset = all_combos[: cfg.train_size + cfg.test_size]
    train_x = torch.tensor(subset[: cfg.train_size], dtype=torch.long, device=device)
    test_x = torch.tensor(subset[cfg.train_size :], dtype=torch.long, device=device)
    return train_x, test_x


def encode_missions(x_idx: torch.Tensor, cfg: MorphologyConfig) -> torch.Tensor:
    parts = [
        F.one_hot(x_idx[:, k], num_classes=cfg.attr_dims[k]).float()
        for k in range(len(cfg.attr_dims))
    ]
    return torch.cat(parts, dim=-1)


def mission_to_str(m: List[int], cfg: MorphologyConfig) -> str:
    tokens = []
    for k, val in enumerate(m):
        name = cfg.attr_values[k][val]
        if name not in ("none", "any"):
            tokens.append(name)
    return " ".join(tokens)


def word_to_text(syls: List[int], cfg: MorphologyConfig) -> str:
    out = []
    for s in syls:
        if s == 0:
            continue
        out.append(cfg.phonemes[s])
    return "".join(out)


def sentence_to_text(
    words: List[List[int]], active: List[int], cfg: MorphologyConfig
) -> str:
    out = []
    for w_syls, is_act in zip(words, active):
        if not is_act:
            break
        w_str = word_to_text(w_syls, cfg)
        if w_str:
            out.append(w_str)
    return " ".join(out) if out else "<empty>"


def flatten_sentence_tokens(
    words: List[List[int]], active: List[int], sep_id: int = 99
) -> List[int]:
    flat: List[int] = []
    for idx, (w_syls, is_act) in enumerate(zip(words, active)):
        if not is_act:
            break
        if idx > 0:
            flat.append(sep_id)
        for s in w_syls:
            if s == 0:
                continue
            flat.append(s)
    return flat