import itertools
import random
from typing import List, Tuple

import torch
import torch.nn.functional as F

from src.config import Config


def build_dataset(
    cfg: Config, device: torch.device, train_ratio: float = 0.8
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    all_combos = list(itertools.product(range(cfg.num_vals), repeat=cfg.num_attrs))
    random.shuffle(all_combos)
    split = int(len(all_combos) * train_ratio)

    train_x = torch.tensor(all_combos[:split], dtype=torch.long, device=device)
    test_x = torch.tensor(all_combos[split:], dtype=torch.long, device=device)
    all_x = torch.tensor(all_combos, dtype=torch.long, device=device)
    return train_x, test_x, all_x


def encode_concepts(concepts: torch.Tensor, num_vals: int) -> torch.Tensor:
    return F.one_hot(concepts, num_classes=num_vals).float().view(concepts.size(0), -1)


def concept_to_str(concept: List[int], cfg: Config) -> str:
    return " ".join(cfg.attr_values[i][concept[i]] for i in range(cfg.num_attrs))


def tokens_to_phonetic(tok_list: List[int], cfg: Config) -> str:
    out = []
    for t in tok_list:
        if t == 0:
            break
        out.append(cfg.syllables[t])
    return "-".join(out) if out else "<empty>"