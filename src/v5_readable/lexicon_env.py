from dataclasses import dataclass
from typing import List, Tuple

import torch

from src.core.config import ReadableConfig


@dataclass
class ConceptMeta:
    cid: int
    cat: int
    val: int
    name: str
    cat_name: str
    zipf_prob: float


def build_concepts(cfg: ReadableConfig) -> Tuple[List[ConceptMeta], List[torch.Tensor]]:
    # Build 30 active atomic concepts (excluding 'none' and 'any') with Zipf weights
    raw: List[Tuple[int, int, str, str, float]] = []
    cat_dists: List[torch.Tensor] = []

    for k, names in enumerate(cfg.attr_values):
        active_indices = [i for i, v in enumerate(names) if v not in ("none", "any")]
        w = torch.tensor(
            [1.0 / ((rank + 1) ** cfg.zipf_s) for rank in range(len(active_indices))],
            dtype=torch.float,
        )
        cat_p = w / w.sum()
        cat_dists.append(cat_p)

        for rank, val_idx in enumerate(active_indices):
            raw.append((k, val_idx, names[val_idx], cfg.attr_names[k], float(w[rank].item())))

    total_w = sum(item[4] for item in raw)
    metas = [
        ConceptMeta(
            cid=i,
            cat=cat,
            val=val,
            name=name,
            cat_name=cat_name,
            zipf_prob=wt / total_w,
        )
        for i, (cat, val, name, cat_name, wt) in enumerate(raw)
    ]
    return metas, cat_dists


def concept_lookup_table(metas: List[ConceptMeta]) -> dict[Tuple[int, int], int]:
    return {(m.cat, m.val): m.cid for m in metas}


def sample_zipf_missions(
    n: int,
    cfg: ReadableConfig,
    cat_dists: List[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    cols = []
    for k, names in enumerate(cfg.attr_values):
        has_none = names[0] in ("none", "any")
        dist = cat_dists[k].to(device)
        idx = torch.multinomial(dist, n, replacement=True)
        if has_none:
            idx = idx + 1
            omit = torch.rand(n, device=device) < cfg.omit_prob
            idx = torch.where(omit, torch.zeros_like(idx), idx)
        cols.append(idx)
    return torch.stack(cols, dim=1)


def word_idx_to_text(syls: List[int], cfg: ReadableConfig) -> str:
    return "".join(cfg.phonemes[s] for s in syls if s != 0)


def mission_to_str(m: List[int], cfg: ReadableConfig) -> str:
    out = []
    for k in cfg.syntax_order:
        name = cfg.attr_values[k][m[k]]
        if name not in ("none", "any"):
            out.append(name)
    return " ".join(out)