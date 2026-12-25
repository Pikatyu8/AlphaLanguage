import math
import random
from collections import Counter
from typing import Dict, List, Tuple

import torch

from src.config import Config


def levenshtein(a: List[int], b: List[int]) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def spearman_corr(x: List[float], y: List[float]) -> float:
    def rank(arr: List[float]) -> List[float]:
        indexed = sorted(enumerate(arr), key=lambda p: p[1])
        ranks = [0.0] * len(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_r
            i = j + 1
        return ranks

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (den_x * den_y + 1e-12)


def compute_topsim(
    concepts_list: List[List[int]], msgs_list: List[List[int]], num_pairs: int = 600
) -> float:
    n = len(concepts_list)
    dm, dz = [], []
    for _ in range(num_pairs):
        i, j = random.sample(range(n), 2)
        dist_m = float(sum(a != b for a, b in zip(concepts_list[i], concepts_list[j])))
        m1, m2 = msgs_list[i], msgs_list[j]
        dist_z = levenshtein(m1, m2) / max(len(m1), len(m2), 1)
        dm.append(dist_m)
        dz.append(dist_z)
    return spearman_corr(dm, dz)


def mutual_info(xs: List[int], ys: List[int]) -> Tuple[float, float]:
    n = len(xs)
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), cnt in cxy.items():
        pxy = cnt / n
        px = cx[x] / n
        py = cy[y] / n
        mi += pxy * math.log(pxy / (px * py) + 1e-12)
    hx = -sum((c / n) * math.log(c / n) for c in cx.values())
    return mi, hx


def compute_posdis(
    concepts_list: List[List[int]], msgs_list: List[List[int]], cfg: Config
) -> float:
    scores = []
    for p in range(cfg.max_len):
        toks_p = [m[p] if p < len(m) else 0 for m in msgs_list]
        eos_frac = sum(t == 0 for t in toks_p) / len(toks_p)
        if eos_frac > 0.5:
            continue
        mis = []
        hx = 0.0
        for k in range(cfg.num_attrs):
            attr_k = [c[k] for c in concepts_list]
            mi, hx = mutual_info(toks_p, attr_k)
            mis.append(mi)
        if hx < 0.05:
            continue
        mis.sort(reverse=True)
        scores.append((mis[0] - mis[1]) / hx)
    return sum(scores) / len(scores) if scores else 0.0


@torch.no_grad()
def evaluate(sender, receiver, data_x: torch.Tensor, cfg: Config) -> Dict[str, float]:
    sender.eval()
    receiver.eval()
    msg_onehot, msg_toks, lengths = sender(data_x, eval_mode=True)
    logits_list = receiver(msg_onehot)
    preds = torch.stack([lg.argmax(dim=-1) for lg in logits_list], dim=1)

    exact_acc = (preds == data_x).all(dim=1).float().mean().item()
    attr_acc = (preds == data_x).float().mean().item()
    avg_len = (lengths - 1.0).clamp(min=1.0).mean().item()

    concepts_list = data_x.cpu().tolist()
    msgs_list = []
    for row in msg_toks.cpu().tolist():
        trimmed = []
        for t in row:
            if t == 0:
                break
            trimmed.append(t)
        msgs_list.append(trimmed)

    topsim = compute_topsim(concepts_list, msgs_list)
    posdis = compute_posdis(concepts_list, msgs_list, cfg)
    return {
        "exact_acc": exact_acc,
        "attr_acc": attr_acc,
        "avg_len": avg_len,
        "topsim": topsim,
        "posdis": posdis,
    }