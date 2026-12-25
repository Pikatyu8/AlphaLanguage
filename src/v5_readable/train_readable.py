import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from src.core.config import ReadableConfig
from src.core.metrics import compute_macro_f1, compute_mcc, spearman_corr
from src.v5_readable.agents_readable import ReadableReceiver, ReadableSender
from src.v5_readable.lexicon_env import ConceptMeta


def word_collision_loss(raw_probs: torch.Tensor) -> torch.Tensor:
    # Exact probability that two distinct concepts emit the exact same full word
    # Unnormalized sum makes even a single colliding pair expensive while prefixes pay 0
    n, s_len, _ = raw_probs.shape
    same_word = torch.ones((n, n), device=raw_probs.device, dtype=raw_probs.dtype)
    for s in range(s_len):
        p_s = raw_probs[:, s, :]
        same_word = same_word * (p_s @ p_s.t())
    eye = torch.eye(n, device=raw_probs.device, dtype=raw_probs.dtype)
    return (same_word * (1.0 - eye)).sum()


def category_prefix_loss(
    first_syl_probs: torch.Tensor, cat_ids: torch.Tensor
) -> torch.Tensor:
    # Balance loss per category so small classes (Sector=4) align as tightly as Entity=8
    p0 = F.normalize(first_syl_probs[:, 1:], dim=-1, eps=1e-6)
    sim = p0 @ p0.t()
    eye = torch.eye(cat_ids.size(0), device=cat_ids.device)
    same = (cat_ids.unsqueeze(1) == cat_ids.unsqueeze(0)).float()
    diff = 1.0 - same

    cat_losses = []
    for c in cat_ids.unique():
        c_mask = (cat_ids == c).float()
        c_pairs = (c_mask.unsqueeze(1) * c_mask.unsqueeze(0)) * (1.0 - eye)
        if c_pairs.sum() > 0:
            cat_losses.append(((1.0 - sim) * c_pairs).sum() / c_pairs.sum())
    loss_same = (
        torch.stack(cat_losses).mean()
        if cat_losses
        else torch.zeros((), device=cat_ids.device)
    )
    loss_diff = (sim * diff).sum() / diff.sum().clamp(min=1.0)
    return loss_same + 2.0 * loss_diff


def zipf_length_loss(
    raw_probs: torch.Tensor, zipf_probs: torch.Tensor
) -> torch.Tensor:
    # Frequent concepts pay higher cost for extra syllables (s=0 is free, s=1,2 penalized)
    S = raw_probs.size(1)
    weights = torch.tensor([0.0, 1.0, 1.8][:S], device=raw_probs.device).view(1, S)
    p_sounded = 1.0 - raw_probs[:, :, 0]
    word_cost = (p_sounded * weights).sum(dim=1)
    return (zipf_probs * word_cost).sum()


@torch.no_grad()
def evaluate_readable(
    sender: ReadableSender,
    receiver: ReadableReceiver,
    metas: List[ConceptMeta],
    missions: torch.Tensor,
    cfg: ReadableConfig,
    device: torch.device,
) -> Dict[str, float]:
    sender.eval()
    receiver.eval()
    n_c = len(metas)
    all_cids = torch.arange(n_c, device=device)

    w_oh, _, w_idx = sender.forward_concepts(all_cids, eval_mode=True)
    logits = receiver(w_oh)
    preds = logits.argmax(dim=-1)
    word_acc = (preds == all_cids).float().mean().item()

    words_c = w_idx.cpu().tolist()
    texts = ["".join(cfg.phonemes[s] for s in row if s != 0) for row in words_c]
    uniq_words = len(set(texts))
    syl_lens = [float(sum(1 for s in row if s != 0)) for row in words_c]
    avg_syl = sum(syl_lens) / len(syl_lens)
    freqs = [m.zipf_prob for m in metas]
    zipf_corr = spearman_corr(freqs, syl_lens)

    # Prefix purity: fraction of concepts sharing their category's majority first syllable
    cat_first: Dict[int, List[int]] = {}
    for m, row in zip(metas, words_c):
        first_s = next((s for s in row if s != 0), 0)
        cat_first.setdefault(m.cat, []).append(first_s)
    aligned = sum(max(lst.count(x) for x in set(lst)) for lst in cat_first.values())
    prefix_purity = aligned / n_c

    # Mission-level evaluation with Macro-F1 and multiclass MCC
    dec_probs = receiver.decode_missions_probs(missions, sender, metas)
    offset = 0
    attr_preds_list = []
    f1s, mccs = [], []
    for k, d in enumerate(cfg.attr_dims):
        pk = dec_probs[:, offset : offset + d].argmax(dim=-1)
        tk = missions[:, k]
        attr_preds_list.append(pk)
        tk_cpu = tk.cpu().tolist()
        pk_cpu = pk.cpu().tolist()
        f1s.append(compute_macro_f1(tk_cpu, pk_cpu, d))
        mccs.append(compute_mcc(tk_cpu, pk_cpu, d))
        offset += d

    pred_mat = torch.stack(attr_preds_list, dim=1)
    exact_acc = (pred_mat == missions).all(dim=1).float().mean().item()

    return {
        "word_acc": word_acc,
        "exact_acc": exact_acc,
        "macro_f1": sum(f1s) / len(f1s),
        "mcc": sum(mccs) / len(mccs),
        "uniq_words": float(uniq_words),
        "avg_syl": avg_syl,
        "zipf_r": zipf_corr,
        "pos_pref": prefix_purity,
    }


def interact_readable(
    sender: ReadableSender,
    receiver: ReadableReceiver,
    metas: List[ConceptMeta],
    steps: int,
    cfg: ReadableConfig,
    device: torch.device,
    tau_start: float,
    tau_end: float,
):
    n_c = len(metas)
    all_cids = torch.arange(n_c, device=device)
    zipf_p = torch.tensor([m.zipf_prob for m in metas], device=device)
    cat_ids = torch.tensor([m.cat for m in metas], dtype=torch.long, device=device)

    params = list(sender.parameters()) + list(receiver.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3)
    sender.train()
    receiver.train()

    for step in range(steps):
        frac = step / max(1, steps - 1)
        tau = tau_start + (tau_end - tau_start) * frac

        # Zipf-sampled batch + deterministic full table pass keeps rare words sharp
        bc = torch.multinomial(zipf_p, cfg.batch_size, replacement=True)
        w_oh, raw_p, _ = sender.forward_concepts(bc, tau=tau, eval_mode=False)
        logits = receiver(w_oh)
        task_loss = F.cross_entropy(logits, bc)

        # Compute structural priors cleanly over the 30 unique atomic concepts
        _, all_p, _ = sender.forward_concepts(all_cids, tau=tau, eval_mode=False)
        pref_loss = category_prefix_loss(all_p[:, 0, :], cat_ids)
        len_loss = zipf_length_loss(all_p, zipf_p) if frac > 0.30 else torch.zeros((), device=device)

        coll_loss = word_collision_loss(all_p)
        loss = (
            task_loss
            + cfg.prefix_coef * pref_loss
            + cfg.zipf_len_coef * len_loss
            + cfg.collision_coef * coll_loss
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


def imitate_readable(
    teacher: ReadableSender,
    student_s: ReadableSender,
    student_r: ReadableReceiver,
    metas: List[ConceptMeta],
    steps: int,
    cfg: ReadableConfig,
    device: torch.device,
):
    teacher.eval()
    student_s.train()
    student_r.train()
    n_c = len(metas)
    all_cids = torch.arange(n_c, device=device)
    zipf_p = torch.tensor([m.zipf_prob for m in metas], device=device)

    with torch.no_grad():
        t_oh, _, t_idx = teacher.forward_concepts(all_cids, eval_mode=True)

    opt_s = torch.optim.AdamW(student_s.parameters(), lr=3e-3)
    opt_r = torch.optim.AdamW(student_r.parameters(), lr=3e-3)

    for _ in range(steps):
        bc = torch.multinomial(zipf_p, cfg.batch_size, replacement=True)
        loss_s = student_s.imitation_loss(bc, t_idx[bc])
        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()

        loss_r = F.cross_entropy(student_r(t_oh[bc]), bc)
        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()


def train_readable_language(
    metas: List[ConceptMeta],
    eval_missions: torch.Tensor,
    cfg: ReadableConfig,
    device: torch.device,
) -> Tuple[ReadableSender, ReadableReceiver]:
    n_c = len(metas)
    print(
        f"Stage 1: Human-Friendly Lexicon ({n_c} atomic concepts, "
        f"{len(cfg.phonemes)-1} phonemes, 1-{cfg.max_syl} syl/word, Zipf s={cfg.zipf_s})\n"
    )
    print(
        f"{'Gen':<6} | {'WordAcc':<7} | {'Mission':<7} | {'MacroF1':<7} | {'MCC':<6} | "
        f"{'Uniq':<5} | {'Syl/W':<5} | {'ZipfR':<6} | {'Pref%':<6} | {'Time'}"
    )
    print("-" * 86)

    t0 = time.time()
    sender = ReadableSender(cfg, n_c).to(device)
    receiver = ReadableReceiver(cfg, n_c).to(device)
    interact_readable(
        sender, receiver, metas, cfg.bootstrap_steps, cfg, device, tau_start=1.2, tau_end=0.45
    )

    st = evaluate_readable(sender, receiver, metas, eval_missions, cfg, device)
    print(
        f"{'Gen 0':<6} | {st['word_acc']*100:6.1f}% | {st['exact_acc']*100:6.1f}% | "
        f"{st['macro_f1']:7.3f} | {st['mcc']:6.3f} | {int(st['uniq_words']):2d}/{n_c} | "
        f"{st['avg_syl']:5.2f} | {st['zipf_r']:6.2f} | {st['pos_pref']*100:5.1f}% | {time.time()-t0:4.1f}s"
    )

    for gen in range(1, cfg.num_generations + 1):
        tg = time.time()
        teacher = sender
        sender = ReadableSender(cfg, n_c).to(device)
        receiver = ReadableReceiver(cfg, n_c).to(device)
        imitate_readable(teacher, sender, receiver, metas, cfg.imitation_steps, cfg, device)
        interact_readable(
            sender, receiver, metas, cfg.interact_steps, cfg, device, tau_start=0.8, tau_end=0.4
        )
        st = evaluate_readable(sender, receiver, metas, eval_missions, cfg, device)
        print(
            f"{f'Gen {gen}':<6} | {st['word_acc']*100:6.1f}% | {st['exact_acc']*100:6.1f}% | "
            f"{st['macro_f1']:7.3f} | {st['mcc']:6.3f} | {int(st['uniq_words']):2d}/{n_c} | "
            f"{st['avg_syl']:5.2f} | {st['zipf_r']:6.2f} | {st['pos_pref']*100:5.1f}% | {time.time()-tg:4.1f}s"
        )

    return sender, receiver