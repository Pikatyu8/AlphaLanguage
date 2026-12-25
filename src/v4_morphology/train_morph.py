import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from src.core.config import MorphologyConfig
from src.core.metrics import compute_topsim
from src.v4_morphology.agents_morph import MorphReceiver, MorphSender
from src.v4_morphology.world_morph import flatten_sentence_tokens


def anti_duplicate_smooth_loss(
    raw_probs: torch.Tensor, w_act: torch.Tensor
) -> torch.Tensor:
    B, W, S, P = raw_probs.shape
    p_sig = raw_probs[:, :, :, 1:].reshape(B, W, S * (P - 1))
    p_norm = F.normalize(p_sig, dim=-1, eps=1e-6)
    sim = torch.bmm(p_norm, p_norm.transpose(1, 2))
    eye = torch.eye(W, device=raw_probs.device).unsqueeze(0)
    pair_mask = (w_act.unsqueeze(2) * w_act.unsqueeze(1)) * (1.0 - eye)
    return (F.relu(sim - 0.80) * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)


def positional_syl_cost(raw_probs: torch.Tensor, w_act: torch.Tensor) -> torch.Tensor:
    # Gently packs syllables toward left slots (s=0,1,...) and shortens simple words
    S = raw_probs.size(2)
    weights = torch.arange(S, device=raw_probs.device, dtype=raw_probs.dtype).view(1, 1, S)
    p_sounded = 1.0 - raw_probs[:, :, :, 0]
    return (p_sounded * weights * w_act.unsqueeze(-1)).sum(dim=(1, 2)).mean()


@torch.no_grad()
def evaluate_morph(
    sender: MorphSender,
    receiver: MorphReceiver,
    data_x: torch.Tensor,
    cfg: MorphologyConfig,
) -> Dict[str, float]:
    sender.eval()
    receiver.eval()
    w_oh, w_idx, w_act, syl_cnt, _ = sender(data_x, eval_mode=True)
    logits_list, _ = receiver(w_oh, w_act)
    preds = torch.stack([lg.argmax(dim=-1) for lg in logits_list], dim=1)

    exact_acc = (preds == data_x).all(dim=1).float().mean().item()
    attr_acc = (preds == data_x).float().mean().item()
    avg_words = w_act.sum(dim=1).mean().item()
    avg_syl_per_word = (syl_cnt / w_act.sum(dim=1).clamp(min=1.0)).mean().item()

    concepts = data_x.cpu().tolist()
    words_c = w_idx.cpu().tolist()
    act_c = w_act.round().long().cpu().tolist()
    flat_msgs = [
        flatten_sentence_tokens(words_c[i], act_c[i]) for i in range(len(concepts))
    ]
    topsim = compute_topsim(concepts, flat_msgs)

    uniq_words = set()
    for i in range(len(concepts)):
        for w_s, is_a in zip(words_c[i], act_c[i]):
            if is_a:
                trimmed = tuple(s for s in w_s if s != 0)
                if trimmed:
                    uniq_words.add(trimmed)

    return {
        "exact_acc": exact_acc,
        "attr_acc": attr_acc,
        "avg_words": avg_words,
        "avg_syl_w": avg_syl_per_word,
        "uniq_words": float(len(uniq_words)),
        "topsim": topsim,
    }


def interact_morph(
    sender: MorphSender,
    receiver: MorphReceiver,
    train_x: torch.Tensor,
    steps: int,
    cfg: MorphologyConfig,
    tau_start: float,
    tau_end: float,
    log_every: int = 0,
):
    params = list(sender.parameters()) + list(receiver.parameters())
    opt = torch.optim.AdamW(params, lr=1.5e-3)
    sender.train()
    receiver.train()
    n = train_x.size(0)
    num_attrs = len(cfg.attr_dims)

    compress_on = False
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (cfg.batch_size,), device=train_x.device)
        bx = train_x[idx]
        frac = (step - 1) / max(1, steps - 1)
        tau = tau_start + (tau_end - tau_start) * frac

        w_oh, _, w_act, _, opt_w, raw_probs = sender.forward_with_probs(
            bx, tau=tau, eval_mode=False
        )
        logits_list, _ = receiver(w_oh, w_act)

        task_loss = torch.stack(
            [F.cross_entropy(logits_list[k], bx[:, k]) for k in range(num_attrs)]
        ).sum()

        # Thermostat: compress only once batch accuracy is genuinely high
        with torch.no_grad():
            preds = torch.stack([lg.argmax(dim=-1) for lg in logits_list], dim=1)
            b_attr_acc = (preds == bx).float().mean().item()
            if b_attr_acc >= 0.85:
                compress_on = True
            elif b_attr_acc < 0.78:
                compress_on = False

        dup_loss = anti_duplicate_smooth_loss(raw_probs, w_act)
        loss = task_loss + 0.05 * dup_loss

        if compress_on:
            loss = (
                loss
                + 0.002 * positional_syl_cost(raw_probs, w_act)
                + cfg.word_penalty * opt_w.mean()
            )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if log_every > 0 and step % log_every == 0:
            st = evaluate_morph(sender, receiver, train_x[:512], cfg)
            print(
                f"  [step {step:4d}/{steps}] loss={task_loss.item():.2f} | "
                f"acc={st['exact_acc']*100:5.1f}% | attr={st['attr_acc']*100:5.1f}% | "
                f"syl/w={st['avg_syl_w']:.2f} | lex={int(st['uniq_words'])}"
            )
            sender.train()
            receiver.train()


def imitate_morph(
    teacher: MorphSender,
    student_s: MorphSender,
    student_r: MorphReceiver,
    train_x: torch.Tensor,
    steps: int,
    cfg: MorphologyConfig,
):
    teacher.eval()
    student_s.train()
    student_r.train()

    sub_n = max(128, int(train_x.size(0) * cfg.imitation_subset))
    perm = torch.randperm(train_x.size(0), device=train_x.device)[:sub_n]
    sub_x = train_x[perm]
    imit_bs = min(128, sub_n)
    num_attrs = len(cfg.attr_dims)

    with torch.no_grad():
        t_oh, t_idx, t_act, _, _ = teacher(sub_x, eval_mode=True)

    opt_s = torch.optim.AdamW(student_s.parameters(), lr=2e-3)
    opt_r = torch.optim.AdamW(student_r.parameters(), lr=2e-3)

    for _ in range(steps):
        idx = torch.randint(0, sub_n, (imit_bs,), device=train_x.device)
        bx = sub_x[idx]

        loss_s = student_s.imitation_loss(bx, t_idx[idx], t_act[idx])
        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()

        r_logits, _ = student_r(t_oh[idx], t_act[idx])
        loss_r = torch.stack(
            [F.cross_entropy(r_logits[k], bx[:, k]) for k in range(num_attrs)]
        ).sum()
        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()


def train_morph_language(
    train_x: torch.Tensor,
    test_x: torch.Tensor,
    cfg: MorphologyConfig,
    device: torch.device,
) -> Tuple[MorphSender, MorphReceiver]:
    print(
        f"Stage 1: Morphological Iterated Learning "
        f"({len(cfg.phonemes)-1} phonemes, 1-{cfg.max_syl} syl/word)\n"
    )
    print(
        f"{'Generation':<11} | {'Train Acc':<9} | {'Unseen Acc':<10} | {'Attr Acc':<8} | "
        f"{'Words':<5} | {'Syl/W':<5} | {'Lexicon':<7} | {'TopSim':<7} | {'Time'}"
    )
    print("-" * 96)

    t0 = time.time()
    sender = MorphSender(cfg).to(device)
    receiver = MorphReceiver(cfg).to(device)
    interact_morph(
        sender,
        receiver,
        train_x,
        cfg.bootstrap_steps,
        cfg,
        tau_start=1.0,
        tau_end=0.5,
        log_every=700,
    )

    tr = evaluate_morph(sender, receiver, train_x, cfg)
    te = evaluate_morph(sender, receiver, test_x, cfg)
    print(
        f"{'Gen 0 (raw)':<11} | {tr['exact_acc']*100:8.1f}% | {te['exact_acc']*100:9.1f}% | "
        f"{te['attr_acc']*100:7.1f}% | {te['avg_words']:5.2f} | {te['avg_syl_w']:5.2f} | "
        f"{int(te['uniq_words']):7d} | {te['topsim']:7.3f} | {time.time()-t0:4.1f}s"
    )

    for gen in range(1, cfg.num_generations + 1):
        tg = time.time()
        teacher = sender
        sender = MorphSender(cfg).to(device)
        receiver = MorphReceiver(cfg).to(device)

        imitate_morph(teacher, sender, receiver, train_x, cfg.imitation_steps, cfg)
        interact_morph(
            sender,
            receiver,
            train_x,
            cfg.interact_steps,
            cfg,
            tau_start=0.8,
            tau_end=0.4,
        )

        tr = evaluate_morph(sender, receiver, train_x, cfg)
        te = evaluate_morph(sender, receiver, test_x, cfg)
        print(
            f"{f'Gen {gen}':<11} | {tr['exact_acc']*100:8.1f}% | {te['exact_acc']*100:9.1f}% | "
            f"{te['attr_acc']*100:7.1f}% | {te['avg_words']:5.2f} | {te['avg_syl_w']:5.2f} | "
            f"{int(te['uniq_words']):7d} | {te['topsim']:7.3f} | {time.time()-tg:4.1f}s"
        )

    return sender, receiver