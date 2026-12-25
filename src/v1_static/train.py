import torch
import torch.nn.functional as F

from src.v1_static.agents import Receiver, Sender
from src.core.config import Config


def interact_train(
    sender: Sender,
    receiver: Receiver,
    train_x: torch.Tensor,
    steps: int,
    cfg: Config,
    tau_start: float = 1.2,
    tau_end: float = 0.5,
):
    params = list(sender.parameters()) + list(receiver.parameters())
    opt = torch.optim.AdamW(params, lr=3e-3)
    sender.train()
    receiver.train()
    n = train_x.size(0)

    for step in range(steps):
        idx = torch.randint(0, n, (cfg.batch_size,), device=train_x.device)
        bx = train_x[idx]
        frac = step / max(1, steps - 1)
        tau = tau_start + (tau_end - tau_start) * frac

        msg_onehot, _ = sender(bx, tau=tau, eval_mode=False)
        logits_list = receiver(msg_onehot)

        loss = torch.stack(
            [F.cross_entropy(logits_list[k], bx[:, k]) for k in range(cfg.num_attrs)]
        ).sum()

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


def imitate_teacher(
    teacher: Sender,
    student_s: Sender,
    student_r: Receiver,
    train_x: torch.Tensor,
    steps: int,
    cfg: Config,
):
    teacher.eval()
    student_s.train()
    student_r.train()

    # Transmission bottleneck: child observes only a subset of the world
    sub_n = max(128, int(train_x.size(0) * cfg.imitation_subset))
    perm = torch.randperm(train_x.size(0), device=train_x.device)[:sub_n]
    sub_x = train_x[perm]
    imit_bs = min(128, sub_n)

    with torch.no_grad():
        teacher_onehot, teacher_toks = teacher(sub_x, eval_mode=True)

    opt_s = torch.optim.AdamW(student_s.parameters(), lr=2e-3)
    opt_r = torch.optim.AdamW(student_r.parameters(), lr=2e-3)

    for _ in range(steps):
        idx = torch.randint(0, sub_n, (imit_bs,), device=train_x.device)
        bx = sub_x[idx]
        btoks = teacher_toks[idx]
        bonehot = teacher_onehot[idx]

        # 1. Student Sender learns to speak like Teacher
        logits_s = student_s.logits_teacher_forced(bx, btoks)
        loss_s = F.cross_entropy(logits_s.view(-1, cfg.vocab_size), btoks.view(-1))

        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()

        # 2. Student Receiver learns to understand Teacher
        r_logits = student_r(bonehot)
        loss_r = torch.stack(
            [F.cross_entropy(r_logits[k], bx[:, k]) for k in range(cfg.num_attrs)]
        ).sum()

        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()