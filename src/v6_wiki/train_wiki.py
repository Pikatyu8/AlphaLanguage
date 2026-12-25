import os
import time
from typing import Tuple

import torch
import torch.nn.functional as F

from src.core.config import ReadableConfig
from src.core.metrics import compute_macro_f1, compute_mcc
from src.v5_readable.agents_readable import ReadableReceiver, ReadableSender
from src.v5_readable.lexicon_env import word_idx_to_text
from src.v5_readable.train_readable import (
    category_prefix_loss,
    word_collision_loss,
    zipf_length_loss,
)
from src.v6_wiki.wiki_store import (
    DEFAULT_WIKI_DIR,
    WikiData,
    save_wiki,
    wiki_to_config_and_metas,
)


def train_with_wiki_anchors(
    wiki: WikiData,
    base_cfg: ReadableConfig,
    device: torch.device,
    steps: int = 2400,
    anchor_coef: float = 25.0,
    wiki_dir: str = DEFAULT_WIKI_DIR,
    ckpt_path: str = "bin/alpha_wiki.bin",
) -> Tuple[ReadableSender, ReadableReceiver, WikiData]:
    cfg, metas, _ = wiki_to_config_and_metas(wiki, base_cfg)
    n_c = len(metas)
    all_cids = torch.arange(n_c, device=device)
    zipf_p = torch.tensor([m.zipf_prob for m in metas], device=device)
    cat_ids = torch.tensor([m.cat for m in metas], dtype=torch.long, device=device)

    locked_ids_list = [
        i for i, e in enumerate(wiki.entries) if e.status == "locked" and len(e.syls) == cfg.max_syl
    ]
    has_locked = len(locked_ids_list) > 0
    locked_cids = torch.tensor(locked_ids_list, dtype=torch.long, device=device)
    locked_syls = (
        torch.tensor([wiki.entries[i].syls for i in locked_ids_list], dtype=torch.long, device=device)
        if has_locked
        else torch.zeros((0, cfg.max_syl), dtype=torch.long, device=device)
    )

    sender = ReadableSender(cfg, n_c).to(device)
    receiver = ReadableReceiver(cfg, n_c).to(device)
    params = list(sender.parameters()) + list(receiver.parameters())
    opt = torch.optim.AdamW(params, lr=2.5e-3)

    print(
        f"\nAnchored Wiki Training: {n_c} concepts "
        f"({len(locked_ids_list)} locked, {n_c - len(locked_ids_list)} free) on {device}"
    )
    t0 = time.time()
    sender.train()
    receiver.train()

    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        tau = 1.1 + (0.4 - 1.1) * frac

        # Include every concept uniformly + Zipf sample so rare new words converge cleanly
        bc_zipf = torch.multinomial(zipf_p, cfg.batch_size, replacement=True)
        bc = torch.cat([all_cids, bc_zipf], dim=0)

        w_oh, _, _ = sender.forward_concepts(bc, tau=tau, eval_mode=False)
        task_loss = F.cross_entropy(receiver(w_oh), bc)

        _, all_p, _ = sender.forward_concepts(all_cids, tau=tau, eval_mode=False)
        pref_loss = category_prefix_loss(all_p[:, 0, :], cat_ids)
        coll_loss = word_collision_loss(all_p)
        len_loss = (
            zipf_length_loss(all_p, zipf_p) if frac > 0.30 else torch.zeros((), device=device)
        )

        loss = (
            task_loss
            + cfg.prefix_coef * pref_loss
            + cfg.collision_coef * coll_loss
            + 0.20 * len_loss
        )
        if has_locked:
            anchor_loss = sender.imitation_loss(locked_cids, locked_syls)
            loss = loss + anchor_coef * anchor_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    # Evaluate final anchored dictionary
    sender.eval()
    receiver.eval()
    with torch.no_grad():
        w_oh, _, w_idx = sender.forward_concepts(all_cids, eval_mode=True)
        preds = receiver(w_oh).argmax(dim=-1)
        word_acc = (preds == all_cids).float().mean().item()

    c_cpu = all_cids.cpu().tolist()
    p_cpu = preds.cpu().tolist()
    w_cpu = w_idx.cpu().tolist()
    f1 = compute_macro_f1(c_cpu, p_cpu, n_c)
    mcc = compute_mcc(c_cpu, p_cpu, n_c)

    # Check locked anchor preservation strictly
    locked_ok = 0
    drifted = []
    for i in locked_ids_list:
        gen_w = word_idx_to_text(w_cpu[i], cfg)
        if w_cpu[i] == wiki.entries[i].syls:
            locked_ok += 1
        else:
            drifted.append((wiki.entries[i].meaning, wiki.entries[i].word, gen_w))

    # Update ONLY non-locked entries
    texts = []
    for i, entry in enumerate(wiki.entries):
        if entry.status != "locked":
            entry.syls = w_cpu[i]
            entry.word = word_idx_to_text(w_cpu[i], cfg)
            entry.status = "candidate"
            entry.source = "emergent"
        texts.append(entry.word)

    homonyms = len(texts) - len(set(texts))
    wiki.version += 1
    save_wiki(wiki, wiki_dir)

    parent = os.path.dirname(ckpt_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "mode": "wiki",
            "sender": sender.state_dict(),
            "receiver": receiver.state_dict(),
        },
        ckpt_path,
    )

    print(
        f"Done in {time.time()-t0:.1f}s | WordAcc={word_acc*100:.1f}% | "
        f"MacroF1={f1:.3f} | MCC={mcc:.3f} | Unique={len(set(texts))}/{n_c} | Homonyms={homonyms}"
    )
    if has_locked:
        print(f"Locked anchors preserved: {locked_ok}/{len(locked_ids_list)}")
        for name, expected, got in drifted:
            print(f"  [WARN] Anchor drifted for '{name}': expected '{expected}', model emitted '{got}'")
    print(f"Updated '{wiki_dir}/lexicon.json', '{wiki_dir}/DICTIONARY.md' (v{wiki.version}), and '{ckpt_path}'.")
    return sender, receiver, wiki