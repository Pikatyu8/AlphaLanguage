import os
import random
import time
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import CompactConfig, RecursiveSyntaxConfig
from src.v9_lexicon2k.grammar import PAD_TOK
from src.v15_recursive_syntax.syntax_gen import (
    RecDoc,
    SyntaxVocab,
    _pack_docs as pack_v1_docs,
    format_syntax_tree,
    load_syntax_vocab,
    sample_rec_doc,
    swap_causal_roles,
    swap_first_two_nodes,
)
from src.v15_recursive_syntax.syntax_net import (
    RecursiveSyntaxListener,
    _compute_loss,
    evaluate_recursive_listener,
    load_recursive_ckpt,
)
from src.v16_compact_lang.compact_codec import (
    compress_doc,
    generate_compact_dataset,
    measure_compression,
    pack_compact_docs,
    translate_compact_to_simplified,
)


def _as_rec_cfg(cfg: CompactConfig) -> RecursiveSyntaxConfig:
    return RecursiveSyntaxConfig(
        seed=cfg.seed,
        max_seq_len=cfg.max_seq_len,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        ckpt_path=cfg.ckpt_path,
    )


def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 7):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("    AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("    GL: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))


def _print_compression_report(st: Dict[str, float], label: str):
    print("\n" + "=" * 78)
    print(label)
    print("=" * 78)
    print(
        f"  Avg words:     Compact v2 = {st['v2_words']:5.1f}  |  "
        f"Simplified v1 = {st['v1_words']:5.1f} ({st['word_vs_v1']:+.1f}%)  |  "
        f"EN content = {st['en_words']:5.1f} ({st['word_vs_en']:+.1f}%)"
    )
    print(
        f"  Avg letters:   Compact v2 = {st['v2_chars']:5.1f}  |  "
        f"Simplified v1 = {st['v1_chars']:5.1f}  |  "
        f"EN content = {st['en_chars']:5.1f} ({st['char_vs_en']:+.1f}%)"
    )
    print(
        f"  Avg syllables: Compact v2 = {st['v2_syls']:5.1f}  |  "
        f"Simplified v1 = {st['v1_syls']:5.1f} ({st['syl_vs_v1']:+.1f}%)"
    )
    print(f"  Lossless Round-Trip (Compact v2 -> v1 == exact orig v1): {st['roundtrip']*100:.2f}%")


def train_compact_listener(
    sv: SyntaxVocab, cfg: CompactConfig, device: torch.device
) -> RecursiveSyntaxListener:
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval Compact v2 passages "
        f"(SOV + agglutinative + zero-marked, max_seq_len={cfg.max_seq_len})..."
    )
    x_tr, anc_tr, nm_tr, y_tr, wc_tr, _ = generate_compact_dataset(sv, cfg.train_docs, cfg.max_seq_len)
    x_ev, anc_ev, nm_ev, y_ev, wc_ev, ev_docs = generate_compact_dataset(sv, cfg.eval_docs, cfg.max_seq_len)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(
        f"Compact word counts: train avg={sum(wc_tr)/len(wc_tr):.1f} (max={max(wc_tr)}) | "
        f"eval avg={sum(wc_ev)/len(wc_ev):.1f} | Max syllable+space len: {max_obs}/{cfg.max_seq_len}"
    )

    _print_compression_report(measure_compression(sv, ev_docs), f"COMPRESSION & LOSSLESS AUDIT ({len(ev_docs)} passages)")

    model = RecursiveSyntaxListener(_as_rec_cfg(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = x_tr.size(0)

    print(
        f"\nTraining 4-layer Pre-LN CompactListener (reusing RecursiveSyntaxListener + PointerHead) "
        f"on {device} (bf16={use_bf16})\n"
    )
    print(
        f"{'Epoch':<7} | {'DocAll':<7} | {'Env':<6} | {'Nodes':<6} | "
        f"{'S2Caus':<6} | {'S3Cond':<6} | {'S4QA':<6} | {'RelMCC':<6} | {'Time'}"
    )
    print("-" * 74)
    t0 = time.time()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, cfg.batch_size):
            mb = perm[start : start + cfg.batch_size]
            bx = x_tr[mb].to(device)
            ba = anc_tr[mb].to(device)
            bnm = nm_tr[mb].to(device)
            by = {k: v[mb].to(device) for k, v in y_tr.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx, ba, bnm)
                loss = _compute_loss(out, by, bnm)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        if ep % 2 == 0 or ep == cfg.epochs:
            st = evaluate_recursive_listener(model, x_ev, anc_ev, nm_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | {st['doc_exact']*100:5.1f}%  | "
                f"{st['env_exact']*100:5.1f}% | {st['node_exact']*100:5.1f}% | "
                f"{st['s2_exact']*100:5.1f}% | {st['s3_exact']*100:5.1f}% | "
                f"{st['qa_exact']*100:5.1f}% | {st['rel_mcc']:6.3f} | {time.time()-t0:4.1f}s"
            )

    os.makedirs(os.path.dirname(cfg.ckpt_path) or ".", exist_ok=True)
    torch.save({"mode": "compact", "model": model.state_dict()}, cfg.ckpt_path)
    print(f"Saved model binary to '{cfg.ckpt_path}'")
    return model


@torch.no_grad()
def _eval_compact_swaps(
    model: RecursiveSyntaxListener,
    sv: SyntaxVocab,
    cfg: CompactConfig,
    device: torch.device,
    num_docs: int = 250,
) -> Dict[str, float]:
    model.eval()
    orig = [sample_rec_doc(depth=4) for _ in range(num_docs)]
    c_sw = [swap_causal_roles(d) for d in orig]
    n_sw = [swap_first_two_nodes(d) for d in orig]

    def run(docs: List[RecDoc]) -> Dict[str, List[int]]:
        x, anc, nm, y, _ = pack_compact_docs(sv, docs, cfg.max_seq_len)
        keys = ["s2_cause_idx", "s2_eff_idx", "s3_cond_idx", "s3_tgt_idx", "a_ans_kind"]
        preds: Dict[str, List[int]] = {k: [] for k in keys}
        for start in range(0, x.size(0), 128):
            out = model(
                x[start : start + 128].to(device),
                anc[start : start + 128].to(device),
                nm[start : start + 128].to(device),
            )
            for k in keys:
                preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())
        return {**{f"p_{k}": preds[k] for k in keys}, **{f"t_{k}": y[k].tolist() for k in keys}}

    ro, rc, rn = run(orig), run(c_sw), run(n_sw)
    causal_ok = sum(
        1 for i in range(num_docs)
        if ro["p_s2_cause_idx"][i] == ro["t_s2_cause_idx"][i]
        and ro["p_s2_eff_idx"][i] == ro["t_s2_eff_idx"][i]
        and rc["p_s2_cause_idx"][i] == rc["t_s2_cause_idx"][i]
        and rc["p_s2_eff_idx"][i] == rc["t_s2_eff_idx"][i]
    ) / max(1, num_docs)
    node_ok = sum(
        1 for i in range(num_docs)
        if all(
            ro[f"p_{k}"][i] == ro[f"t_{k}"][i] and rn[f"p_{k}"][i] == rn[f"t_{k}"][i]
            for k in ("s2_cause_idx", "s2_eff_idx", "s3_cond_idx", "s3_tgt_idx", "a_ans_kind")
        )
    ) / max(1, num_docs)
    return {"causal": causal_ok, "node": node_ok}


@torch.no_grad()
def _cross_tier_check(
    sv: SyntaxVocab,
    compact_model: RecursiveSyntaxListener,
    v1_model: RecursiveSyntaxListener | None,
    cfg: CompactConfig,
    device: torch.device,
    doc: RecDoc | None = None,
):
    if doc is None:
        doc = sample_rec_doc(depth=4)
    v2_al, v2_en = compress_doc(sv, doc)
    rt_doc, v1_al, v1_en = translate_compact_to_simplified(sv, v2_al)

    w2 = sum(len(c) for c in v2_al)
    w1 = sum(len(c) for c in v1_al)
    c2 = sum(len(w) for c in v2_al for w in c)
    c1 = sum(len(w) for c in v1_al for w in c)

    print("\n" + "=" * 78)
    print(f"3-TIER TRANSLATION DEMO (depth=4 | Compact v2: {w2}w/{c2}ch vs Simplified v1: {w1}w/{c1}ch)")
    print("=" * 78)
    print(format_syntax_tree(doc))

    labels = ["S1", "S2", "S3", "Q", "A"]
    print("\n[Compact AlphaLang v2 — SOV / agglutinative / zero-marked]")
    for lbl, aw, eg in zip(labels, v2_al, v2_en):
        print(f"  [{lbl}] ({len(aw)}w)")
        _print_interlinear(aw, eg)

    print("\n[Decompressed -> Simplified AlphaLang v1]")
    for lbl, aw, eg in zip(labels, v1_al, v1_en):
        print(f"  [{lbl}] ({len(aw)}w) {' '.join(aw)}")

    xc, ac, nmc, yc, _ = pack_compact_docs(sv, [doc], cfg.max_seq_len)
    oc = compact_model(xc.to(device), ac.to(device), nmc.to(device))
    ok_c = tot_c = 0
    for k, lg in oc.items():
        if k.startswith("aux_"):
            continue
        if k.startswith("node_"):
            for ni in range(doc.depth):
                tot_c += 1
                ok_c += int(int(lg[0, ni].argmax().item()) == int(yc[k][0, ni].item()))
        else:
            tot_c += 1
            ok_c += int(int(lg[0].argmax().item()) == int(yc[k][0].item()))
    print(f"\n  CompactListener (direct v2 syllables): {ok_c}/{tot_c} OK")

    if v1_model is not None:
        v1_cfg = RecursiveSyntaxConfig()
        xv, av, nmv, yv, _ = pack_v1_docs(sv, [rt_doc], v1_cfg.max_seq_len)
        ov = v1_model(xv.to(device), av.to(device), nmv.to(device))
        ok_v = tot_v = 0
        for k, lg in ov.items():
            if k.startswith("aux_"):
                continue
            if k.startswith("node_"):
                for ni in range(doc.depth):
                    tot_v += 1
                    ok_v += int(int(lg[0, ni].argmax().item()) == int(yv[k][0, ni].item()))
            else:
                tot_v += 1
                ok_v += int(int(lg[0].argmax().item()) == int(yv[k][0].item()))
        print(f"  Cross-tier v1 check (Compact -> v1 -> bin/alpha_recursive.bin): {ok_v}/{tot_v} OK")


def _run_all_evals(
    sv: SyntaxVocab,
    model: RecursiveSyntaxListener,
    cfg: CompactConfig,
    device: torch.device,
):
    x4, a4, nm4, y4, wc4, d4 = generate_compact_dataset(sv, 500, cfg.max_seq_len, fixed_depth=4)
    st = evaluate_recursive_listener(model, x4, a4, nm4, y4, device)
    _print_compression_report(
        measure_compression(sv, d4),
        f"DEPTH-4 COMPRESSION AUDIT (500 passages, avg={sum(wc4)/len(wc4):.1f}w)",
    )
    print(
        f"  Depth-4 Parse: DocAll(65)={st['doc_exact']*100:.1f}% | Env={st['env_exact']*100:.1f}% | "
        f"Nodes={st['node_exact']*100:.1f}% | S2={st['s2_exact']*100:.1f}% | "
        f"S3={st['s3_exact']*100:.1f}% | S4QA={st['qa_exact']*100:.1f}% | "
        f"RelMCC={st['rel_mcc']:.3f} | AnsF1={st['ans_f1']:.3f}"
    )
    sw = _eval_compact_swaps(model, sv, cfg, device, num_docs=250)
    print(
        f"  Adversarial Swaps (250 pairs): CausalSwap={sw['causal']*100:.1f}% | "
        f"NodeSwap={sw['node']*100:.1f}%"
    )


def run_compact_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = CompactConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    sv = load_syntax_vocab()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Compact v2 (SOV + agglutinative + zero-marked) on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        payload = torch.load(cfg.ckpt_path, map_location=device, weights_only=True)
        model = RecursiveSyntaxListener(_as_rec_cfg(cfg)).to(device)
        model.load_state_dict(payload["model"])
        print(f"Loaded model binary from '{cfg.ckpt_path}'")
    else:
        model = train_compact_listener(sv, cfg, device)

    v1_model: RecursiveSyntaxListener | None = None
    if os.path.exists(cfg.v1_ckpt_path):
        v1_model = load_recursive_ckpt(RecursiveSyntaxConfig(), device, cfg.v1_ckpt_path)

    _run_all_evals(sv, model, cfg, device)
    _cross_tier_check(sv, model, v1_model, cfg, device)

    print("\n" + "=" * 78)
    print("COMPACT ALPHALANG v2 INSPECTOR (Compact v2 <-> Simplified v1 <-> Syntax Tree)")
    print("1 - Fresh 3-tier demo (Compact v2 -> Simplified v1 -> dual neural check)")
    print("2 - Re-run Depth-4 compression & neural eval + swap tests")
    print("q - Quit")
    print("=" * 78)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Compact v2 Ready",
            "Compact AlphaLang v2 ready for command input.",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1 / 2 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _cross_tier_check(sv, model, v1_model, cfg, device)
        elif cmd == "2":
            _run_all_evals(sv, model, cfg, device)