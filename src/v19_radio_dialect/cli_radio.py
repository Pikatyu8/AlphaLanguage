import os
import random
import time
from typing import Dict, List

import torch

from src.core.alarm import notify_ready
from src.core.config import CompactConfig, RadioConfig, RecursiveSyntaxConfig
from src.v9_lexicon2k.grammar import PAD_TOK
from src.v15_recursive_syntax.syntax_gen import (
    MAX_DEPTH,
    RecDoc,
    SyntaxVocab,
    _pack_docs as pack_v1_docs,
    load_syntax_vocab,
    render_rec_doc,
    sample_rec_doc,
)
from src.v15_recursive_syntax.syntax_net import (
    RecursiveSyntaxListener,
    _compute_loss,
    evaluate_recursive_listener,
    load_recursive_ckpt,
)
from src.v16_compact_lang.compact_codec import compress_doc, pack_compact_docs
from src.v19_radio_dialect.radio_codec import (
    apply_channel_noise,
    generate_radio_dataset,
    measure_radio_stats,
    pack_radio_docs,
    render_radio_doc,
)


def _as_rec_cfg(max_seq_len: int, d_model: int = 192, nhead: int = 6, num_layers: int = 4) -> RecursiveSyntaxConfig:
    return RecursiveSyntaxConfig(
        max_seq_len=max_seq_len, d_model=d_model, nhead=nhead, num_layers=num_layers
    )


def train_radio_listener(
    sv: SyntaxVocab, cfg: RadioConfig, device: torch.device
) -> RecursiveSyntaxListener:
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval AlphaLang-R passages "
        f"(noise-robust framing + S3 readback, max_seq_len={cfg.max_seq_len})..."
    )
    x_tr, a_tr, nm_tr, y_tr, wc_tr, _ = generate_radio_dataset(sv, cfg.train_docs, cfg.max_seq_len)
    x_ev, a_ev, nm_ev, y_ev, _, ev_docs = generate_radio_dataset(sv, cfg.eval_docs, cfg.max_seq_len)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    st_r = measure_radio_stats(sv, ev_docs)
    print(
        f"Radio word avg={sum(wc_tr)/len(wc_tr):.1f} (max={max(wc_tr)}) | "
        f"Max tokens: {max_obs}/{cfg.max_seq_len} | "
        f"Round-trip Radio->v1: {st_r['roundtrip']*100:.2f}%"
    )
    print(
        f"Dialect length comparison: Compact v2={st_r['v2_w']:.1f}w ({st_r['v2_s']:.1f} syl) | "
        f"Simplified v1={st_r['v1_w']:.1f}w ({st_r['v1_s']:.1f} syl) | "
        f"Radio vR={st_r['vr_w']:.1f}w ({st_r['vr_s']:.1f} syl, {st_r['overhead_vs_v1']:+.1f}% vs v1, "
        f"{st_r['overhead_vs_v2']:+.1f}% vs v2)"
    )

    model = RecursiveSyntaxListener(_as_rec_cfg(cfg.max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = x_tr.size(0)
    t0 = time.time()

    print(
        f"\nTraining Noise-Hardened RadioListener (random syllable drop 0..{cfg.train_drop_max*100:.0f}%) "
        f"on {device} (bf16={use_bf16})\n"
    )
    print(f"{'Epoch':<7} | {'CleanAll':<8} | {'S2Caus':<6} | {'S3Cond':<6} | {'S4QA':<6} | {'RelMCC':<6} | {'Time'}")
    print("-" * 64)

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, cfg.batch_size):
            mb = perm[s : s + cfg.batch_size]
            bx = x_tr[mb].to(device)
            # Sample per-batch noise level uniformly across [0, train_drop_max]
            dp = random.uniform(0.0, cfg.train_drop_max)
            bx_n = apply_channel_noise(bx, dp)
            ba = a_tr[mb].to(device)
            bnm = nm_tr[mb].to(device)
            by = {k: v[mb].to(device) for k, v in y_tr.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx_n, ba, bnm)
                loss = _compute_loss(out, by, bnm)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        if ep % 2 == 0 or ep == cfg.epochs:
            st = evaluate_recursive_listener(model, x_ev, a_ev, nm_ev, y_ev, device)
            print(
                f"{f'{ep}/{cfg.epochs}':<7} | {st['doc_exact']*100:6.1f}%  | "
                f"{st['s2_exact']*100:5.1f}% | {st['s3_exact']*100:5.1f}% | "
                f"{st['qa_exact']*100:5.1f}% | {st['rel_mcc']:6.3f} | {time.time()-t0:4.1f}s"
            )

    parent = os.path.dirname(cfg.ckpt_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": "radio", "model": model.state_dict()}, cfg.ckpt_path)
    print(f"Saved model binary to '{cfg.ckpt_path}'")
    return model


@torch.no_grad()
def _eval_dialect_under_noise(
    model: RecursiveSyntaxListener,
    x: torch.Tensor,
    anc: torch.Tensor,
    nm: torch.Tensor,
    y: Dict[str, torch.Tensor],
    drop_prob: float,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    bs = 128
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    keys = ["s3_cond_neg", "s3_act_neg", "s3_tgt_idx", "s2_cause_neg", "s2_eff_neg", "node_polarity"]
    preds: Dict[str, List] = {k: [] for k in keys}

    for s in range(0, x.size(0), bs):
        bx = apply_channel_noise(x[s : s + bs].to(device), drop_prob)
        ba = anc[s : s + bs].to(device)
        bnm = nm[s : s + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bx, ba, bnm)
        for k in keys:
            preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())

    n = x.size(0)
    nm_cpu = nm.tolist()
    s3_ok = sum(
        1
        for i in range(n)
        if preds["s3_cond_neg"][i] == int(y["s3_cond_neg"][i].item())
        and preds["s3_act_neg"][i] == int(y["s3_act_neg"][i].item())
        and preds["s3_tgt_idx"][i] == int(y["s3_tgt_idx"][i].item())
    ) / max(1, n)

    neg_hits = neg_tot = 0
    for k in ("s2_cause_neg", "s2_eff_neg", "s3_cond_neg", "s3_act_neg"):
        for i in range(n):
            neg_tot += 1
            neg_hits += int(preds[k][i] == int(y[k][i].item()))
    for i in range(n):
        for ni in range(MAX_DEPTH):
            if nm_cpu[i][ni]:
                neg_tot += 1
                neg_hits += int(preds["node_polarity"][i][ni] == int(y["node_polarity"][i, ni].item()))

    return {"s3_act": s3_ok, "neg_acc": neg_hits / max(1, neg_tot)}


def _run_noise_benchmark(
    sv: SyntaxVocab,
    radio_model: RecursiveSyntaxListener,
    v1_model: RecursiveSyntaxListener | None,
    v2_model: RecursiveSyntaxListener | None,
    radio_cfg: RadioConfig,
    device: torch.device,
    num_docs: int = 400,
):
    docs = [sample_rec_doc() for _ in range(num_docs)]
    xr, ar, nmr, yr, _ = pack_radio_docs(sv, docs, radio_cfg.max_seq_len)
    xv, av, nmv, yv, _ = pack_v1_docs(sv, docs, RecursiveSyntaxConfig().max_seq_len) if v1_model else (None, None, None, None, None)
    xc, ac, nmc, yc, _ = pack_compact_docs(sv, docs, CompactConfig().max_seq_len) if v2_model else (None, None, None, None, None)

    print("\n" + "=" * 82)
    print(f"NOISY-CHANNEL BENCHMARK ({num_docs} passages, random syllable drop -> PAD)")
    print("Safety metrics: S3_Action (cond_neg+act_neg+tgt) & NegAcc (all 5 negation bits)")
    print("=" * 82)
    print(f"{'Drop%':<6} | {'Radio vR S3':<11} {'Neg':<6} | {'Simple v1 S3':<12} {'Neg':<6} | {'Compact v2 S3':<13} {'Neg'}")
    print("-" * 82)

    for dp in (0.0, 0.05, 0.10, 0.15, 0.20):
        rr = _eval_dialect_under_noise(radio_model, xr, ar, nmr, yr, dp, device)
        rv1 = (
            _eval_dialect_under_noise(v1_model, xv, av, nmv, yv, dp, device)
            if v1_model is not None and xv is not None and av is not None and nmv is not None and yv is not None
            else None
        )
        rv2 = (
            _eval_dialect_under_noise(v2_model, xc, ac, nmc, yc, dp, device)
            if v2_model is not None and xc is not None and ac is not None and nmc is not None and yc is not None
            else None
        )
        s1 = f"{rv1['s3_act']*100:10.1f}%  {rv1['neg_acc']*100:5.1f}%" if rv1 else "       -         - "
        s2 = f"{rv2['s3_act']*100:11.1f}%  {rv2['neg_acc']*100:5.1f}%" if rv2 else "        -         - "
        print(
            f"{dp*100:4.0f}%  | {rr['s3_act']*100:9.1f}%  {rr['neg_acc']*100:5.1f}% | {s1} | {s2}"
        )


def _show_4way_sample(sv: SyntaxVocab):
    doc = sample_rec_doc(depth=2)
    v2_al, _ = compress_doc(sv, doc)
    v1_al, v1_en = render_rec_doc(sv, doc)
    vr_al = render_radio_doc(sv, doc)

    print("\n" + "=" * 82)
    print("4-WAY DIALECT COMPARISON (same exact meaning, depth=2)")
    print("=" * 82)
    for lbl, c2, c1, cr, ce in zip(["S1", "S2", "S3", "Q", "A"], v2_al, v1_al, vr_al, v1_en):
        print(f"\n[{lbl}]")
        print(f"  Compact v2 ({len(c2):2d}w): {' '.join(c2)}")
        print(f"  Simple  v1 ({len(c1):2d}w): {' '.join(c1)}")
        print(f"  Radio   vR ({len(cr):2d}w): {' '.join(cr)}")
        print(f"  English gl:      {' '.join(ce)}")


def run_radio_mode(device: torch.device, eval_only: bool, ckpt_path: str | None):
    cfg = RadioConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    sv = load_syntax_vocab()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Radio Dialect (AlphaLang-R) on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        payload = torch.load(cfg.ckpt_path, map_location=device, weights_only=True)
        radio_model = RecursiveSyntaxListener(
            _as_rec_cfg(cfg.max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers)
        ).to(device)
        radio_model.load_state_dict(payload["model"])
        print(f"Loaded model binary from '{cfg.ckpt_path}'")
    else:
        radio_model = train_radio_listener(sv, cfg, device)

    v1_cfg = RecursiveSyntaxConfig()
    v1_model = load_recursive_ckpt(v1_cfg, device, v1_cfg.ckpt_path) if os.path.exists(v1_cfg.ckpt_path) else None

    v2_cfg = CompactConfig()
    v2_model: RecursiveSyntaxListener | None = None
    if os.path.exists(v2_cfg.ckpt_path):
        pl2 = torch.load(v2_cfg.ckpt_path, map_location=device, weights_only=True)
        v2_model = RecursiveSyntaxListener(_as_rec_cfg(v2_cfg.max_seq_len, v2_cfg.d_model, v2_cfg.nhead, v2_cfg.num_layers)).to(device)
        v2_model.load_state_dict(pl2["model"])
        print(f"Loaded model binary from '{v2_cfg.ckpt_path}'")

    _run_noise_benchmark(sv, radio_model, v1_model, v2_model, cfg, device, num_docs=400)
    _show_4way_sample(sv)

    print("\n" + "=" * 82)
    print("RADIO DIALECT INSPECTOR (Compact v2 <-> Simple v1 <-> Radio vR <-> English)")
    print("1 - Show a fresh 4-way dialect comparison")
    print("2 - Re-run noisy-channel benchmark (0% / 5% / 10% / 15% / 20% syllable drop)")
    print("q - Quit")
    print("=" * 82)

    notify_ready("AlphaLanguage - Radio Dialect Ready", "Radio vR noise benchmark complete.")

    while True:
        cmd = input("\nSelect command [1 / 2 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _show_4way_sample(sv)
        elif cmd == "2":
            _run_noise_benchmark(sv, radio_model, v1_model, v2_model, cfg, device, num_docs=400)