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
from src.v16_compact_lang.compact_codec import (
    compress_doc,
    generate_compact_dataset,
    pack_compact_docs,
)
from src.v19_radio_dialect.radio_codec import (
    apply_real_deletion,
    generate_radio_dataset,
    measure_radio_stats,
    pack_radio_docs,
    render_radio_doc,
)


def _as_rec_cfg(
    max_seq_len: int,
    d_model: int = 192,
    nhead: int = 6,
    num_layers: int = 4,
) -> RecursiveSyntaxConfig:
    return RecursiveSyntaxConfig(
        max_seq_len=max_seq_len, d_model=d_model, nhead=nhead, num_layers=num_layers
    )


def _load_listener_ckpt(
    max_seq_len: int,
    d_model: int,
    nhead: int,
    num_layers: int,
    device: torch.device,
    path: str,
) -> RecursiveSyntaxListener:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = RecursiveSyntaxListener(
        _as_rec_cfg(max_seq_len, d_model, nhead, num_layers)
    ).to(device)
    model.load_state_dict(payload["model"])
    print(f"Loaded model binary from '{path}'")
    return model


def _train_noise_hardened_listener(
    label: str,
    mode_tag: str,
    x_tr: torch.Tensor,
    a_tr: torch.Tensor,
    nm_tr: torch.Tensor,
    y_tr: Dict[str, torch.Tensor],
    x_ev: torch.Tensor,
    a_ev: torch.Tensor,
    nm_ev: torch.Tensor,
    y_ev: Dict[str, torch.Tensor],
    max_seq_len: int,
    cfg: RadioConfig,
    device: torch.device,
    save_path: str,
) -> RecursiveSyntaxListener:
    model = RecursiveSyntaxListener(
        _as_rec_cfg(max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = x_tr.size(0)
    t0 = time.time()

    print(
        f"\nTraining True-Deletion Hardened {label} "
        f"({cfg.clean_batch_prob*100:.0f}% clean / "
        f"{(1.0-cfg.clean_batch_prob)*100:.0f}% delete 0..{cfg.train_drop_max*100:.0f}%) "
        f"on {device} (bf16={use_bf16})\n"
    )
    print(
        f"{'Epoch':<7} | {'CleanAll':<8} | {'Env':<6} | {'Nodes':<6} | "
        f"{'S2Caus':<6} | {'S3Cond':<6} | {'S4QA':<6} | {'RelMCC':<6} | {'Time'}"
    )
    print("-" * 80)

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, cfg.batch_size):
            mb = perm[s : s + cfg.batch_size]
            bx = x_tr[mb].to(device)
            ba = a_tr[mb].to(device)
            dp = (
                0.0
                if random.random() < cfg.clean_batch_prob
                else random.uniform(0.0, cfg.train_drop_max)
            )
            bx_n, ba_n = apply_real_deletion(bx, ba, dp)
            bnm = nm_tr[mb].to(device)
            by = {k: v[mb].to(device) for k, v in y_tr.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(bx_n, ba_n, bnm)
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
                f"{st['env_exact']*100:5.1f}% | {st['node_exact']*100:5.1f}% | "
                f"{st['s2_exact']*100:5.1f}% | {st['s3_exact']*100:5.1f}% | "
                f"{st['qa_exact']*100:5.1f}% | {st['rel_mcc']:6.3f} | {time.time()-t0:4.1f}s"
            )

    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save({"mode": mode_tag, "model": model.state_dict()}, save_path)
    print(f"Saved model binary to '{save_path}'")
    return model


def train_radio_listener(
    sv: SyntaxVocab, cfg: RadioConfig, device: torch.device
) -> RecursiveSyntaxListener:
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval Compact-R passages "
        f"(radio dialect of Compact v2, max_seq_len={cfg.max_seq_len})..."
    )
    x_tr, a_tr, nm_tr, y_tr, wc_tr, _ = generate_radio_dataset(sv, cfg.train_docs, cfg.max_seq_len)
    x_ev, a_ev, nm_ev, y_ev, _, ev_docs = generate_radio_dataset(sv, cfg.eval_docs, cfg.max_seq_len)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    st_r = measure_radio_stats(sv, ev_docs)
    print(
        f"Compact-R word avg={sum(wc_tr)/len(wc_tr):.1f} (max={max(wc_tr)}) | "
        f"Max tokens: {max_obs}/{cfg.max_seq_len} | "
        f"Round-trip R->v2: {st_r['rt_v2']*100:.2f}% | R->v1: {st_r['rt_v1']*100:.2f}%"
    )
    print(
        f"Dialect length: Compact v2={st_r['v2_w']:.1f}w ({st_r['v2_s']:.1f} syl) | "
        f"Compact-R={st_r['vr_w']:.1f}w ({st_r['vr_s']:.1f} syl, {st_r['overhead_vs_v2']:+.1f}% vs v2, "
        f"{st_r['overhead_vs_v1']:+.1f}% vs v1) | Simple v1={st_r['v1_w']:.1f}w ({st_r['v1_s']:.1f} syl)"
    )
    print(
        f"3+ vowel words ({len(ev_docs)} docs): Compact v2={int(st_r['v2_3v'])} | "
        f"Compact-R={int(st_r['vr_3v'])} (affix-seam violations: {int(st_r['seam_3v'])})"
    )

    return _train_noise_hardened_listener(
        label="CompactRadioListener (Compact-R)",
        mode_tag="compact_radio",
        x_tr=x_tr,
        a_tr=a_tr,
        nm_tr=nm_tr,
        y_tr=y_tr,
        x_ev=x_ev,
        a_ev=a_ev,
        nm_ev=nm_ev,
        y_ev=y_ev,
        max_seq_len=cfg.max_seq_len,
        cfg=cfg,
        device=device,
        save_path=cfg.ckpt_path,
    )


def train_noisy_v2_baseline(
    sv: SyntaxVocab, cfg: RadioConfig, device: torch.device
) -> RecursiveSyntaxListener:
    v2_max_len = CompactConfig().max_seq_len
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval Compact v2 passages "
        f"(fair true-deletion ablation, max_seq_len={v2_max_len})..."
    )
    x_tr, a_tr, nm_tr, y_tr, wc_tr, _ = generate_compact_dataset(sv, cfg.train_docs, v2_max_len)
    x_ev, a_ev, nm_ev, y_ev, _, _ = generate_compact_dataset(sv, cfg.eval_docs, v2_max_len)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(
        f"Compact v2 word avg={sum(wc_tr)/len(wc_tr):.1f} (max={max(wc_tr)}) | "
        f"Max tokens: {max_obs}/{v2_max_len}"
    )

    return _train_noise_hardened_listener(
        label="NoisyV2Baseline (Compact v2)",
        mode_tag="compact_noisy",
        x_tr=x_tr,
        a_tr=a_tr,
        nm_tr=nm_tr,
        y_tr=y_tr,
        x_ev=x_ev,
        a_ev=a_ev,
        nm_ev=nm_ev,
        y_ev=y_ev,
        max_seq_len=v2_max_len,
        cfg=cfg,
        device=device,
        save_path=cfg.noisy_v2_ckpt_path,
    )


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
        bx, ba = apply_real_deletion(
            x[s : s + bs].to(device), anc[s : s + bs].to(device), drop_prob
        )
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

    all_hits = all_tot = 0
    unl_hits = unl_tot = 0
    for k in ("s2_cause_neg", "s2_eff_neg", "s3_cond_neg", "s3_act_neg"):
        for i in range(n):
            hit = int(preds[k][i] == int(y[k][i].item()))
            all_tot += 1
            all_hits += hit
            if k in ("s2_eff_neg", "s3_cond_neg"):
                unl_tot += 1
                unl_hits += hit
    for i in range(n):
        for ni in range(MAX_DEPTH):
            if nm_cpu[i][ni]:
                hit = int(preds["node_polarity"][i][ni] == int(y["node_polarity"][i, ni].item()))
                all_tot += 1
                all_hits += hit
                unl_tot += 1
                unl_hits += hit

    return {
        "s3_act": s3_ok,
        "neg_all": all_hits / max(1, all_tot),
        "neg_unl": unl_hits / max(1, unl_tot),
    }


def _fmt_pair(res: Dict[str, float] | None) -> str:
    if res is None:
        return f"{'-':^15s}"
    return f"{res['s3_act']*100:6.1f}%/{res['neg_all']*100:5.1f}% "


def _run_noise_benchmark(
    sv: SyntaxVocab,
    radio_model: RecursiveSyntaxListener,
    v2_noisy_model: RecursiveSyntaxListener | None,
    v2_model: RecursiveSyntaxListener | None,
    v1_model: RecursiveSyntaxListener | None,
    radio_cfg: RadioConfig,
    device: torch.device,
    num_docs: int = 400,
):
    docs = [sample_rec_doc() for _ in range(num_docs)]
    xr, ar, nmr, yr, _ = pack_radio_docs(sv, docs, radio_cfg.max_seq_len)
    need_v2 = (v2_model is not None) or (v2_noisy_model is not None)
    xc, ac, nmc, yc, _ = (
        pack_compact_docs(sv, docs, CompactConfig().max_seq_len)
        if need_v2
        else (None, None, None, None, None)
    )
    xv, av, nmv, yv, _ = (
        pack_v1_docs(sv, docs, RecursiveSyntaxConfig().max_seq_len)
        if v1_model is not None
        else (None, None, None, None, None)
    )

    print("\n" + "=" * 78)
    print(f"CLEAN 65-HEAD PARSE CHECK ({num_docs} passages, 0% drop)")
    print("=" * 78)
    cr = evaluate_recursive_listener(radio_model, xr, ar, nmr, yr, device)
    print(
        f"  Compact-R: DocAll={cr['doc_exact']*100:5.1f}% | Env={cr['env_exact']*100:5.1f}% | "
        f"Nodes={cr['node_exact']*100:5.1f}% | S2={cr['s2_exact']*100:5.1f}% | "
        f"S3={cr['s3_exact']*100:5.1f}% | S4QA={cr['qa_exact']*100:5.1f}% | RelMCC={cr['rel_mcc']:.3f}"
    )
    if v2_noisy_model is not None and xc is not None and ac is not None and nmc is not None and yc is not None:
        cn = evaluate_recursive_listener(v2_noisy_model, xc, ac, nmc, yc, device)
        print(
            f"  Noisy v2:  DocAll={cn['doc_exact']*100:5.1f}% | Env={cn['env_exact']*100:5.1f}% | "
            f"Nodes={cn['node_exact']*100:5.1f}% | S2={cn['s2_exact']*100:5.1f}% | "
            f"S3={cn['s3_exact']*100:5.1f}% | S4QA={cn['qa_exact']*100:5.1f}% | RelMCC={cn['rel_mcc']:.3f}"
        )

    print("\n" + "=" * 78)
    print(f"TRUE-DELETION BENCHMARK ({num_docs} passages, shifted left, NO PAD/space leak)")
    print("Safety metrics: S3_Action (cond_neg+act_neg+tgt) / NegAcc (all 5 negation bits)")
    print("=" * 78)
    print(
        f"{'Del%':<6} | {'Compact-R S3/N':<15} | {'Noisy v2 S3/Neg':<15} | "
        f"{'Clean v2 S3/Neg':<15} | {'Clean v1 S3/Neg':<15}"
    )
    print("-" * 78)

    last_20: Dict[str, Dict[str, float] | None] = {}
    for dp in (0.0, 0.05, 0.10, 0.15, 0.20):
        rr = _eval_dialect_under_noise(radio_model, xr, ar, nmr, yr, dp, device)
        rv2n = (
            _eval_dialect_under_noise(v2_noisy_model, xc, ac, nmc, yc, dp, device)
            if v2_noisy_model is not None and xc is not None and ac is not None and nmc is not None and yc is not None
            else None
        )
        rv2 = (
            _eval_dialect_under_noise(v2_model, xc, ac, nmc, yc, dp, device)
            if v2_model is not None and xc is not None and ac is not None and nmc is not None and yc is not None
            else None
        )
        rv1 = (
            _eval_dialect_under_noise(v1_model, xv, av, nmv, yv, dp, device)
            if v1_model is not None and xv is not None and av is not None and nmv is not None and yv is not None
            else None
        )
        print(
            f"{dp*100:4.0f}%  | {_fmt_pair(rr)} | {_fmt_pair(rv2n)} | "
            f"{_fmt_pair(rv2)} | {_fmt_pair(rv1)}"
        )
        if dp == 0.20:
            last_20 = {"Compact-R": rr, "Noisy v2": rv2n, "Clean v2": rv2, "Clean v1": rv1}

    parts = [
        f"{k}={v['neg_unl']*100:.1f}%"
        for k, v in last_20.items()
        if v is not None
    ]
    print(f"\n  Unleaked Neg @20% true delete (node/s2e/s3c, never in S4): " + " | ".join(parts))


def _show_4way_sample(sv: SyntaxVocab):
    doc = sample_rec_doc(depth=2)
    v2_al, _ = compress_doc(sv, doc)
    vr_al = render_radio_doc(sv, doc)
    v1_al, v1_en = render_rec_doc(sv, doc)

    print("\n" + "=" * 78)
    print("4-WAY DIALECT COMPARISON (same exact meaning, depth=2)")
    print("=" * 78)
    for lbl, c2, cr, c1, ce in zip(["S1", "S2", "S3", "Q", "A"], v2_al, vr_al, v1_al, v1_en):
        print(f"\n[{lbl}]")
        print(f"  Compact v2 ({len(c2):2d}w): {' '.join(c2)}")
        print(f"  Compact-R  ({len(cr):2d}w): {' '.join(cr)}")
        print(f"  Simple  v1 ({len(c1):2d}w): {' '.join(c1)}")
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
    print(f"Starting AlphaLanguage Compact-R Radio Dialect on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        radio_model = _load_listener_ckpt(
            cfg.max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers, device, cfg.ckpt_path
        )
    else:
        radio_model = train_radio_listener(sv, cfg, device)

    v2_cfg = CompactConfig()
    v2_model = (
        _load_listener_ckpt(
            v2_cfg.max_seq_len, v2_cfg.d_model, v2_cfg.nhead, v2_cfg.num_layers, device, v2_cfg.ckpt_path
        )
        if os.path.exists(v2_cfg.ckpt_path)
        else None
    )
    v2_noisy_model = (
        _load_listener_ckpt(
            v2_cfg.max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers, device, cfg.noisy_v2_ckpt_path
        )
        if os.path.exists(cfg.noisy_v2_ckpt_path)
        else None
    )
    v1_cfg = RecursiveSyntaxConfig()
    v1_model = (
        load_recursive_ckpt(v1_cfg, device, v1_cfg.ckpt_path)
        if os.path.exists(v1_cfg.ckpt_path)
        else None
    )

    _run_noise_benchmark(sv, radio_model, v2_noisy_model, v2_model, v1_model, cfg, device, num_docs=400)
    _show_4way_sample(sv)

    print("\n" + "=" * 78)
    print("COMPACT-R INSPECTOR (Compact v2 <-> Compact-R <-> Simple v1 <-> English)")
    print("1 - Show a fresh 4-way dialect comparison")
    print("2 - Re-run true-deletion benchmark (0% / 5% / 10% / 15% / 20%)")
    print("3 - Train & cache fair Noisy v2 ablation baseline (bin/alpha_compact_noisy.bin)")
    print("q - Quit")
    print("=" * 78)

    notify_ready("AlphaLanguage - Compact-R Ready", "Compact-R true-deletion benchmark complete.")

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _show_4way_sample(sv)
        elif cmd == "2":
            _run_noise_benchmark(
                sv, radio_model, v2_noisy_model, v2_model, v1_model, cfg, device, num_docs=400
            )
        elif cmd == "3":
            v2_noisy_model = train_noisy_v2_baseline(sv, cfg, device)
            _run_noise_benchmark(
                sv, radio_model, v2_noisy_model, v2_model, v1_model, cfg, device, num_docs=400
            )