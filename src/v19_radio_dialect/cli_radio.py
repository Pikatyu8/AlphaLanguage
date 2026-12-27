import os
import random
import time
from typing import Callable, Dict, List, Tuple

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
from src.v16_compact_lang.compact_codec import (
    compress_doc,
    generate_compact_dataset,
    pack_compact_docs,
)
from src.v19_radio_dialect.radio_codec import (
    apply_burst_deletion,
    apply_part_deletion,
    apply_real_deletion,
    apply_word_deletion,
    generate_radio_dataset,
    measure_radio_stats,
    pack_radio_docs,
    render_radio_doc,
    render_simple_radio_doc,
)

# Sub-parts where ALL 65 labels remain 100% recoverable via readback during training
_TRAIN_DROP_PARTS = ("s2_cause", "s2_eff", "s2_rb", "s3_cond", "s3_act", "s3_rb")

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
    batch_size: int,
    cfg: RadioConfig,
    device: torch.device,
    save_path: str,
    spans_tr: List[Dict[str, List[Tuple[int, int]]]] | None = None,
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
        f"\nTraining Hardened {label} (bs={batch_size}, L={max_seq_len}, "
        f"clean={cfg.clean_batch_prob*100:.0f}%, burst={cfg.burst_batch_prob*100:.0f}%, "
        f"part={cfg.part_drop_prob*100:.0f}%, word={cfg.word_drop_prob*100:.0f}%, "
        f"iid 0..{cfg.train_drop_max*100:.0f}%) on {device}\n"
    )
    print(
        f"{'Epoch':<7} | {'CleanAll':<8} | {'Env':<6} | {'Nodes':<6} | "
        f"{'S2Caus':<6} | {'S3Cond':<6} | {'S4QA':<6} | {'RelMCC':<6} | {'Time'}"
    )
    print("-" * 80)

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            mb = perm[s : s + batch_size]
            bx = x_tr[mb].to(device)
            ba = a_tr[mb].to(device)
            r = random.random()
            p_clean = cfg.clean_batch_prob
            p_burst = p_clean + cfg.burst_batch_prob
            p_part = p_burst + cfg.part_drop_prob
            p_word = p_part + cfg.word_drop_prob
            if r < p_clean:
                bx_n, ba_n = bx, ba
            elif r < p_burst:
                bx_n, ba_n = apply_burst_deletion(bx, ba, random.uniform(0.10, 0.45))
            elif r < p_part:
                if spans_tr is not None:
                    part = random.choice(_TRAIN_DROP_PARTS)
                    sp_mb = [spans_tr[i] for i in mb.tolist()]
                    bx_n, ba_n = apply_part_deletion(bx, ba, sp_mb, part)
                else:
                    bx_n, ba_n = apply_real_deletion(bx, ba, random.uniform(0.0, cfg.train_drop_max))
            elif r < p_word:
                bx_n, ba_n = apply_word_deletion(bx, ba, random.uniform(0.10, 0.45))
            else:
                bx_n, ba_n = apply_real_deletion(bx, ba, random.uniform(0.0, cfg.train_drop_max))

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
        if ep % 3 == 0 or ep == cfg.epochs:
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

def _train_radio_variant(
    sv: SyntaxVocab, cfg: RadioConfig, device: torch.device, variant: str
) -> RecursiveSyntaxListener:
    is_simple = variant == "simple"
    max_len = cfg.simple_max_seq_len if is_simple else cfg.max_seq_len
    bs = cfg.simple_batch_size if is_simple else cfg.batch_size
    save_path = cfg.simple_ckpt_path if is_simple else cfg.ckpt_path
    label = "SimpleRadioListener (Simple-R)" if is_simple else "CompactRadioListener (Compact-R)"
    mode_tag = "simple_radio" if is_simple else "compact_radio"

    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval "
        f"{'Simple-R' if is_simple else 'Compact-R'} passages (max_seq_len={max_len})..."
    )
    x_tr, a_tr, nm_tr, y_tr, wc_tr, _, sp_tr = generate_radio_dataset(
        sv, cfg.train_docs, max_len, variant=variant
    )
    x_ev, a_ev, nm_ev, y_ev, _, ev_docs, _ = generate_radio_dataset(
        sv, cfg.eval_docs, max_len, variant=variant
    )
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    st_r = measure_radio_stats(sv, ev_docs)
    print(
        f"Word avg={sum(wc_tr)/len(wc_tr):.1f} (max={max(wc_tr)}) | "
        f"Max tokens: {max_obs}/{max_len}"
    )
    if not is_simple:
        print(
            f"Length audit: v2={st_r['v2_w']:.1f}w ({st_r['v2_s']:.1f} syl) | "
            f"Compact-R={st_r['cr_w']:.1f}w ({st_r['cr_s']:.1f} syl, {st_r['cr_ratio_v2']:.2f}x v2) | "
            f"v1={st_r['v1_w']:.1f}w | Simple-R={st_r['sr_w']:.1f}w ({st_r['sr_ratio_v1']:.2f}x v1)"
        )
        print(
            f"Round-trip ({len(ev_docs)} docs): CR->v2={st_r['rt_cr_v2']*100:.2f}% | "
            f"CR->v1={st_r['rt_cr_v1']*100:.2f}% | SR->v1={st_r['rt_sr_v1']*100:.2f}% | "
            f"3+V words: v2={int(st_r['v2_3v'])}, CR={int(st_r['cr_3v'])} (seam={int(st_r['seam_3v'])}), "
            f"SR={int(st_r['sr_3v'])}"
        )

    return _train_noise_hardened_listener(
        label=label,
        mode_tag=mode_tag,
        x_tr=x_tr,
        a_tr=a_tr,
        nm_tr=nm_tr,
        y_tr=y_tr,
        x_ev=x_ev,
        a_ev=a_ev,
        nm_ev=nm_ev,
        y_ev=y_ev,
        max_seq_len=max_len,
        batch_size=bs,
        cfg=cfg,
        device=device,
        save_path=save_path,
        spans_tr=sp_tr,
    )

def train_noisy_v2_baseline(
    sv: SyntaxVocab, cfg: RadioConfig, device: torch.device
) -> RecursiveSyntaxListener:
    v2_max_len = CompactConfig().max_seq_len
    print(
        f"\nBuilding {cfg.train_docs:,} train / {cfg.eval_docs:,} eval Compact v2 passages "
        f"(fair ablation baseline, max_seq_len={v2_max_len})..."
    )
    x_tr, a_tr, nm_tr, y_tr, wc_tr, _ = generate_compact_dataset(sv, cfg.train_docs, v2_max_len)
    x_ev, a_ev, nm_ev, y_ev, _, _ = generate_compact_dataset(sv, cfg.eval_docs, v2_max_len)
    max_obs = int((x_tr != PAD_TOK).sum(dim=1).max().item())
    print(f"Compact v2 word avg={sum(wc_tr)/len(wc_tr):.1f} | Max tokens: {max_obs}/{v2_max_len}")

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
        batch_size=cfg.batch_size,
        cfg=cfg,
        device=device,
        save_path=cfg.noisy_v2_ckpt_path,
        spans_tr=None,
    )

@torch.no_grad()
def _predict_keys(
    model: RecursiveSyntaxListener,
    x: torch.Tensor,
    anc: torch.Tensor,
    nm: torch.Tensor,
    keys: List[str],
    corrupt_fn: Callable[[torch.Tensor, torch.Tensor, List[int]], Tuple[torch.Tensor, torch.Tensor]] | None,
    device: torch.device,
) -> Dict[str, List]:
    model.eval()
    bs = 96
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    preds: Dict[str, List] = {k: [] for k in keys}
    for s in range(0, x.size(0), bs):
        idxs = list(range(s, min(s + bs, x.size(0))))
        bx = x[s : s + bs].to(device)
        ba = anc[s : s + bs].to(device)
        if corrupt_fn is not None:
            bx, ba = corrupt_fn(bx, ba, idxs)
        bnm = nm[s : s + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = model(bx, ba, bnm)
        for k in keys:
            preds[k].extend(out[k].argmax(dim=-1).cpu().tolist())
    return preds

_EVAL_KEYS = [
    "s2_causal_conn", "s2_eff_conn", "s2_cause_idx", "s2_eff_idx", "s2_cause_neg", "s2_eff_neg",
    "s3_cond_idx", "s3_cond_neg", "s3_act_neg", "s3_tgt_idx",
    "q_q_type", "a_ans_kind", "a_ans_pol", "node_polarity",
]

def _score_safety(
    preds: Dict[str, List],
    y: Dict[str, torch.Tensor],
    nm: torch.Tensor,
) -> Dict[str, float]:
    n = nm.size(0)
    nm_cpu = nm.tolist()
    s3_ok = sum(
        1
        for i in range(n)
        if preds["s3_cond_neg"][i] == int(y["s3_cond_neg"][i].item())
        and preds["s3_act_neg"][i] == int(y["s3_act_neg"][i].item())
        and preds["s3_tgt_idx"][i] == int(y["s3_tgt_idx"][i].item())
    ) / max(1, n)

    all_hits = all_tot = unl_hits = unl_tot = 0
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
        return f"{'-':^13s}"
    return f"{res['s3_act']*100:5.1f}%/{res['neg_all']*100:5.1f}%"

def _eval_leave_one_part_out(
    name: str,
    model: RecursiveSyntaxListener,
    x: torch.Tensor,
    anc: torch.Tensor,
    nm: torch.Tensor,
    y: Dict[str, torch.Tensor],
    spans: List[Dict[str, List[Tuple[int, int]]]],
    device: torch.device,
):
    n = x.size(0)
    print("\n" + "=" * 78)
    print(f"LEAVE-ONE-PART-OUT ABLATION: {name} (target >= 85.0% per recoverable part)")
    print("=" * 78)
    print(f"{'Dropped Part':<16} | {'Metric':<18} | {'Acc':<7} | {'Status'}")
    print("-" * 62)

    def exact_subset(preds: Dict[str, List], ks: List[str], idxs: List[int]) -> float:
        if not idxs:
            return 0.0
        hits = sum(
            1 for i in idxs if all(preds[k][i] == int(y[k][i].item()) for k in ks)
        )
        return hits / len(idxs)

    specs: List[Tuple[str, str, List[str], str]] = [
        ("s1_env",   "S3_Action",    ["s3_cond_neg", "s3_act_neg", "s3_tgt_idx"], "check"),
        ("s1_n0",    "S2/S3 4-Pol",  ["s2_cause_neg", "s2_eff_neg", "s3_cond_neg", "s3_act_neg"], "check"),
        ("s1_n1",    "S2/S3 4-Pol",  ["s2_cause_neg", "s2_eff_neg", "s3_cond_neg", "s3_act_neg"], "check"),
        ("s1_n2",    "S2/S3 4-Pol",  ["s2_cause_neg", "s2_eff_neg", "s3_cond_neg", "s3_act_neg"], "check"),
        ("s1_n3",    "S2/S3 4-Pol",  ["s2_cause_neg", "s2_eff_neg", "s3_cond_neg", "s3_act_neg"], "check"),
        ("s2_conn",  "S2 Args+Pol",  ["s2_cause_idx", "s2_eff_idx", "s2_cause_neg", "s2_eff_neg"], "check"),
        ("s2_cause", "S2 Cause+Pol", ["s2_cause_idx", "s2_cause_neg"], "check"),
        ("s2_eff",   "S2 Eff+Pol",   ["s2_eff_idx", "s2_eff_neg"], "check"),
        ("s2_rb",    "S2 Exact(6)",  ["s2_causal_conn", "s2_eff_conn", "s2_cause_idx", "s2_eff_idx", "s2_cause_neg", "s2_eff_neg"], "check"),
        ("s3_cond",  "S3 Cond+Pol",  ["s3_cond_idx", "s3_cond_neg"], "check"),
        ("s3_act",   "S3 Tgt+Pol",   ["s3_tgt_idx", "s3_act_neg"], "check"),
        ("s3_rb",    "S3 Action",    ["s3_cond_neg", "s3_act_neg", "s3_tgt_idx"], "check"),
        ("s4_q",     "S3 Action",    ["s3_cond_neg", "s3_act_neg", "s3_tgt_idx"], "check"),
        ("s4_a",     "S3 Action",    ["s3_cond_neg", "s3_act_neg", "s3_tgt_idx"], "check"),
        ("s3_all",   "S3_Act(q!=2)", ["s3_cond_neg", "s3_act_neg", "s3_tgt_idx"], "ceiling"),
    ]

    for part, metric_lbl, ks, mode in specs:
        pr = _predict_keys(
            model,
            x,
            anc,
            nm,
            _EVAL_KEYS,
            lambda bx, ba, idxs, p=part: apply_part_deletion(bx, ba, [spans[i] for i in idxs], p),
            device,
        )
        if mode == "ceiling":
            idxs = [i for i in range(n) if int(y["q_q_type"][i].item()) != 2]
        elif part.startswith("s1_n"):
            ni = int(part[-1])
            idxs = [i for i in range(n) if bool(nm[i, ni].item())]
        else:
            idxs = list(range(n))

        acc = exact_subset(pr, ks, idxs)
        if mode == "ceiling":
            status = "CEILING CHECK (unrecoverable -> no leak!)"
        else:
            status = "PASS" if acc >= 0.85 else "FAIL (<85%)"
        print(f"{part:<16} | {metric_lbl:<18} | {acc*100:5.1f}%  | {status}")

def _run_noise_benchmark(
    sv: SyntaxVocab,
    cr_model: RecursiveSyntaxListener,
    sr_model: RecursiveSyntaxListener | None,
    v2_noisy_model: RecursiveSyntaxListener | None,
    v2_model: RecursiveSyntaxListener | None,
    v1_model: RecursiveSyntaxListener | None,
    radio_cfg: RadioConfig,
    device: torch.device,
    num_docs: int = 400,
):
    docs = [sample_rec_doc() for _ in range(num_docs)]
    xcr, acr, nmcr, ycr, _, sp_cr = pack_radio_docs(sv, docs, radio_cfg.max_seq_len, variant="compact")
    xsr, asr, nmsr, ysr, _, sp_sr = (
        pack_radio_docs(sv, docs, radio_cfg.simple_max_seq_len, variant="simple")
        if sr_model is not None
        else (None, None, None, None, None, None)
    )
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
    for lbl, m, xx, aa, nmm, yy in [
        ("Compact-R", cr_model, xcr, acr, nmcr, ycr),
        ("Simple-R ", sr_model, xsr, asr, nmsr, ysr),
        ("Noisy v2 ", v2_noisy_model, xc, ac, nmc, yc),
    ]:
        if m is None or xx is None or aa is None or nmm is None or yy is None:
            continue
        cr = evaluate_recursive_listener(m, xx, aa, nmm, yy, device)
        print(
            f"  {lbl}: DocAll={cr['doc_exact']*100:5.1f}% | Env={cr['env_exact']*100:5.1f}% | "
            f"Nodes={cr['node_exact']*100:5.1f}% | S2={cr['s2_exact']*100:5.1f}% | "
            f"S3={cr['s3_exact']*100:5.1f}% | S4QA={cr['qa_exact']*100:5.1f}% | RelMCC={cr['rel_mcc']:.3f}"
        )

    def sweep(title: str, levels: Tuple[float, ...], make_fn):
        print("\n" + "=" * 78)
        print(title)
        print("Columns show: S3_Action / NegAcc(all 5 bits)")
        print("=" * 78)
        print(
            f"{'Rate':<6} | {'Compact-R':<13} | {'Simple-R':<13} | {'Noisy v2':<13} | "
            f"{'Clean v2':<13} | {'Clean v1':<13}"
        )
        print("-" * 82)
        last: Dict[str, Dict[str, float] | None] = {}
        for lv in levels:
            fn = make_fn(lv)
            row: Dict[str, Dict[str, float] | None] = {}
            for key, m, xx, aa, nmm, yy in [
                ("Compact-R", cr_model, xcr, acr, nmcr, ycr),
                ("Simple-R", sr_model, xsr, asr, nmsr, ysr),
                ("Noisy v2", v2_noisy_model, xc, ac, nmc, yc),
                ("Clean v2", v2_model, xc, ac, nmc, yc),
                ("Clean v1", v1_model, xv, av, nmv, yv),
            ]:
                if m is None or xx is None or aa is None or nmm is None or yy is None:
                    row[key] = None
                else:
                    pr = _predict_keys(m, xx, aa, nmm, _EVAL_KEYS, fn, device)
                    row[key] = _score_safety(pr, yy, nmm)
            print(
                f"{lv*100:4.0f}%  | {_fmt_pair(row['Compact-R'])} | {_fmt_pair(row['Simple-R'])} | "
                f"{_fmt_pair(row['Noisy v2'])} | {_fmt_pair(row['Clean v2'])} | {_fmt_pair(row['Clean v1'])}"
            )
            last = row
        unl_parts = [f"{k}={v['neg_unl']*100:.1f}%" for k, v in last.items() if v is not None]
        print(f"  Unleaked Neg @{levels[-1]*100:.0f}%: " + " | ".join(unl_parts))

    sweep(
        f"I.I.D. SYLLABLE DELETION ({num_docs} passages, 0%..50%, shifted left)",
        (0.0, 0.10, 0.20, 0.30, 0.40, 0.50),
        lambda lv: (lambda bx, ba, _, p=lv: apply_real_deletion(bx, ba, p)),
    )
    sweep(
        f"WHOLE-WORD DELETION ({num_docs} passages, 10%..50%, shifted left)",
        (0.10, 0.25, 0.40, 0.50),
        lambda lv: (lambda bx, ba, _, p=lv: apply_word_deletion(bx, ba, p)),
    )
    sweep(
        f"CONTIGUOUS STATIC BURST LOSS ({num_docs} passages, 20%..50% wiped span)",
        (0.20, 0.35, 0.50),
        lambda lv: (lambda bx, ba, _, p=lv: apply_burst_deletion(bx, ba, p)),
    )

    _eval_leave_one_part_out("Compact-R", cr_model, xcr, acr, nmcr, ycr, sp_cr, device)
    if sr_model is not None and xsr is not None and asr is not None and nmsr is not None and ysr is not None and sp_sr is not None:
        _eval_leave_one_part_out("Simple-R", sr_model, xsr, asr, nmsr, ysr, sp_sr, device)

def _show_5way_sample(sv: SyntaxVocab):
    doc = sample_rec_doc(depth=2)
    v2_al, _ = compress_doc(sv, doc)
    cr_al = render_radio_doc(sv, doc)
    v1_al, v1_en = render_rec_doc(sv, doc)
    sr_al = render_simple_radio_doc(sv, doc)

    print("\n" + "=" * 78)
    print("5-WAY DIALECT COMPARISON (same exact meaning, depth=2)")
    print("=" * 78)
    for lbl, c2, cr, c1, sr, ce in zip(["S1", "S2", "S3", "Q", "A"], v2_al, cr_al, v1_al, sr_al, v1_en):
        print(f"\n[{lbl}]")
        print(f"  Compact v2 ({len(c2):2d}w): {' '.join(c2)}")
        print(f"  Compact-R  ({len(cr):2d}w): {' '.join(cr)}")
        print(f"  Simple  v1 ({len(c1):2d}w): {' '.join(c1)}")
        print(f"  Simple-R   ({len(sr):2d}w): {' '.join(sr)}")
        print(f"  English gl:      {' '.join(ce)}")

def run_radio_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = RadioConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    sv = load_syntax_vocab()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Dual Radio Dialects (Compact-R & Simple-R) on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        cr_model = _load_listener_ckpt(
            cfg.max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers, device, cfg.ckpt_path
        )
        sr_model = (
            _load_listener_ckpt(
                cfg.simple_max_seq_len, cfg.d_model, cfg.nhead, cfg.num_layers, device, cfg.simple_ckpt_path
            )
            if os.path.exists(cfg.simple_ckpt_path)
            else None
        )
    else:
        cr_model = _train_radio_variant(sv, cfg, device, variant="compact")
        sr_model = _train_radio_variant(sv, cfg, device, variant="simple")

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

    _run_noise_benchmark(sv, cr_model, sr_model, v2_noisy_model, v2_model, v1_model, cfg, device, num_docs=400)
    _show_5way_sample(sv)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Dual Radio Ready",
            "Compact-R & Simple-R benchmarks complete.",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    print("\n" + "=" * 78)
    print("DUAL RADIO INSPECTOR (Compact v2 / Compact-R / Simple v1 / Simple-R / English)")
    print("1 - Show a fresh 5-way dialect comparison")
    print("2 - Re-run full noise suite (i.i.d. 0..50%, word, burst, leave-one-part-out)")
    print("3 - Train & cache fair Noisy v2 ablation baseline (bin/alpha_compact_noisy.bin)")
    print("q - Quit")
    print("=" * 78)

    while True:
        cmd = input("\nSelect command [1 / 2 / 3 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _show_5way_sample(sv)
        elif cmd == "2":
            _run_noise_benchmark(
                sv, cr_model, sr_model, v2_noisy_model, v2_model, v1_model, cfg, device, num_docs=400
            )
        elif cmd == "3":
            v2_noisy_model = train_noisy_v2_baseline(sv, cfg, device)
            _run_noise_benchmark(
                sv, cr_model, sr_model, v2_noisy_model, v2_model, v1_model, cfg, device, num_docs=400
            )