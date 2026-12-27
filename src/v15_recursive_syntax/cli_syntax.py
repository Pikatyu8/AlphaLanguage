import os
import random
from typing import List

import torch

from src.core.alarm import notify_ready
from src.core.config import RecursiveSyntaxConfig
from src.v11_ambient.ambient_vocab import AXIS_LOOKUP
from src.v15_recursive_syntax.syntax_gen import (
    CAUSAL_CONNS,
    COND_ADJS,
    EFF_CONNS,
    Q_TYPES,
    REL_WORDS,
    RecDoc,
    SyntaxVocab,
    _pack_docs,
    format_syntax_tree,
    generate_rec_dataset,
    load_syntax_vocab,
    render_rec_doc,
    sample_rec_doc,
    swap_causal_roles,
    swap_first_two_nodes,
)
from src.v15_recursive_syntax.syntax_net import (
    RecursiveSyntaxListener,
    evaluate_recursive_listener,
    evaluate_role_swaps,
    load_recursive_ckpt,
    train_recursive_listener,
)


def _print_interlinear(al_words: List[str], en_gloss: List[str], width: int = 8):
    for i in range(0, len(al_words), width):
        ac = al_words[i : i + width]
        ec = en_gloss[i : i + width]
        cols = [max(len(a), len(e)) + 2 for a, e in zip(ac, ec)]
        print("    AL: " + "".join(a.ljust(w) for a, w in zip(ac, cols)))
        print("    EN: " + "".join(e.ljust(w) for e, w in zip(ec, cols)))


def _print_report(title: str, st: dict[str, float]):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(
        f"  DocAll(65): {st['doc_exact']*100:5.1f}% | Env: {st['env_exact']*100:5.1f}% | "
        f"Nodes: {st['node_exact']*100:5.1f}% | S2Caus: {st['s2_exact']*100:5.1f}% | "
        f"S3Cond: {st['s3_exact']*100:5.1f}% | S4QA: {st['qa_exact']*100:5.1f}% | "
        f"RelMCC: {st['rel_mcc']:.3f} | AnsF1: {st['ans_f1']:.3f}"
    )


@torch.no_grad()
def _inspect_passage(
    sv: SyntaxVocab,
    model: RecursiveSyntaxListener,
    cfg: RecursiveSyntaxConfig,
    device: torch.device,
    depth: int = 4,
):
    doc = sample_rec_doc(depth=depth)
    al_c, en_c = render_rec_doc(sv, doc)
    total_w = sum(len(c) for c in al_c)
    x, anc, nm, y, _ = _pack_docs(sv, [doc], cfg.max_seq_len)
    out = model(x.to(device), anc.to(device), nm.to(device))

    ok_cnt = 0
    tot_cnt = 0
    diffs: List[str] = []
    for k, lg in out.items():
        if k.startswith("aux_"):
            continue
        if k.startswith("node_"):
            for ni in range(depth):
                tot_cnt += 1
                p = int(lg[0, ni].argmax(dim=-1).item())
                t = int(y[k][0, ni].item())
                if p == t:
                    ok_cnt += 1
                else:
                    diffs.append(f"{k}[{ni}]({t}->{p})")
        else:
            tot_cnt += 1
            p = int(lg[0].argmax(dim=-1).item())
            t = int(y[k][0].item())
            if p == t:
                ok_cnt += 1
            else:
                diffs.append(f"{k}({t}->{p})")

    print("\n" + "=" * 78)
    print(f"RECURSIVE PASSAGE ({total_w} AlphaLang words, depth={depth} nested 'which' clauses)")
    print("=" * 78)
    print(format_syntax_tree(doc))
    labels = ["S1 Recursive", "S2 Causal", "S3 Cond", "S4 Q", "S4 A"]
    for lbl, al_w, en_g in zip(labels, al_c, en_c):
        print(f"\n  [{lbl}] ({len(al_w)}w)")
        _print_interlinear(al_w, en_g)
    status = f"{ok_cnt}/{tot_cnt} OK" if not diffs else f"{ok_cnt}/{tot_cnt} DIFF: " + ", ".join(diffs)
    print(f"\n  RecursiveSyntaxListener decode: {status}")


def _quiz_passage(sv: SyntaxVocab):
    doc = sample_rec_doc(depth=4)
    al_c, en_c = render_rec_doc(sv, doc)
    total_w = sum(len(c) for c in al_c)
    print("\n" + "-" * 78)
    print(f"FULL PASSAGE ({total_w} words):")
    for lbl, al_w in zip(["S1", "S2", "S3", "Q", "A"], al_c):
        print(f"  [{lbl}] {' '.join(al_w)}")
    print("-" * 78)
    cmd = input("Enter to quiz, 'g' gloss, 'b' back: ").strip().lower()
    if cmd == "b":
        return
    if cmd == "g":
        print(format_syntax_tree(doc))
        for al_w, en_g in zip(al_c, en_c):
            _print_interlinear(al_w, en_g)
        return

    lm_names = AXIS_LOOKUP["landmark"][0]
    true_cause = lm_names[doc.nodes[doc.cause_idx].landmark]
    opts = [lm_names[nd.landmark] for nd in doc.nodes]
    random.shuffle(opts)
    print(f"\nQ1 (S2 Causal, '{CAUSAL_CONNS[doc.causal_conn]}'): Which landmark is the CAUSE?")
    for i, o in enumerate(opts, 1):
        print(f"  [{i}] {o}", end="  ")
    print()
    a1 = input("Choice: ").strip()
    if a1.isdigit() and 1 <= int(a1) <= len(opts):
        print("  [OK]" if opts[int(a1) - 1] == true_cause else f"  [MISS] Correct: {true_cause}")

    print(f"\nQ2 (S3 Cond, if '{COND_ADJS[doc.cond_adj]}'): Should you GO or NOT GO?")
    a2 = input("Choice [1=GO / 2=NOT GO]: ").strip()
    if a2 in ("1", "2"):
        ok = (int(a2) - 1) == doc.act_neg
        print("  [OK]" if ok else f"  [MISS] Correct: {'NOT GO' if doc.act_neg else 'GO'}")

    true_ans = lm_names[doc.ans_kind]
    print(f"\nQ3 (S4 Q&A, {Q_TYPES[doc.q_type]}): Which landmark answers the question?")
    for i, o in enumerate(opts, 1):
        print(f"  [{i}] {o}", end="  ")
    print()
    a3 = input("Choice: ").strip()
    if a3.isdigit() and 1 <= int(a3) <= len(opts):
        print("  [OK]" if opts[int(a3) - 1] == true_ans else f"  [MISS] Correct: {true_ans}")

    print("\nSyntax tree:")
    print(format_syntax_tree(doc))


def _live_swap_demo(
    sv: SyntaxVocab, model: RecursiveSyntaxListener, cfg: RecursiveSyntaxConfig, device: torch.device
):
    doc = sample_rec_doc(depth=4)
    c_sw = swap_causal_roles(doc)
    n_sw = swap_first_two_nodes(doc)
    print("\n" + "=" * 78)
    print("LIVE ADVERSARIAL SWAP CHECK")
    for label, d in [("ORIG", doc), ("CAUSE<->EFF SWAP", c_sw), ("NODE 0<->1 SWAP", n_sw)]:
        x, anc, nm, y, _ = _pack_docs(sv, [d], cfg.max_seq_len)
        with torch.no_grad():
            out = model(x.to(device), anc.to(device), nm.to(device))
        pc = int(out["s2_cause_idx"][0].argmax().item())
        pe = int(out["s2_eff_idx"][0].argmax().item())
        pt = int(out["s3_tgt_idx"][0].argmax().item())
        pa = int(out["a_ans_kind"][0].argmax().item())
        ok = (
            pc == int(y["s2_cause_idx"][0].item())
            and pe == int(y["s2_eff_idx"][0].item())
            and pt == int(y["s3_tgt_idx"][0].item())
            and pa == int(y["a_ans_kind"][0].item())
        )
        print(
            f"  [{label:16s}] cause=N{pc} (gt N{d.cause_idx}) | eff=N{pe} (gt N{d.eff_idx}) | "
            f"tgt=N{pt} (gt N{d.tgt_idx}) | ans={AXIS_LOOKUP['landmark'][0][pa]} "
            f"-> {'OK' if ok else 'MISS'}"
        )


def _run_all_evals(
    sv: SyntaxVocab, model: RecursiveSyntaxListener, cfg: RecursiveSyntaxConfig, device: torch.device
):
    xe, ae, nme, ye, wce = generate_rec_dataset(sv, cfg.eval_docs, cfg)
    _print_report(
        f"RECURSIVE SYNTAX EVAL ({cfg.eval_docs} passages, depth 2-4, avg={sum(wce)/len(wce):.1f}w)",
        evaluate_recursive_listener(model, xe, ae, nme, ye, device),
    )

    x4, a4, nm4, y4, wc4 = generate_rec_dataset(sv, 500, cfg, fixed_depth=4)
    _print_report(
        f"DEPTH-4 STRESS TEST (500 passages, {min(wc4)}-{max(wc4)} words, avg={sum(wc4)/len(wc4):.1f}w)",
        evaluate_recursive_listener(model, x4, a4, nm4, y4, device),
    )

    sw = evaluate_role_swaps(model, sv, cfg, device, num_docs=250)
    print(
        f"\nADVERSARIAL STRUCTURAL TESTS (250 pairs): "
        f"CausalSwap(cause<->eff)={sw['causal_swap_ok']*100:.1f}% | "
        f"NodeSwap(N0<->N1)={sw['node_swap_ok']*100:.1f}%"
    )


def run_recursive_syntax_mode(
    device: torch.device,
    eval_only: bool,
    ckpt_path: str | None,
    no_input_prompt: bool = False,
    no_notif: bool = False,
):
    cfg = RecursiveSyntaxConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    sv = load_syntax_vocab()
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Recursive Syntax (60+ word passages) on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run without --eval-only first."
            )
        model = load_recursive_ckpt(cfg, device, cfg.ckpt_path)
    else:
        model = train_recursive_listener(sv, cfg, device)

    _run_all_evals(sv, model, cfg, device)
    _inspect_passage(sv, model, cfg, device, depth=4)

    print("\n" + "=" * 78)
    print("RECURSIVE SYNTAX INSPECTOR (60+ word embedded AlphaLang passages)")
    print("1 - Generate a fresh depth-4 passage (tree + interlinear + live decode)")
    print("2 - Live adversarial swap demo (cause<->eff & N0<->N1)")
    print("3 - Human comprehension quiz on a depth-4 passage")
    print("4 - Re-run full eval + Depth-4 stress test + swap tests")
    print("q - Quit")
    print("=" * 78)

    if not no_notif:
        notify_ready(
            "AlphaLanguage - Recursive Syntax Ready",
            "RecursiveSyntaxListener ready for command input.",
            block=no_input_prompt,
        )
    if no_input_prompt:
        return

    while True:
        cmd = input("\nSelect command [1-4 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            _inspect_passage(sv, model, cfg, device, depth=4)
        elif cmd == "2":
            _live_swap_demo(sv, model, cfg, device)
        elif cmd == "3":
            _quiz_passage(sv)
        elif cmd == "4":
            _run_all_evals(sv, model, cfg, device)