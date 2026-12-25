import random
from collections import Counter, defaultdict

import torch

from src.agents import Receiver, Sender
from src.config import Config
from src.metrics import mutual_info
from src.world import concept_to_str, tokens_to_phonetic


@torch.no_grad()
def analyze_language(sender: Sender, all_x: torch.Tensor, cfg: Config):
    sender.eval()
    _, msg_toks, _ = sender(all_x, eval_mode=True)
    concepts = all_x.cpu().tolist()
    toks_all = msg_toks.cpu().tolist()

    msgs = [
        [t for t in row] if 0 not in row else row[: row.index(0)]
        for row in toks_all
    ]

    print("\n" + "=" * 68)
    print("DECODED EMERGENT LANGUAGE (Positional Lexicon)")
    print("=" * 68)

    for p in range(cfg.max_len):
        col = [m[p] if p < len(m) else 0 for m in msgs]
        active_cnt = sum(t != 0 for t in col)
        if active_cnt < len(msgs) * 0.2:
            continue

        mis = []
        for k in range(cfg.num_attrs):
            mi, hx = mutual_info(col, [c[k] for c in concepts])
            mis.append((mi, k, hx))
        mis.sort(reverse=True)
        best_mi, best_k, hx = mis[0]
        purity = (best_mi / (hx + 1e-12)) * 100

        print(f"\n[Position {p + 1}] -> governs '{cfg.attr_names[best_k]}' (alignment: {purity:.1f}%)")
        token_to_vals = defaultdict(list)
        for t, c in zip(col, concepts):
            if t != 0:
                token_to_vals[t].append(c[best_k])

        for t, vals in sorted(token_to_vals.items(), key=lambda item: -len(item[1])):
            if len(vals) < 10:
                continue
            top_val, top_cnt = Counter(vals).most_common(1)[0]
            conf = 100.0 * top_cnt / len(vals)
            print(
                f"   syllable '{cfg.syllables[t]:2s}' -> {cfg.attr_values[best_k][top_val]:10s} "
                f"(confidence: {conf:5.1f}%, count={len(vals)})"
            )


@torch.no_grad()
def interactive_session(
    sender: Sender, receiver: Receiver, test_x: torch.Tensor, cfg: Config
):
    sender.eval()
    receiver.eval()
    test_list = test_x.cpu().tolist()

    print("\n" + "=" * 68)
    print("INTERACTIVE MODE")
    print("1 - Quiz: AI speaks on an unseen scene, you guess the meaning")
    print("2 - Translator: you input attributes, AI translates to AlphaLanguage")
    print("q - Quit")
    print("=" * 68)

    while True:
        cmd = input("\nSelect mode [1 / 2 / q]: ").strip().lower()
        if cmd == "q":
            break
        elif cmd == "1":
            target = random.choice(test_list)
            t_tensor = torch.tensor([target], device=test_x.device)
            _, toks, _ = sender(t_tensor, eval_mode=True)
            phrase = tokens_to_phonetic(toks[0].cpu().tolist(), cfg)

            options = [target]
            while len(options) < 4:
                cand = list(target)
                for k in random.sample(range(cfg.num_attrs), random.choice([1, 2])):
                    cand[k] = random.randrange(cfg.num_vals)
                if cand not in options:
                    options.append(cand)
            random.shuffle(options)

            print(f"\nAI says (unseen scene):  >>> {phrase} <<<")
            for i, opt in enumerate(options, 1):
                print(f"  [{i}] {concept_to_str(opt, cfg)}")
            ans = input("Your choice [1-4]: ").strip()
            if ans.isdigit() and 1 <= int(ans) <= 4:
                if options[int(ans) - 1] == target:
                    print("Correct! You understood AlphaLanguage.")
                else:
                    print(f"Wrong! Correct answer was: {concept_to_str(target, cfg)}")
        elif cmd == "2":
            print("\nAvailable attributes (enter 4 digits separated by space, e.g.: 0 1 0 4):")
            for k in range(cfg.num_attrs):
                opts = ", ".join(f"{i}:{v}" for i, v in enumerate(cfg.attr_values[k]))
                print(f"  {cfg.attr_names[k]}: {opts}")
            raw = input("Input: ").strip().split()
            if (
                len(raw) == cfg.num_attrs
                and all(x.isdigit() and 0 <= int(x) < cfg.num_vals for x in raw)
            ):
                c = [int(x) for x in raw]
                t_tensor = torch.tensor([c], device=test_x.device)
                onehot, toks, _ = sender(t_tensor, eval_mode=True)
                preds = [lg.argmax(dim=-1).item() for lg in receiver(onehot)]
                print(f"  Meaning:          {concept_to_str(c, cfg)}")
                print(f"  AlphaLanguage:    >>> {tokens_to_phonetic(toks[0].cpu().tolist(), cfg)} <<<")
                print(f"  Receiver decoded: {concept_to_str(preds, cfg)}")
            else:
                print(f"Invalid format: expected {cfg.num_attrs} integers in [0, {cfg.num_vals - 1}].")