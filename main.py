import argparse
import os
import random
import sys
import time

import torch

from src.core.config import (
    Config,
    MorphologyConfig,
    ReadableConfig,
    TrafficWorldConfig,
    World2DConfig,
)
from src.core.metrics import evaluate
from src.v1_static.agents import Receiver, Sender
from src.v1_static.cli import analyze_language, interactive_session
from src.v1_static.train import imitate_teacher, interact_train
from src.v1_static.world import build_dataset, concept_to_str, tokens_to_phonetic
from src.v2_grid.ppo_train import train_2d_world
from src.v2_grid.replay_2d import replay_session
from src.v3_traffic.ppo_traffic import load_traffic_checkpoint, train_traffic_world
from src.v3_traffic.replay_traffic import replay_traffic_session
from src.v4_morphology.exec_2d import train_executor_2d
from src.v4_morphology.replay_morph import (
    analyze_morph_lexicon,
    load_morph_checkpoint,
    replay_morph_session,
    save_morph_checkpoint,
)
from src.v4_morphology.train_morph import evaluate_morph, train_morph_language
from src.v4_morphology.world_morph import build_morph_dataset
from src.v5_readable.exec_v5 import train_executor_v5
from src.v5_readable.lexicon_env import build_concepts, sample_zipf_missions
from src.v5_readable.replay_readable import (
    load_readable_checkpoint,
    replay_readable_session,
    save_readable_checkpoint,
)
from src.v5_readable.train_readable import train_readable_language
from src.v6_wiki.cli_wiki import run_wiki_mode
from src.v7_episodic.replay_16 import run_episodic_mode
from src.v8_trainer.trainer import run_trainer_mode
from src.v8_trainer.trainer_2k import run_trainer2k_mode
from src.v9_lexicon2k.cli_2k import run_lex2k_mode
from src.v10_multiagent.replay_ma16 import run_ma16_mode
from src.v11_ambient.cli_ambient import run_ambient_mode
from src.v12_ambient_world.cli_world import run_ambient_world_mode
from src.v8_trainer.trainer_ambient import run_trainer_ambient_mode
from src.v13_discourse.cli_discourse import run_discourse_mode
from src.v14_ma_tactical.ppo_tac import run_tactical_mode
from src.v15_recursive_syntax.cli_syntax import run_recursive_syntax_mode
from src.v16_compact_lang.cli_compact import run_compact_mode
from src.v17_alley_ppo.ppo_alley import run_alley_ppo_mode
from src.v18_word_coinage.cli_coinage import run_coinage_mode
from src.v19_radio_dialect.cli_radio import run_radio_mode
from src.v8_trainer.trainer_unified import run_unified_trainer_mode


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_v1(device: torch.device):
    cfg = Config()
    set_seed(cfg.seed)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage v0.1 on {device} ({gpu_name})")

    train_x, test_x, all_x = build_dataset(cfg, device)
    print(
        f"World size: {len(all_x)} | Train: {len(train_x)} | Unseen test: {len(test_x)}\n"
    )
    print(
        f"{'Generation':<11} | {'Train Acc':<9} | {'Unseen Acc':<10} | {'Attr Acc':<8} | "
        f"{'Vocab':<5} | {'TopSim':<7} | {'PosDis':<7} | {'Time'}"
    )
    print("-" * 86)

    t0 = time.time()
    sender = Sender(cfg).to(device)
    receiver = Receiver(cfg).to(device)
    interact_train(
        sender, receiver, train_x, cfg.bootstrap_steps, cfg, tau_start=1.2, tau_end=0.5
    )

    tr = evaluate(sender, receiver, train_x, cfg)
    te = evaluate(sender, receiver, test_x, cfg)
    print(
        f"{'Gen 0 (raw)':<11} | {tr['exact_acc']*100:8.1f}% | {te['exact_acc']*100:9.1f}% | "
        f"{te['attr_acc']*100:7.1f}% | {int(te['vocab_used']):5d} | {te['topsim']:7.3f} | "
        f"{te['posdis']:7.3f} | {time.time()-t0:4.1f}s"
    )

    for gen in range(1, cfg.num_generations + 1):
        tg = time.time()
        teacher = sender
        sender = Sender(cfg).to(device)
        receiver = Receiver(cfg).to(device)

        imitate_teacher(teacher, sender, receiver, train_x, cfg.imitation_steps, cfg)
        interact_train(
            sender, receiver, train_x, cfg.interact_steps, cfg, tau_start=0.8, tau_end=0.4
        )

        tr = evaluate(sender, receiver, train_x, cfg)
        te = evaluate(sender, receiver, test_x, cfg)
        print(
            f"{f'Gen {gen}':<11} | {tr['exact_acc']*100:8.1f}% | {te['exact_acc']*100:9.1f}% | "
            f"{te['attr_acc']*100:7.1f}% | {int(te['vocab_used']):5d} | {te['topsim']:7.3f} | "
            f"{te['posdis']:7.3f} | {time.time()-tg:4.1f}s"
        )

    analyze_language(sender, all_x, cfg)

    print("\nSample translations on UNSEEN combinations:")
    with torch.no_grad():
        sample_x = test_x[:8]
        _, sample_toks = sender(sample_x, eval_mode=True)
        for c, t in zip(sample_x.cpu().tolist(), sample_toks.cpu().tolist()):
            print(f"  {tokens_to_phonetic(t, cfg):18s}  ==  {concept_to_str(c, cfg)}")

    interactive_session(sender, receiver, test_x, cfg)


def run_2d(device: torch.device):
    cfg = World2DConfig()
    set_seed(cfg.seed)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage 2D World on {device} ({gpu_name})")

    sender, receiver = train_2d_world(cfg, device)
    replay_session(sender, receiver, cfg, device)


def run_traffic(device: torch.device, eval_only: bool, ckpt_path: str | None):
    cfg = TrafficWorldConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path
    set_seed(cfg.seed)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage 2D Traffic World on {device} ({gpu_name})")

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run training first without --eval-only."
            )
        sender, receiver = load_traffic_checkpoint(cfg, device, cfg.ckpt_path)
    else:
        sender, receiver = train_traffic_world(cfg, device)

    replay_traffic_session(sender, receiver, cfg, device)


def run_morph(device: torch.device, eval_only: bool, ckpt_path: str | None):
    cfg = MorphologyConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path
    set_seed(cfg.seed)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Morphology + 2D on {device} ({gpu_name})")

    _, test_x = build_morph_dataset(cfg, device)
    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run training first without --eval-only."
            )
        sender, receiver, executor = load_morph_checkpoint(cfg, device, cfg.ckpt_path)
    else:
        train_x, test_x = build_morph_dataset(cfg, device)
        sender, receiver = train_morph_language(train_x, test_x, cfg, device)
        te_stats = evaluate_morph(sender, receiver, test_x, cfg)
        if te_stats["attr_acc"] < 0.70:
            print(
                f"\n[WARN] Stage 1 Attr Acc is {te_stats['attr_acc']*100:.1f}% (<70%). "
                "Skipping Stage 2 2D PPO and printing lexicon diagnostics."
            )
            analyze_morph_lexicon(sender, test_x, cfg)
            return
        executor = train_executor_2d(sender, receiver, cfg, device)
        save_morph_checkpoint(sender, receiver, executor, cfg.ckpt_path)

    replay_morph_session(sender, receiver, executor, test_x, cfg, device)


def run_readable(device: torch.device, eval_only: bool, ckpt_path: str | None):
    cfg = ReadableConfig()
    if ckpt_path is not None:
        cfg.ckpt_path = ckpt_path
    set_seed(cfg.seed)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Starting AlphaLanguage Human-Friendly Grammar on {device} ({gpu_name})")

    metas, cat_dists = build_concepts(cfg)
    eval_missions = sample_zipf_missions(cfg.eval_missions, cfg, cat_dists, device)

    if eval_only:
        if not os.path.exists(cfg.ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint '{cfg.ckpt_path}' not found. Run training first without --eval-only."
            )
        sender, receiver, executor = load_readable_checkpoint(
            cfg, len(metas), device, cfg.ckpt_path
        )
    else:
        sender, receiver = train_readable_language(metas, eval_missions, cfg, device)
        executor = train_executor_v5(sender, receiver, metas, cat_dists, cfg, device)
        save_readable_checkpoint(sender, receiver, executor, cfg.ckpt_path)

    replay_readable_session(
        sender, receiver, executor, metas, cat_dists, eval_missions, cfg, device
    )


def main():
    # Ensure frozen PyInstaller --onedir executable resolves agent_wiki/ and bin/ beside itself
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(os.path.abspath(sys.executable)))

    parser = argparse.ArgumentParser(description="AlphaLanguage experiments")
    parser.add_argument(
        "--mode",
        choices=["unified-trainer", "radio", "coinage", "alley-ppo", "compact", "recursive", "ambient-trainer", "tactical", "discourse", "world", "ambient", "ma16", "trainer2k", "lex2k", "trainer", "episodic", "wiki", "readable", "morph", "traffic", "2d", "v1"],
        default="ambient",
        help="Experiment mode",
    )
    parser.add_argument(
        "--wiki-action",
        choices=["inspect", "init", "train"],
        default="inspect",
        help="Wiki action when --mode wiki: 'init', 'train', or 'inspect'",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load saved binary checkpoint from bin/ and launch inspector",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Custom path to saved model binary",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume Stage 2 PPO from saved checkpoint (tactical mode)",
    )
    parser.add_argument(
        "--no-input-prompt",
        action="store_true",
        help="Exit automatically after training/eval without launching the interactive inspector",
    )
    parser.add_argument(
        "--no-notif",
        action="store_true",
        help="Disable popup notification when a mode finishes",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nip = args.no_input_prompt
    nnf = args.no_notif
    if args.mode == "unified-trainer":
        run_unified_trainer_mode()
    elif args.mode == "ambient-trainer":
        run_trainer_ambient_mode()
    elif args.mode == "discourse":
        run_discourse_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "radio":
        run_radio_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "coinage":
        run_coinage_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "alley-ppo":
        run_alley_ppo_mode(device, args.eval_only, args.ckpt, resume=args.resume, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "compact":
        run_compact_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "recursive":
        run_recursive_syntax_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "tactical":
        run_tactical_mode(device, args.eval_only, args.ckpt, resume=args.resume, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "world":
        run_ambient_world_mode(device, args.ckpt)
    elif args.mode == "ambient":
        run_ambient_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "ma16":
        run_ma16_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "trainer2k":
        run_trainer2k_mode()
    elif args.mode == "lex2k":
        run_lex2k_mode(device, args.eval_only, args.ckpt, no_input_prompt=nip, no_notif=nnf)
    elif args.mode == "trainer":
        run_trainer_mode()
    elif args.mode == "episodic":
        run_episodic_mode(device, args.eval_only, args.ckpt)
    elif args.mode == "wiki":
        run_wiki_mode(device, args.wiki_action)
    elif args.mode == "readable":
        run_readable(device, args.eval_only, args.ckpt)
    elif args.mode == "morph":
        run_morph(device, args.eval_only, args.ckpt)
    elif args.mode == "traffic":
        run_traffic(device, args.eval_only, args.ckpt)
    elif args.mode == "2d":
        run_2d(device)
    else:
        run_v1(device)


if __name__ == "__main__":
    main()