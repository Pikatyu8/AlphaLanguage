import argparse
import random
import time

import torch

from src.agents import Receiver, Sender
from src.cli import analyze_language, interactive_session
from src.config import Config, World2DConfig
from src.metrics import evaluate
from src.ppo_train import train_2d_world
from src.replay_2d import replay_session
from src.train import imitate_teacher, interact_train
from src.world import build_dataset, concept_to_str, tokens_to_phonetic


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


def main():
    parser = argparse.ArgumentParser(description="AlphaLanguage experiments")
    parser.add_argument(
        "--mode",
        choices=["2d", "v1"],
        default="2d",
        help="Experiment mode: '2d' for egocentric 2D RL world, 'v1' for 4-attr game",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "2d":
        run_2d(device)
    else:
        run_v1(device)


if __name__ == "__main__":
    main()