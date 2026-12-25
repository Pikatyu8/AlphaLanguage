from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    seed: int = 42
    num_attrs: int = 4
    num_vals: int = 6
    vocab_size: int = 32       # All 32 tokens are pronounceable syllables
    msg_len: int = 4           # Fixed 4-word slot grammar for v0.1 baseline
    hidden_dim: int = 128
    batch_size: int = 256

    # Iterated Learning schedule
    bootstrap_steps: int = 2000
    num_generations: int = 12
    imitation_steps: int = 70
    imitation_subset: float = 0.30
    interact_steps: int = 1000

    attr_names: List[str] = field(
        default_factory=lambda: ["Object", "Action", "Color", "Manner"]
    )
    attr_values: List[List[str]] = field(
        default_factory=lambda: [
            ["wolf", "drone", "bird", "fish", "robot", "crystal"],
            ["stands", "runs", "flies", "falls", "glows", "spins"],
            ["red", "blue", "green", "gold", "black", "white"],
            ["left", "right", "up", "down", "fast", "quiet"],
        ]
    )
    syllables: List[str] = field(
        default_factory=lambda: [
            "ba", "ka", "tu", "mo", "ri", "va", "ze", "lo",
            "pa", "su", "ne", "da", "ki", "ro", "fa", "te",
            "gu", "bi", "sa", "no", "lu", "ve", "ra", "mi",
            "ko", "ta", "zu", "pi", "de", "go", "li", "na",
        ]
    )

    def __post_init__(self):
        assert len(self.syllables) == self.vocab_size
        assert len(self.attr_names) == self.num_attrs
        assert all(len(v) == self.num_vals for v in self.attr_values)


@dataclass
class World2DConfig:
    seed: int = 42
    grid_size: int = 7          # 5x5 playable interior + border walls
    num_walls: int = 3
    max_steps: int = 20
    num_envs: int = 512

    # Communication channel (0 = <SILENT>, 1..15 = active syllables)
    vocab_size: int = 16
    msg_len: int = 2
    hidden_dim: int = 128

    # PPO hyperparameters
    total_updates: int = 420
    ppo_epochs: int = 4
    num_minibatches: int = 4
    lr: float = 3e-4
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.005

    # Anti-synonym & sparse speech regularization (after warmup)
    warmup_frac: float = 0.25
    speech_cost_max: float = 0.015
    synonym_coef_max: float = 0.03

    syllables: List[str] = field(
        default_factory=lambda: [
            ".",  # 0 = <SILENT>
            "ka", "tu", "mo", "ri", "va", "ze", "lo", "pa",
            "su", "ne", "da", "ki", "ro", "fa", "te",
        ]
    )

    def __post_init__(self):
        assert len(self.syllables) == self.vocab_size


@dataclass
class TrafficWorldConfig:
    seed: int = 42
    grid_size: int = 7
    max_steps: int = 24
    num_envs: int = 512

    # Two-way communication vocabularies (0 = <SILENT>)
    vocab_s2r: int = 16
    vocab_r2s: int = 8
    msg_len_s2r: int = 2
    hidden_dim: int = 128

    # PPO hyperparameters
    total_updates: int = 350
    ppo_epochs: int = 4
    num_minibatches: int = 4
    lr: float = 4e-4
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef_s_start: float = 0.012
    ent_coef_s_end: float = 0.002
    ent_coef_r_start: float = 0.025
    ent_coef_r_end: float = 0.004

    # Performance-gated compression & self-reliance dropout
    compress_success_gate: float = 0.75
    compress_disable_gate: float = 0.70
    speech_cost_max: float = 0.005
    synonym_coef_max: float = 0.025
    channel_dropout: float = 0.15

    ckpt_path: str = "bin/alpha_traffic.bin"

    syllables_s2r: List[str] = field(
        default_factory=lambda: [
            ".",  # 0 = <SILENT>
            "ka", "tu", "mo", "ri", "va", "ze", "lo", "pa",
            "su", "ne", "da", "ki", "ro", "fa", "te",
        ]
    )
    syllables_r2s: List[str] = field(
        default_factory=lambda: [
            ".",  # 0 = <SILENT>
            "mi", "ko", "ta", "zu", "pi", "de", "go",
        ]
    )

    def __post_init__(self):
        assert len(self.syllables_s2r) == self.vocab_s2r
        assert len(self.syllables_r2s) == self.vocab_r2s