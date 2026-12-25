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