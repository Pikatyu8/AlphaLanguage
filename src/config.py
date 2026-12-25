from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    seed: int = 42
    num_attrs: int = 4
    num_vals: int = 6
    vocab_size: int = 32       # 0 = <EOS>, 1..31 = pronounceable syllables
    max_len: int = 6
    hidden_dim: int = 128
    batch_size: int = 128

    # Iterated Learning schedule
    bootstrap_steps: int = 2500
    num_generations: int = 10
    imitation_steps: int = 300
    imitation_subset: float = 0.40
    interact_steps: int = 1200
    len_penalty: float = 0.002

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
            ".",  # 0 = <EOS>
            "ka", "tu", "mo", "ri", "va", "ze", "lo", "pa", "su", "ne",
            "da", "ki", "ro", "fa", "te", "gu", "bi", "sa", "no", "lu",
            "ve", "ra", "mi", "ko", "ta", "zu", "pi", "de", "go", "li", "na",
        ]
    )

    def __post_init__(self):
        assert len(self.syllables) == self.vocab_size
        assert len(self.attr_names) == self.num_attrs
        assert all(len(v) == self.num_vals for v in self.attr_values)