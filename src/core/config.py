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


@dataclass
class MorphologyConfig:
    seed: int = 42
    phonemes: List[str] = field(
        default_factory=lambda: ["<EOW>", "a", "i", "u", "ka", "ta"]
    )
    max_syl: int = 4
    min_words: int = 3
    max_words: int = 5
    hidden_dim: int = 128
    batch_size: int = 256

    # Mission dataset size (out of 10,080 unique missions)
    train_size: int = 3000
    test_size: int = 1000

    # Stage 1: Iterated Learning schedule
    bootstrap_steps: int = 3500
    num_generations: int = 10
    imitation_steps: int = 100
    imitation_subset: float = 0.30
    interact_steps: int = 1500
    syl_penalty: float = 0.0005
    word_penalty: float = 0.005
    rep_penalty: float = 0.30

    # Stage 2: 2D Grounded Execution PPO
    exec_num_envs: int = 512
    exec_max_steps: int = 22
    exec_updates: int = 220
    exec_lr: float = 4e-4

    ckpt_path: str = "bin/alpha_morph.bin"

    attr_names: List[str] = field(
        default_factory=lambda: ["Entity", "Signal", "Condition", "Action", "Sector"]
    )
    attr_values: List[List[str]] = field(
        default_factory=lambda: [
            ["drone", "valve", "beacon", "core", "gate", "sensor", "relay", "tank"],
            ["red", "amber", "green", "blue", "white", "gold"],
            ["none", "broken", "jammed", "hot", "locked", "leaking", "offline"],
            ["repair", "cool", "unlock", "purge", "scan", "reboot"],
            ["any", "northwest", "northeast", "southwest", "southeast"],
        ]
    )

    @property
    def num_phonemes(self) -> int:
        return len(self.phonemes)

    @property
    def attr_dims(self) -> List[int]:
        return [len(v) for v in self.attr_values]

    @property
    def total_input_dim(self) -> int:
        return sum(self.attr_dims)


@dataclass
class ReadableConfig:
    seed: int = 42
    phonemes: List[str] = field(
        default_factory=lambda: [
            "",  # 0 = silent slot
            "a", "e", "i", "o", "u",
            "ka", "ma", "na", "ri", "se", "ta", "lo",
        ]
    )
    max_syl: int = 3
    hidden_dim: int = 128
    batch_size: int = 256
    zipf_s: float = 1.1
    omit_prob: float = 0.25

    # Evaluation mission counts
    eval_missions: int = 1000

    # Stage 1: Atomic Lexicon Iterated Learning
    bootstrap_steps: int = 1800
    num_generations: int = 6
    imitation_steps: int = 150
    interact_steps: int = 900
    prefix_coef: float = 0.85
    zipf_len_coef: float = 0.25
    collision_coef: float = 4.0

    # Stage 2: 2D Grounded Execution PPO
    exec_num_envs: int = 512
    exec_max_steps: int = 22
    exec_updates: int = 260
    exec_lr: float = 4e-4

    ckpt_path: str = "bin/alpha_readable.bin"

    attr_names: List[str] = field(
        default_factory=lambda: ["Entity", "Signal", "Condition", "Action", "Sector"]
    )
    # Ordered roughly from most frequent to rarest for Zipf distribution
    attr_values: List[List[str]] = field(
        default_factory=lambda: [
            ["drone", "valve", "gate", "sensor", "beacon", "core", "tank", "relay"],
            ["green", "red", "amber", "blue", "white", "gold"],
            ["none", "broken", "hot", "locked", "jammed", "leaking", "offline"],
            ["scan", "repair", "cool", "unlock", "purge", "reboot"],
            ["any", "northwest", "northeast", "southwest", "southeast"],
        ]
    )
    # Natural human-friendly word order: Signal Entity Condition Action Sector
    syntax_order: List[int] = field(default_factory=lambda: [1, 0, 2, 3, 4])

    @property
    def num_phonemes(self) -> int:
        return len(self.phonemes)

    @property
    def attr_dims(self) -> List[int]:
        return [len(v) for v in self.attr_values]

    @property
    def total_input_dim(self) -> int:
        return sum(self.attr_dims)


@dataclass
class EpisodicConfig:
    seed: int = 42
    grid_size: int = 16
    max_story_len: int = 32
    hidden_dim: int = 128

    # StoryListener training
    train_stories: int = 8000
    eval_stories: int = 1500
    listener_epochs: int = 18
    listener_bs: int = 128
    listener_lr: float = 1e-3

    # 16x16 Station PPO Executor
    exec_num_envs: int = 256
    exec_max_steps: int = 48
    exec_updates: int = 280
    exec_hidden_dim: int = 192
    exec_lr: float = 3.5e-4

    ckpt_path: str = "bin/alpha_episodic.bin"


@dataclass
class Lexicon2KConfig:
    seed: int = 42
    cefr_csv: str = "data/words_cefr/datasets/word_list_cefr.csv"
    freq_csv: str = "data/words_cefr/datasets/valid_words_sorted_by_frequency.csv"
    target_vocab_size: int = 2200
    max_syl: int = 3
    allowed_levels: List[str] = field(default_factory=lambda: ["A1", "A2", "B1"])

    wiki_json: str = "agent_wiki/lexicon_2k.json"
    wiki_md: str = "agent_wiki/DICTIONARY_2K.md"
    ckpt_path: str = "bin/alpha_lex2k.bin"

    # MorphemeTransformer training (real syllable-level GPU workload)
    train_sentences: int = 40000
    eval_sentences: int = 2000
    max_seq_len: int = 44
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 3
    epochs: int = 16
    batch_size: int = 256
    lr: float = 1e-3


@dataclass
class MultiAgent16Config:
    seed: int = 42
    grid_size: int = 16
    num_envs: int = 256
    max_steps: int = 44
    hidden_dim: int = 128

    # Battery survival dynamics
    energy_drain_fwd: float = 0.025
    energy_drain_turn: float = 0.015
    energy_drain_wait: float = 0.005

    # Compact protocol built from lexicon_2k.json + u-markers
    scout_msg_len: int = 2
    scout_vocab_size: int = 12
    eng_vocab_size: int = 5

    # PPO hyperparameters
    total_updates: int = 750
    ppo_epochs: int = 3
    num_minibatches: int = 4
    lr: float = 3.5e-4
    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.030
    ent_coef_end: float = 0.005

    # Anchor Scout slot 0 to lexicon_2k arity markers (uta/ute/uti/uto)
    # Set False to test 100% unanchored emergent discovery
    anchor_wiki_arity: bool = True
    anchor_coef: float = 0.30
    compress_success_gate: float = 0.85
    speech_cost_max: float = 0.004

    ckpt_path: str = "bin/alpha_ma16.bin"


@dataclass
class AmbientConfig:
    seed: int = 42
    omit_prob: float = 0.20

    # AmbientListener Transformer training (raw 35-syllable vocabulary)
    train_scenes: int = 40000
    eval_scenes: int = 2000
    max_seq_len: int = 104
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 3
    epochs: int = 14
    batch_size: int = 256
    lr: float = 1e-3

    ckpt_path: str = "bin/alpha_ambient.bin"


@dataclass
class DiscourseConfig:
    seed: int = 42

    # Multi-sentence DiscourseListener Transformer (S1 + Ellipsis S2/S3 + Pronoun 'ko')
    train_docs: int = 24000
    eval_docs: int = 1000
    ood_docs: int = 500
    ood_train_prob: float = 0.25
    max_seq_len: int = 240
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 4
    epochs: int = 16
    batch_size: int = 128
    lr: float = 1e-3

    ckpt_path: str = "bin/alpha_discourse.bin"


@dataclass
class TacticalConfig:
    seed: int = 42
    grid_size: int = 20
    num_envs: int = 256
    max_steps: int = 80
    hidden_dim: int = 192

    # Energy budget (chargers in NW & S rooms help on long detours)
    energy_drain_fwd: float = 0.014
    energy_drain_turn: float = 0.007
    energy_drain_wait: float = 0.003
    energy_drain_tool: float = 0.012

    # Stage 1: TacticalListener (reads 31-word AlphaLang briefings at syllable level)
    train_briefings: int = 24000
    eval_briefings: int = 1500
    max_seq_len: int = 144
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 3
    listener_epochs: int = 8
    listener_bs: int = 256
    listener_lr: float = 1e-3

    # Stage 2: Multi-Agent Tactical PPO
    ppo_updates: int = 280
    ppo_epochs: int = 3
    ppo_minibatches: int = 4
    ppo_lr: float = 3.5e-4
    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.004

    ckpt_path: str = "bin/alpha_tactical.bin"


@dataclass
class RecursiveSyntaxConfig:
    seed: int = 42

    # 4-layer Pre-LN Transformer reading 60-90 word recursive AlphaLang passages at syllable level
    train_docs: int = 18000
    eval_docs: int = 1000
    max_seq_len: int = 368
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 4
    epochs: int = 14
    batch_size: int = 64
    lr: float = 1e-3

    ckpt_path: str = "bin/alpha_recursive.bin"


@dataclass
class CompactConfig:
    seed: int = 42

    # 4-layer Pre-LN Transformer reading agglutinative zero-marked Compact AlphaLang v2
    train_docs: int = 18000
    eval_docs: int = 1000
    max_seq_len: int = 320
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 4
    epochs: int = 14
    batch_size: int = 64
    lr: float = 1e-3

    ckpt_path: str = "bin/alpha_compact.bin"
    v1_ckpt_path: str = "bin/alpha_recursive.bin"


@dataclass
class AlleyPPOConfig:
    seed: int = 42
    num_maps: int = 24
    num_envs: int = 256
    max_steps: int = 280
    hidden_dim: int = 160

    # Stage 1: Compact v2 syllable listener for Scout radio reports
    train_reports: int = 18000
    eval_reports: int = 1500
    max_seq_len: int = 48
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 3
    listener_epochs: int = 10
    listener_bs: int = 256
    listener_lr: float = 1e-3

    # Stage 2: Cooperative Fog-of-War PPO
    ppo_updates: int = 120
    ppo_epochs: int = 3
    ppo_minibatches: int = 4
    ppo_lr: float = 3.5e-4
    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.025
    ent_coef_end: float = 0.004
    reply_anchor_coef: float = 0.20

    listener_ckpt_path: str = "bin/alpha_alley_listener.bin"
    ckpt_path: str = "bin/alpha_alley_ppo.bin"


@dataclass
class CoinageConfig:
    seed: int = 42

    # Fast-Mapping Transformer over ostensive definitions + 3 brand-new coined words
    train_docs: int = 24000
    eval_docs: int = 1000
    train_pool_size: int = 22000
    max_seq_len: int = 128
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 4
    epochs: int = 16
    batch_size: int = 128
    lr: float = 1e-3

    neo_json: str = "agent_wiki/neologisms.json"
    ckpt_path: str = "bin/alpha_coinage.bin"


@dataclass
class RadioConfig:
    seed: int = 42

    # 4-layer Pre-LN Transformers trained on Compact-R and Simple-R with iid/burst/part deletion
    train_docs: int = 18000
    eval_docs: int = 1000
    max_seq_len: int = 512
    simple_max_seq_len: int = 640
    d_model: int = 192
    nhead: int = 6
    num_layers: int = 4
    epochs: int = 24
    batch_size: int = 48
    simple_batch_size: int = 32
    lr: float = 1e-3
    train_drop_max: float = 0.50
    clean_batch_prob: float = 0.20
    burst_batch_prob: float = 0.15
    part_drop_prob: float = 0.15
    word_drop_prob: float = 0.15

    ckpt_path: str = "bin/alpha_radio.bin"
    simple_ckpt_path: str = "bin/alpha_radio_v1.bin"
    noisy_v2_ckpt_path: str = "bin/alpha_compact_noisy.bin"