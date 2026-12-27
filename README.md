# AlphaLanguage

Emergent communication and engineered-language research sandbox using multi-agent reinforcement learning, discrete Gumbel-Softmax channels, neural iterated learning, and a 32-prefix phonosemantic lexicon.

## Setup (Windows / CUDA)

1. Check your CUDA version via `nvidia-smi`.
2. Create and activate a virtual environment:
```powershell
python -m venv venv
.\venv\Scripts\activate
```
3. Install PyTorch matching your CUDA version (example for CUDA 13.5):
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu135
```
4. Run the default mode (`ambient`) or launch the unified human trainer (`unified-trainer`):
```powershell
python main.py
python main.py --mode unified-trainer
```

## Language Architecture (v0.19.0)

- **33-syllable inventory (`src/v9_lexicon2k/grammar.py`):** 32 content syllables (no `u`) + reserved grammar vowel `u` (all 23 grammar markers start with `u`).
- **32 phonosemantic prefixes (`src/v9_lexicon2k/phonosemantics.py`):** Every content root's first syllable encodes POS & semantic class (zero collisions, zero 3+ consecutive vowels across the entire 2,214-root `agent_wiki/lexicon_2k.json`):
  - Vowels (function & deixis): `a-` prepositions/conjunctions · `e-` space/time/sectors · `i-` pronouns/determiners/numbers/`wh-` · `o-` modals/auxiliaries (`be/have/do`)
  - `r-` verbs: `ra-` motion/change · `re-` mind/speech/sense · `ri-` action (default) · `ro-` state/relation
  - `t-` concrete nouns: `ta-` objects/materials · `te-` tech/devices · `ti-` nature/weather · `to-` places/buildings
  - `k-` abstract nouns: `ka-` abstract concepts (default) · `ke-` science/info/systems · `ki-` events/processes/time · `ko-` units/law/measures
  - `n-` beings & agents: `na-` people/roles · `ne-` animals/organisms · `ni-` AI/robots/drones · `no-` groups/orgs
  - `s-` physical adjectives: `sa-` colors/signals · `se-` size/shape · `si-` conditions/states · `so-` sensory/material
  - `l-` abstract adjectives: `la-` value/quality (default) · `le-` mental/synthetic · `li-` age/novelty/order · `lo-` scope/social/spatial
  - `m-` adverbs/discourse: `ma-` manner · `me-` degree/focus · `mi-` frequency/aspect · `mo-` logic/discourse
- **4-way lossless dialect family (100.00% verified round-trip):**
  - **`Simple v1` (`--mode recursive`):** Analytic baseline with explicit `uke`/`ika`/`o`/`ei`/`ai`/`iaka` tokens for learning and baseline comparisons.
  - **`Compact v2` (`--mode compact`):** SOV, agglutinative `u`-suffixes (`NEG = 'u'` always last → prefix-free bijection), zero-marked defaults (`DECL/PRES/SG/REL_1_1/ACT/AFF`). `44.9w` (`-41.4%` vs `v1`, `-34.4%` vs `EN content`, `128.4 syl`).
  - **`Compact-R` (`--mode radio`):** Noise-robust radio dialect built directly on `Compact v2` — pre-posed `u` NEG framing, `VV+u` hiatus splitting (`0` words with 3+ vowels), clause-end mood echo (`une`/`uni`), and `S3` aviation action readback. `54.2w` (`+20.7%` vs `v2`, `-29.3%` vs `v1`).
  - **English / Syntax Tree (AST):** Full bi-directional tooling in `--mode unified-trainer`.

## Latest Verified Benchmarks (Phonosemantic Lexicon v2, RTX 4060)

| Mode | Result |
|---|---|
| `lex2k` | `2,214` roots (`1s:32, 2s:760, 3s:1,422, 4s:0`, `collisions:0`, `3+vowels:0`); `GramAcc/Voice=100.0%`, `ArityMCC=1.000`, `TenseF1=1.000`, `SubjR=99.2%`, `ObjR=99.5%`, `VerbR=100.0%` |
| `discourse` | Grounded `S1=99.9%`, `S2=99.9%`, `S3=99.8%`, `S_Pro_ko=99.8% (coref=99.8%)` (OOD physics-broken `18.8–29.5%`) |
| `recursive` | `Simple v1`: `DocAll(65)=99.3%`, `Depth-4=98.0%`, `CausalSwap=100.0%`, `NodeSwap=100.0%` |
| `compact` | `Compact v2`: `44.9w` (`128.4 syl`, `100.00%` round-trip), `DocAll(65)=99.8%`, `Depth-4=99.8%`, `Swaps=100.0%` |
| `radio` | `Compact-R`: `54.2w` (`0` 3+ vowel words, `100.00%` `R->v2/v1`), `CleanAll=99.9%`; `@20%` true deletion: `S3=89.8% / Neg=95.1% (Unleaked=94.3%)` vs `Clean v2=59.5%/82.4%`, `Clean v1=48.8%/80.1%` |
| `coinage` | `27,306` free zero-VVV 3-syl slots; `Unseen Exact9=100.0%`, `1-Syl MinPairs=100.0%`, `Def-Swap=100.0%` |
| `ma16` | `WITH-COMMS=100.0%` vs `MUTED-SCOUT=3.1%` (`1:1/1:N/N:1/N:M = 100.0%`) |
| `tactical` | `TacticalListener Exact17=99.9%`; `WITH-BRIEFING=98.4%` vs `MUTED=0.0%` (`Fault=0.0%`, `Pat=0.0%`, `Bat=0.0%`, `Red=0.8%`, `TO=0.8%`) |
| `alley-ppo` | `AlleyCompactListener Exact7=99.8%`; `WITH-COMMS=98.4%` vs `MUTED=0.0%` (`WrongLock=0.0%`, `DecoyPassed=96.7%`, `TO=1.6%`) |

## Running Standalone Executable (Windows)

If you are using the pre-built release (`AlphaLanguage-win64.zip`), extract the archive and **double-click `launch.bat`** for an interactive menu (no terminal required) — it launches the Unified Grand Trainer, `--eval-only` inspectors, or custom flags, and also works when running from source.

You can also run `AlphaLanguage.exe` directly from PowerShell or CMD. Keep `launch.bat`, `agent_wiki`, and `bin` beside `AlphaLanguage.exe`. The executable resolves `agent_wiki/` and `bin/` relative to its own folder even when launched from another working directory.

> Note: Training `--mode lex2k` without `--eval-only` requires the local `data/words_cefr/` dataset (not bundled in release archives).

## Available Modes (`--mode`)

```powershell
# Unified Human Trainer (Recommended)
.\AlphaLanguage.exe --mode unified-trainer   # All-in-one trainer: Leitner words & 23 u-markers, agglutination lab,
                                             # EN -> Simple v1/Compact v2/Compact-R translator (+ 10 examples & S-V-O builder),
                                             # recursive passage quiz, Compact-R static listening drill, AlleyWorld,
                                             # Tactical Briefing Lab, smart phonosemantic coinage, unified stats

# Core Language & Dialect Pipeline
.\AlphaLanguage.exe --mode lex2k             # Rebuild 2,214-root phonosemantic lexicon + train MorphemeTransformer
.\AlphaLanguage.exe --mode ambient           # Default: ambient descriptions + AmbientListener (22 heads)
.\AlphaLanguage.exe --mode world             # 41x21 procedural world explorer (Alley Fog-of-War & Open Landscape)
.\AlphaLanguage.exe --mode discourse         # Multi-sentence DiscourseListener (Ellipsis + pronoun coreference)
.\AlphaLanguage.exe --mode recursive         # Simplified AlphaLang v1 (4-level nested 'which', 65 heads + PointerHead)
.\AlphaLanguage.exe --mode compact           # Compact AlphaLang v2 (SOV, agglutinative, zero-marked, 100% round-trip)
.\AlphaLanguage.exe --mode radio             # Compact-R radio dialect + true syllable-deletion benchmark
.\AlphaLanguage.exe --mode coinage           # Smart phonosemantic word coinage + zero-shot FastMapListener

# Multi-Agent Grounded RL Environments
.\AlphaLanguage.exe --mode ma16              # Multi-Agent 16x16 survival PPO (arity broadcast protocol)
.\AlphaLanguage.exe --mode tactical          # Hardcore 20x20 6-room tactical PPO (31-word orders; supports --resume)
.\AlphaLanguage.exe --mode alley-ppo         # 41x21 Alley Fog-of-War cooperative PPO (supports --resume)

# Legacy Trainers & Earlier Milestones
.\AlphaLanguage.exe --mode ambient-trainer   # 120-card ambient Leitner trainer (progress_ambient.json)
.\AlphaLanguage.exe --mode trainer2k         # 2K Lexicon Leitner trainer (progress_2k.json + Tactical Briefing Lab)
.\AlphaLanguage.exe --mode trainer           # Legacy 44-word Leitner trainer (progress.json)
.\AlphaLanguage.exe --mode episodic          # 16x16 episodic narration
.\AlphaLanguage.exe --mode wiki              # Legacy 44-word agent_wiki manager (--wiki-action inspect|init|train)
.\AlphaLanguage.exe --mode readable          # v5 human-friendly atomic lexicon
.\AlphaLanguage.exe --mode morph             # v4 morphology + 2D PPO
.\AlphaLanguage.exe --mode traffic           # v3 two-way traffic lights PPO
.\AlphaLanguage.exe --mode 2d                # v2 egocentric 2D grid PPO
.\AlphaLanguage.exe --mode v1                # v1 static iterated learning baseline
```

## Evaluation, Checkpoints & Notifications (`--eval-only`, `--ckpt`, `--resume`)

For modes with saved checkpoints (`ambient`, `discourse`, `tactical`, `ma16`, `lex2k`, `episodic`, `readable`, `morph`, `traffic`, `recursive`, `compact`, `alley-ppo`, `coinage`, `radio`), skip training and launch the inspector directly via `--eval-only` (default checkpoint in `bin/`, or custom path via `--ckpt`). In `tactical` and `alley-ppo`, continue Stage 2 PPO from an existing checkpoint via `--resume`. All CLI inspectors trigger a persistent desktop notification when ready for command input (`src/core/alarm.py`).

```powershell
.\AlphaLanguage.exe --mode compact --eval-only
.\AlphaLanguage.exe --mode radio --eval-only
.\AlphaLanguage.exe --mode alley-ppo --eval-only
.\AlphaLanguage.exe --mode tactical --resume
.\AlphaLanguage.exe --mode morph --eval-only --ckpt bin\custom_model.pt
```

## Wiki Actions (`--wiki-action`)

When running in `--mode wiki`, specify `inspect` (default), `init`, or `train`:

```powershell
.\AlphaLanguage.exe --mode wiki --wiki-action inspect
.\AlphaLanguage.exe --mode wiki --wiki-action init
.\AlphaLanguage.exe --mode wiki --wiki-action train
```