# AlphaLanguage

Emergent communication research sandbox using multi-agent reinforcement learning, discrete Gumbel-Softmax channels, and neural iterated learning.

## Setup (Windows / CUDA)

1. Check your CUDA version via `nvidia-smi`.
2. Create and activate a virtual environment:
```powershell
python -m venv venv
.\venv\Scripts\activate
```
3. Install PyTorch matching your CUDA version (example for CUDA 13.5):
```powershell
pip install torch --index-url https://pytorch.org
```
4. Run the default mode (`ambient`):
```powershell
python main.py
```

## Running Standalone Executable (Windows)

If you are using the pre-built release (`AlphaLanguage-win64.zip`), extract the archive and run `AlphaLanguage.exe` from the terminal (PowerShell or CMD). Ensure that the `agent_wiki` and `bin` folders remain in the same directory as the `.exe` file. The executable resolves `agent_wiki/` and `bin/` relative to its own folder even when launched from another working directory.

> Note: Training `--mode lex2k` without `--eval-only` requires the local `data/words_cefr/` dataset (not bundled in release archives).

### Basic Launch
Run the default mode (`ambient`):
```powershell
.\AlphaLanguage.exe
```

### Available Modes (`--mode`)
Select a specific simulation, trainer, or research experiment using `--mode`:

```powershell
# Current Milestones & Ambient Mode
.\AlphaLanguage.exe --mode ambient          # Default: ambient descriptions + AmbientListener (22 heads)
.\AlphaLanguage.exe --mode world            # 41x21 procedural world explorer (8 landmarks, trails/bridges)
.\AlphaLanguage.exe --mode discourse        # Multi-sentence DiscourseListener (Ellipsis + ko coreference)
.\AlphaLanguage.exe --mode tactical         # Hardcore 20x20 6-room tactical PPO (31-word orders; supports --resume)
.\AlphaLanguage.exe --mode ma16             # Multi-Agent 16x16 survival PPO

# Interactive Trainers & 2D World
.\AlphaLanguage.exe --mode ambient-trainer  # 120-card ambient Leitner trainer
.\AlphaLanguage.exe --mode trainer2k        # 2K Lexicon Leitner trainer (incl. option 7: Tactical Briefing Lab)
.\AlphaLanguage.exe --mode trainer          # 44-word Leitner trainer
.\AlphaLanguage.exe --mode 2d

# Research Experiments
.\AlphaLanguage.exe --mode v1
.\AlphaLanguage.exe --mode traffic
.\AlphaLanguage.exe --mode morph
.\AlphaLanguage.exe --mode readable
.\AlphaLanguage.exe --mode episodic
.\AlphaLanguage.exe --mode lex2k

# Agent Wiki Management
.\AlphaLanguage.exe --mode wiki
```

### Evaluation & Checkpoints (`--eval-only`, `--ckpt`)
For modes that support checkpoints (`ambient`, `discourse`, `tactical`, `ma16`, `lex2k`, `episodic`, `readable`, `morph`, `traffic`), you can skip training and launch the inspector directly using `--eval-only` (loads the default checkpoint from `bin/` or a custom path via `--ckpt`). In `tactical` mode you can also continue Stage 2 PPO from an existing checkpoint via `--resume`. All inspectors pop up a persistent notification when command input is ready (`src/core/alarm.py`).

```powershell
# Load default checkpoint from bin/
.\AlphaLanguage.exe --mode ambient --eval-only
.\AlphaLanguage.exe --mode ma16 --eval-only

# Load a custom checkpoint file
.\AlphaLanguage.exe --mode morph --eval-only --ckpt bin\custom_model.pt
```

### Wiki Actions (`--wiki-action`)
When running in `wiki` mode, specify an action (`inspect` by default, `init`, or `train`):

```powershell
.\AlphaLanguage.exe --mode wiki --wiki-action inspect
.\AlphaLanguage.exe --mode wiki --wiki-action init
.\AlphaLanguage.exe --mode wiki --wiki-action train
```