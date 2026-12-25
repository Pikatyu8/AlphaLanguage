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
pip install torch --index-url https://download.pytorch.org/whl/cu135
```
4. Run the baseline experiment:
```powershell
python main.py
```

## Running Standalone Executable (Windows)

If you are using the pre-built release (`AlphaLanguage-win64.zip`), extract the archive and run `AlphaLanguage.exe` from the terminal (PowerShell or CMD). Ensure that the `agent_wiki` and `bin` folders remain in the same directory as the `.exe` file.

### Basic Launch
Run the default trainer mode (`v8`):
```powershell
.\AlphaLanguage.exe
```

### Available Modes (`--mode`)
You can select a specific simulation or training mode using the `--mode` flag:

```powershell
# Interactive & Visual Modes
.\AlphaLanguage.exe --mode 2d
.\AlphaLanguage.exe --mode trainer
.\AlphaLanguage.exe --mode trainer2k

# Training & Evaluation Experiments
.\AlphaLanguage.exe --mode lex2k
.\AlphaLanguage.exe --mode episodic
.\AlphaLanguage.exe --mode readable
.\AlphaLanguage.exe --mode morph
.\AlphaLanguage.exe --mode traffic

# Wiki Management
.\AlphaLanguage.exe --mode wiki
```

### Additional Flags
For experiment modes (`lex2k`, `episodic`, `readable`, `morph`, `traffic`), you can run evaluation on a saved checkpoint:
```powershell
.\AlphaLanguage.exe --mode episodic --eval_only --ckpt path\(\to\checkpoint.\)pt
```
*(Note: Replace `--eval_only` or `--wiki_action` with the exact flag names defined in your `argparse` configuration if hyphenated, e.g., `--eval-only`).*
