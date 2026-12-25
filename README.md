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
```

#### `src/__init__.py`
```python
"""AlphaLanguage core package."""