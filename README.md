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

## Language Architecture (v0.19.1)

- **33-syllable inventory (`src/v9_lexicon2k/grammar.py`):** 32 content syllables (no `u`) + reserved grammar vowel `u`.
- **7-consonant grammar matrix (29 `GRAMMAR_MARKERS` + 4 `u+V` `PREFIX_MARKERS` + 5 radio control tokens):**
  - `u` = `NEG` (polarity; always placed last in suffixed words for a prefix-free bijection)
  - `uk-`: `uka=PAST`, `uke=PRES`, `uki=FUT`, `uko=PROG`
  - `um-`: `uma=PERF`, `ume=COND`, `umi=SOME`, `umo=NONE`
  - `ul-`: `ula=SG`, `ule=DU`, `uli=PL`, `ulo=ALL`
  - `ut-`: `uta=1:1`, `ute=1:N`, `uti=N:1`, `uto=N:M`
  - `us-`: `usa=DECL`, `use=Q`, `usi=IMP`, `uso=PASS`
  - `ur-`: `ura=VERB`, `ure=NOM`, `uri=ADJ`, `uro=ADV`
  - `un-`: `una=AGT`, `une=PAT`, `uni=CAUS`, `uno=TGT`
  - `u+V` prefixes/concord: `ua=AFF`, `ue=EFF`, `ui=CLASS` (`ui` + leading content syllable), `uo=ACT`
  - Medial-`u` radio control tokens: `lauloso=AFF`, `keumiki=NEG`, `taura=ACT`, `neuso=PASS`, `sauti=RB`
- **32 phonosemantic prefixes (`src/v9_lexicon2k/phonosemantics.py`):** Every content root's first syllable encodes POS & semantic class (zero collisions, zero 3+ consecutive vowels across the entire 2,214-root `agent_wiki/lexicon_2k.json`):
  - Vowels (function & deixis): `a-` prepositions/conjunctions · `e-` space/time/sectors · `i-` pronouns/determiners/numbers/`wh-` · `o-` modals/auxiliaries (`be/have/do`)
  - `r-` verbs: `ra-` motion/change · `re-` mind/speech/sense · `ri-` action (default) · `ro-` state/relation
  - `t-` concrete nouns: `ta-` objects/materials · `te-` tech/devices · `ti-` nature/weather · `to-` places/buildings
  - `k-` abstract nouns: `ka-` abstract concepts (default) · `ke-` science/info/systems · `ki-` events/processes/time · `ko-` units/law/measures
  - `n-` beings & agents: `na-` people/roles · `ne-` animals/organisms · `ni-` AI/robots/drones · `no-` groups/orgs
  - `s-` physical adjectives: `sa-` colors/signals · `se-` size/shape · `si-` conditions/states · `so-` sensory/material
  - `l-` abstract adjectives: `la-` value/quality (default) · `le-` mental/synthetic · `li-` age/novelty/order · `lo-` scope/social/spatial
  - `m-` adverbs/discourse: `ma-` manner · `me-` degree/focus · `mi-` frequency/aspect · `mo-` logic/discourse
- **5-tier lossless dialect family (100.00% verified round-trip):**
  - **`Simple v1` (`--mode recursive`):** Analytic SVO baseline (`76.6w`) with explicit markers for learning and baseline comparisons.
  - **`Compact v2` (`--mode compact`):** SOV, role prefixes (`uni-/ue-/uno-`), agglutinative `u`-suffixes (`NEG='u'` always last), zero-marked defaults (`DECL/PRES/SG/REL_1_1/ACT/AFF`). `44.9w` (`-41.4%` vs `v1`, `-34.4%` vs `EN content`, `139.6 syl`).
  - **`Compact-R` (`--mode radio`):** Noise-robust radio dialect built directly on `Compact v2` — no zero-marking, `ui<cls>` class concord, high-contrast medial-`u` polarity/voice tokens (`lauloso`/`keumiki`, `taura`/`neuso`), `VV+u` hiatus splitting (`0` words with 3+ vowels), and `sauti` readback for `S2`/`S3`. `83.9w` (`270.8 syl`, `1.87x` vs `v2`).
  - **`Simple-R` (`--mode radio`):** Noise-robust radio dialect built directly on analytic `Simple v1` with the same role tags, class concord, orthogonal polarity/voice tokens, and `sauti` readback. `123.0w` (`1.61x` vs `v1`, `0` words with 3+ vowels).
  - **English / Syntax Tree (AST):** Full bi-directional tooling in `--mode unified-trainer`.

## Why AlphaLanguage Is Not Just an English Wrapper

AlphaLanguage honestly borrows its **base 2,214-lemma concept list** (`agent_wiki/lexicon_2k.json`) from CEFR A1–B1 and Google Books frequencies (with English glosses provided for human inspection and training). However, the language itself is structurally distinct from English — not a word-for-word cipher or relexification:

- **Self-segmenting phonology:** Content roots use 32 syllables with zero `u` and zero 3+ vowel clusters, while `u` is reserved exclusively for grammar and radio control. Root vs. affix boundaries are unambiguous without spaces or a dictionary.
- **Built-in phonosemantic ontology:** Every root's leading syllable encodes its POS and semantic class (`ni-` AI/agent, `te-` tech/device, `ri-` action verb, `si-` physical state, `sa-` color/signal, etc.).
- **Native categories absent from English morphology:** First-class relation arity (`uta=1:1`, `ute=1:N`, `uti=N:1`, `uto=N:M`), dual and quantifier numbers (`ule=DU`, `umi=SOME`, `umo=NONE`, `ulo=ALL`) inside one paradigm, prefix case roles (`una/une/uni/uno/ue`), zero-exception POS derivation (`ura/ure/uri/uro`), and Bantu-style noun-class concord (`ui<cls>`) in radio dialects.
- **Non-English typology & true compression:** `Compact v2` uses SOV head-final word order, agglutinative prefix+suffix morphology with a prefix-free bijection (`NEG='u'` always last), and zero-marked defaults (`DECL/PRES/SG/REL_1_1/ACT/AFF`). At `44.9w`, it is **`-34.4%` shorter in words than stripped English content words** while remaining `100.00%` losslessly reversible.
- **Channel-engineered error resilience:** Against an *identically noise-trained* `Noisy v2` baseline, `Compact-R`'s redundancy alone adds **`+39.6%` on `S3_Action @50%` i.i.d. syllable deletion** (`77.8%` vs. `38.2%`), **`+27.4%` on unleaked negation** (`94.3%` vs. `66.9%`), and **`14/14 = 100.0%`** leave-one-part-out recovery (`s3_all=5.8%`, random chance `6.25%`).
- **Raw-syllable neural grounding & emergent protocols:** None of the neural listeners ever receive English tokens — they parse a 35–36 token syllable stream directly, verified via `CausalSwap`/`NodeSwap` (`100.0%`), physics-broken OOD worlds (`S1=99.8%`, `S2=100.0%`, `S3=98.4%`, `S_Pro_ko=99.2%`), and `5,462` unseen minimal-pair neologisms (`100.0%`). Earlier milestones (`v1–v5`, `ma16` Slot 2) also evolve discrete protocols directly through grounded RL without English supervision.

## Latest Verified Benchmarks (7-Consonant Grammar Matrix, RTX 4060)

| Mode | Result |
|---|---|
| `lex2k` | `2,214` roots (`1s:32, 2s:760, 3s:1,422, 4s:0`, `29` `u`-markers, `collisions:0`, `3+vowels:0`); `GramAcc/Voice=100.0%`, `ArityMCC=1.000`, `TenseF1=1.000`, `SubjR=99.4%`, `ObjR=99.4%`, `VerbR=100.0%` |
| `ambient` | `Exact22=100.0%`, `MeanAcc=100.0%`, `MinAcc=100.0%`, `MeanF1=1.000`, `MeanMCC=1.000` |
| `discourse` | Grounded `S1=99.8%`, `S2=100.0%`, `S3=100.0%`, `S_Pro_ko=100.0% (coref=100.0%)`; OOD physics-broken (`500` worlds): `S1=99.8%`, `S2=100.0%`, `S3=98.4%`, `S_Pro_ko=99.2% (coref=99.8%)` |
| `recursive` | `Simple v1` (`76.6w`): `DocAll(65)=99.0%`, `Depth-4=98.4%`, `CausalSwap=100.0%`, `NodeSwap=99.6%` |
| `compact` | `Compact v2` (`44.9w`, `139.6 syl`, `100.00%` round-trip): `DocAll(65)=100.0%`, `Depth-4=99.8%`, `CausalSwap=100.0%`, `NodeSwap=100.0%` |
| `radio` | `Compact-R` (`83.9w`, `270.8 syl`, `0` 3+V, `seam=0`, `CR->v2/v1=100.00%`) `CleanAll=99.8%`; `Simple-R` (`123.0w`, `0` 3+V, `SR->v1=100.00%`) `CleanAll=98.8%`; `Noisy v2` (identical noise mix) `CleanAll=100.0%`; i.i.d. `@20%`: `CR 97.5%/99.7%`, `SR 95.2%/99.6%`, `Nv2 80.0%/87.1%`, `Cv2 57.5%/82.7%`, `Cv1 56.0%/79.6%`; `@40%`: `CR 84.0%/98.2%`, `SR 81.8%/97.8%`, `Nv2 58.0%/76.1%`; `@50%`: `CR 77.8%/95.5% (Unleaked 94.3%)`, `SR 66.5%/94.7% (93.7%)`, `Nv2 38.2%/68.6% (66.9%)`; word-del `@25%`: `CR 86.5%/92.5%`, `SR 86.0%/93.5%`, `Nv2 70.0%/88.6%`; `@40%`: `CR 67.8%/87.5%`, `SR 64.0%/86.2%`, `Nv2 52.5%/81.1%`; `@50%`: `CR 57.8%/81.0% (Unleaked 78.8%)`, `SR 43.8%/81.4% (80.0%)`, `Nv2 40.0%/76.0% (75.1%)`; burst `@20%`: `CR 85.2%/92.9%`, `SR 82.5%/92.4%`, `Nv2 74.2%/88.8%`; `@50%`: `CR 48.5%/78.2% (Unleaked 77.4%)`, `SR 43.0%/76.0% (75.2%)`, `Nv2 39.5%/71.7% (67.6%)`; Leave-One-Part-Out: `CR 14/14=100.0%` (`s3_all=5.8%`), `SR 14/14=98.8–100.0%` (`s3_all=9.7%`) |
| `coinage` | `Random Unseen Exact9=100.0%`, `1-Syl MinPairs=100.0%`, `Def-Swap=100.0%` |
| `ma16` | `WITH-COMMS=99.2%` vs `MUTED-SCOUT=1.6%` (`1:1/1:N/N:M=100.0%`, `N:1=97.2%`, `V2=4`) |
| `tactical` | `TacticalListener Exact17=99.8%`, `ToolAcc=100.0%`, `ArityMCC=1.000`, `MeanF1=1.000`; `WITH-BRIEFING=96.9%` vs `MUTED=0.0%` (`Fault=0.0%`, `Bat=0.0%`, `Red=1.6%`, `Pat=0.8%`, `TO=0.8%`) |
| `alley-ppo` | `AlleyCompactListener Exact7=99.9%`, `Sight=100.0%`, `LmMCC=1.000`, `PolF1=1.000`; `WITH-COMMS=99.2%` vs `MUTED=0.0%` (`WrongLock=0.8%`, `TO=0.0%`, `DecoyPassed=98.6% (n=71)`) |

## Running Standalone Executable (Windows)

If you are using the pre-built release (`AlphaLanguage-win64.zip`), extract the archive and **double-click `launch.bat`** for an interactive menu (no terminal required) — it launches the Unified Grand Trainer, `--eval-only` inspectors, or custom flags, and also works when running from source.

You can also run `AlphaLanguage.exe` directly from PowerShell or CMD. Keep `launch.bat`, `agent_wiki`, and `bin` beside `AlphaLanguage.exe`. The executable resolves `agent_wiki/` and `bin/` relative to its own folder even when launched from another working directory.

> Note: Training `--mode lex2k` without `--eval-only` requires the local `data/words_cefr/` dataset (not bundled in release archives).

## Available Modes (`--mode`)

```powershell
# Unified Human Trainer (Recommended)
.\AlphaLanguage.exe --mode unified-trainer   # All-in-one trainer: Leitner words & 29 u-markers, prefix/suffix lab,
                                             # EN -> Simple v1/Compact v2/Compact-R translator (+ disambiguation & S-V-O builder),
                                             # recursive passage quiz, Compact-R/Simple-R static drill (10..50%),
                                             # AlleyWorld, Tactical Briefing Lab, smart phonosemantic coinage, unified stats

# Core Language & Dialect Pipeline
.\AlphaLanguage.exe --mode lex2k             # Rebuild 2,214-root phonosemantic lexicon + train MorphemeTransformer
.\AlphaLanguage.exe --mode ambient           # Default: ambient descriptions + AmbientListener (22 heads)
.\AlphaLanguage.exe --mode world             # 41x21 procedural world explorer (Alley Fog-of-War & Open Landscape)
.\AlphaLanguage.exe --mode discourse         # Multi-sentence DiscourseListener (Ellipsis + pronoun coreference + OOD mix)
.\AlphaLanguage.exe --mode recursive         # Simplified AlphaLang v1 (4-level nested 'which', 65 heads + PointerHead)
.\AlphaLanguage.exe --mode compact           # Compact AlphaLang v2 (SOV, role prefixes, agglutinative, zero-marked)
.\AlphaLanguage.exe --mode radio             # Dual radio dialects (Compact-R & Simple-R) + i.i.d./word/burst/LOPO suite
.\AlphaLanguage.exe --mode coinage           # Smart phonosemantic word coinage + zero-shot FastMapListener

# Multi-Agent Grounded RL Environments
.\AlphaLanguage.exe --mode ma16              # Multi-Agent 16x16 survival PPO (arity broadcast protocol)
.\AlphaLanguage.exe --mode tactical          # Hardcore 20x20 6-room tactical PPO (31-word orders; supports --resume)
.\AlphaLanguage.exe --mode alley-ppo         # 41x21 Alley Fog-of-War cooperative PPO (supports --resume)

# Legacy Trainers & Earlier Milestones
.\AlphaLanguage.exe --mode ambient-trainer   # Ambient Leitner trainer (progress_ambient.json)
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

## Evaluation, Checkpoints & Flags (`--eval-only`, `--ckpt`, `--resume`, `--no-input-prompt`, `--no-notif`)

For modes with saved checkpoints (`ambient`, `discourse`, `tactical`, `ma16`, `lex2k`, `episodic`, `readable`, `morph`, `traffic`, `recursive`, `compact`, `alley-ppo`, `coinage`, `radio`), skip training and launch the inspector directly via `--eval-only` (default checkpoint in `bin/`, or custom path via `--ckpt`). In `tactical` and `alley-ppo`, continue Stage 2 PPO from an existing checkpoint via `--resume`.

All 10 core CLI inspectors trigger a desktop notification when ready (`src/core/alarm.py`). Use `--no-input-prompt` to exit automatically after training/eval (ideal for batch runs) and `--no-notif` to suppress popup notifications.

```powershell
.\AlphaLanguage.exe --mode radio --no-input-prompt --no-notif
.\AlphaLanguage.exe --mode discourse --no-input-prompt --no-notif
.\AlphaLanguage.exe --mode compact --eval-only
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