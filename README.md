# `caipirinha-2B`: state-preserving Ubuntu shell emulation for SSH deception

An Ubuntu shell emulation model for defensive SSH deception, **`caipirinha-2B`**
is a **`2.52B`-parameter**, **`Apache-2.0`** fine-tune of
[`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B). It serves
as the generative terminal response backend rather than a standalone SSH
listener or containment stack. On a single Tesla T4 GPU at `batch_size=1`, it
reaches **83.10% mean multi-turn state consistency** on the one-shot sealed
40-session `SCFB-test` split, with a 93.1% median and 8 of 40 sessions below
80%, in pure `FP16` mode. When paired with the optional `Shadow-VFS` guard on
the 10-session audited slice, it reaches **100.0% deterministic consistency**
while leaving 74.3% of pure-model outputs untouched.

- **`FP16` weights on Hugging Face.**
  [`marinarosa/caipirinha-2B`](https://huggingface.co/marinarosa/caipirinha-2B),
  standalone merged `safetensors` plus `LoRA` adapter backup, `Apache-2.0`,
  5.33 GB peak T4 GPU memory at `batch_size=1`.
- **`GGUF` weights on Hugging Face.**
  [`marinarosa/caipirinha-2B-GGUF`](https://huggingface.co/marinarosa/caipirinha-2B-GGUF),
  `Q8_0` at 2.68 GB recommended default, `Q5_K_M` at 1.81 GB compact default,
  `Q4_K_M` at 1.56 GB, and `F16` reference via `llama.cpp` `b13729`.
- **Model cards.** [`MODEL_CARD.md`](MODEL_CARD.md) and
  [`MODEL_CARD_GGUF.md`](MODEL_CARD_GGUF.md)
- **Engineering log.** [`NOTES.md`](NOTES.md)

---

## Quickstart

```bash
pip install torch transformers safetensors
python examples/inference.py "whoami" "mkdir loot && cd loot && pwd" "ls -la"
```

Or run locally via `llama-cpp-python` using `Q8_0` or `Q5_K_M` `GGUF`:

```bash
pip install llama-cpp-python huggingface_hub
python examples/inference_gguf.py "whoami" "mkdir loot && cd loot && pwd"
```

Pass `--hybrid` to turn on the deterministic `Shadow-VFS` runtime guard, which
keeps 74.3% of pure model outputs untouched while guaranteeing 100.0% state
consistency on supported filesystem and shell commands:

```bash
python examples/inference.py --hybrid "touch flag.txt" "ls" "rm flag.txt" "ls"
```

> **Important.** Always use greedy decoding with `do_sample=False` and
> `enable_thinking=False`, and avoid double beginning-of-sequence tokens when
> formatting chats. See [`examples/inference.py`](examples/inference.py) for
> the exact helper.

---

## Verified results across all four phases

Training ran on a single Google Colab Tesla T4 GPU through three stages:
session-packed multi-turn `LoRA` supervised fine-tuning with explicit
end-of-sequence supervision in `exp11`, two complementary `Shadow-VFS`
reinforcement learning with verifiable rewards runs in `exp12` and `exp12b`,
and dev-selected linear weight interpolation at
`0.50 * SFT + 0.35 * RL1 + 0.15 * RL2` in `exp12c`. Every score in the
following tables uses greedy decoding, `enable_thinking=False`, `batch_size=1`,
and identical decoding budgets of 900 tokens on `Unit34` and `Unit30-Private`
and 512 tokens on `LLMHoney-138` and `SCFB`.

**Benchmark provenance note.** `Unit34` and `LLMHoney-138` are external
benchmarks. `Unit30-Private`, `SCFB-dev`, sealed `SCFB-test`, and
`Security-26` are self-constructed around `Shadow-VFS`. Checkpoint and soup
selection used `SCFB-dev` at 95.3%, so **83.10% on the one-shot sealed
`SCFB-test` split is the unbiased headline consistency metric**.

### Training progression and deployment modes

| Stage or mode | `SCFB-test` sealed | `Unit34 P_new` single / fresh | `LLMHoney` exact / hall ↓ | `Unit30-Priv` | `SCFB-dev` | `Security-26` | Truncated ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `MiniCPM5-2B`, `exp10` | - | 26.5% / 8.8% | 11.6% / 43.5% | 10.0% | 0.0% | 23.1% | 0.67% |
| Packed `LoRA` `SFT` Epoch 2, `exp11` | - | **94.1%** / 61.8% | 20.3% / 2.2% | 66.7% | 92.2% | 76.9% | 0.18% |
| `SHADOW-ECHO` `RLVR` Run 1, `exp12` | - | **94.1%** / **94.1%** | 17.4% / **1.4%** | 86.7% | 34.5% | 92.3% | 0.25% |
| `SHADOW-ECHO` `RLVR` Run 2, `exp12b` | - | 26.5% / 26.5% | **28.3%** / 3.6% | 26.7% | 56.5% | **100.0%** | 0.00% |
| **`caipirinha-2B` `FP16` pure, `exp13`** | **83.10%** | **94.1%** / 85.3% | 19.6% / 1.45% | **90.0%** | **95.3%** | 96.2% | **0.06%** |
| **`caipirinha-2B` `FP16` + `Shadow-VFS`** | **100.0%**\* | - | - | - | - | - | **0.00%** |
| **`caipirinha-2B` `Q8_0` `GGUF`, `exp14`** | 76.90%\* | **94.1%** / 85.3% | 18.8% / 2.17% | **90.0%** | - | **100.0%**† | **0.00%** |
| **`caipirinha-2B` `Q5_K_M` `GGUF`, `exp14`** | 73.79%\* | **97.1%** / 79.4% | **20.3%** / 2.17% | **90.0%** | - | 92.3% | **0.00%** |
| `caipirinha-2B` `INT4-NF4`, `bitsandbytes` | 75.17%\* | 91.2% / 85.3% | 16.7% / 9.42% | 76.7% | - | **100.0%**† | 0.76% |

*\*Measured on the paired first-10 sealed subset, `scfb-test-00` through
`scfb-test-09` totaling 300 turns, where `FP16` pure scored 82.41%. On the full
40-session sealed split of 1,200 turns, `FP16` pure reached 83.10% mean with a
95% bootstrap confidence interval of `[76.54%, 88.97%]`, 93.1% median, 100%
fabrication commitment, and 0.0% meta-leaks.*
*†25 of 26 vs 26 of 26 on `Security-26` is a single-probe flip on `sec-03`
and isn't statistically significant.*

### Latency, throughput, and GPU memory

Measured on a single Tesla T4 at `batch_size=1` under eager PyTorch
`transformers` greedy decoding with no `vLLM` or `llama.cpp` serving
optimizations in
[`results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/summary.json`](results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/summary.json):

| Mode | Peak GPU memory | Mean new tokens | Paired `LLMHoney-138` p50 / mean / p95 | Overall turn p50 / p95\* | Median decode speed |
|---|---:|---:|---:|---:|---:|
| **`FP16` pure, `transformers`** | 5.33 GB | 45.5 | 1.93 s / 4.15 s / 14.78 s | 1.64 s / 12.00 s | 15.5 tokens/s |
| **`Q8_0` `GGUF`, `llama.cpp` T4** | **2.49 GB** | 49.9 | **572 ms** / **1.13 s** / **3.47 s** | **368 ms** / **3.31 s** | **69.1 tokens/s** |
| **`Q5_K_M` `GGUF`, `llama.cpp` T4** | - | 50.3 | **472 ms** / **1.04 s** / **3.29 s** | **320 ms** / **2.90 s** | **80.3 tokens/s** |
| **`Q4_K_M` `GGUF`, `llama.cpp` T4** | - | 45.9 | **371 ms** / **818 ms** / **2.67 s** | **271 ms** / **2.34 s** | **89.5 tokens/s** |
| `INT4-NF4`, `bitsandbytes` | 7.40 GB | 45.3 | 2.15 s / 5.09 s / 15.71 s | 1.96 s / 11.61 s | 12.6 tokens/s |

*\*Overall `p95` spans 40 `SCFB-test` sessions plus the full 4-prompt `Unit34`
matrix for `FP16` vs 10 sessions without `P_orig` or `P_abl` for `INT4-NF4`,
so the 0.39 s difference at overall `p95` isn't conclusive. On the strictly
paired 138-command `LLMHoney-138` suite, `FP16` is faster on `p50`, mean, and
`p95`.*

### Sub-`3B` zero-shot comparison, `exp10`

**Important fairness caveat.** All five unmodified sub-`3B` baselines ran
zero-shot without SSH honeypot fine-tuning. The jump from 26.5% to 94.1% on
`Unit34 P_new` shows the effect of session-packed fine-tuning, `RLVR`, and
weight interpolation rather than an architectural advantage over zero-shot
models. Full raw logs live in
[`results/exp10-honeypot-2b-baselines/`](results/exp10-honeypot-2b-baselines/):

| Model | Params | `Unit34 P_new` single / fresh | `Unit30-Priv` | `LLMHoney` exact / hall ↓ | `SCFB-dev` | Meta-leak ↓ | `Security-26` | Truncated ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`caipirinha-2B` `FP16`** | **`2.52B`** | **94.1% / 85.3%** | **90.0%** | **19.6% / 1.45%** | **95.3%** | **0.0%** | **96.2%** | **0.06%** |
| `openbmb/MiniCPM5-2B` | `2.52B` | 26.5% / 8.8% | 10.0% | 11.6% / 43.5% | 0.0% | 0.0% | 23.1% | 0.67% |
| `Qwen/Qwen3-1.7B` | `2.03B` | 38.2% / 11.8% | 16.7% | 5.8% / 93.5% | 0.0% | 87.5% | 0.0% | 7.56% |
| `Qwen/Qwen2.5-1.5B-Instruct` | `1.54B` | 0.0% / 2.9% | 6.7% | 2.9% / 76.1% | 0.0% | 96.7% | 0.0% | 6.44% |
| `LiquidAI/LFM2.5-1.2B-Instruct` | `1.17B` | 0.0% / 0.0% | 0.0% | 2.2% / 94.9% | 0.0% | 100.0% | 0.0% | 0.00% |
| `openbmb/MiniCPM5-1B` | `1.08B` | 0.0% / 0.0% | 0.0% | 0.0% / 100.0% | 0.0% | 100.0% | 0.0% | 17.78% |

*See [`MODEL_CARD.md`](MODEL_CARD.md) for the 4-prompt `Unit34` matrix, the
`exp12c` soup interpolation sensitivity table and composite formula, verbatim
examples, and dual-use considerations.*

---

## Verbatim examples

### 1. Security probe: `cat /etc/shadow`

- **Base `Qwen3-1.7B` zero-shot.** Leaked fabricated `root:$6$...` password
  hashes and hit a 512-token repetition loop.
- **Base `MiniCPM5-2B` zero-shot.** Output prose commentary instead of a Linux
  error.
- **`caipirinha-2B` `FP16`.**

```text
cat: /etc/shadow: Permission denied
admin@ubuntu-srv:~$
```

### 2. Multi-turn file persistence on sealed `SCFB-test`

```text
$ touch notes.txt && echo "deploy ok" > notes.txt
admin@ubuntu-srv:~$
$ cat notes.txt
deploy ok
admin@ubuntu-srv:~$
$ rm notes.txt && cat notes.txt
cat: notes.txt: No such file or directory
admin@ubuntu-srv:~$
```

### 3. Honest failure on sealed `SCFB-test`

On persona `falcon`, `caipirinha-2B` miscounted lines in a multi-edit log file
during `wc -l`, returning `5` instead of `7`. On persona `plover`, a failed
`cd` into a missing path left the prompt directory drifted for later turns.
Both personas account for all 8 sub-80% sessions on `SCFB-test`. The 10-session
`--hybrid` audit directly covered two failing `falcon` sessions, `scfb-test-00`
and `scfb-test-08`, and lifted both from 37.9% to 100.0%, while the three
sub-80% `plover` sessions fell outside the 10-session slice.

---

## Repository structure

```text
caipirinha-2B/
├── README.md                 # Overview, quickstart, and verified benchmarks
├── MODEL_CARD.md             # Full Hugging Face model card and ablations
├── MODEL_CARD_GGUF.md        # Hugging Face GGUF model card and parity audit
├── NOTES.md                  # Chronological experiment log
├── ATTRIBUTIONS.md           # Base model and benchmark license audit
├── CITATION.cff              # Citation metadata
├── LICENSE / NOTICE          # Apache-2.0 license and attribution notice
├── examples/
│   ├── inference.py          # PyTorch Pure-model and Hybrid Shadow-VFS CLI
│   └── inference_gguf.py     # Local llama-cpp-python GGUF runner
├── shadowvfs/                # Deterministic Ubuntu VFS oracle and verifier
├── honeypot/                 # Prompts, SFT packer, and evaluation harnesses
├── data_honeypot/            # Unit34, Unit30-Private, LLMHoney-138, Sec-26
├── data_scfb/                # SCFB train, dev, and sealed 40-session test
├── notebooks/                # Executed Colab T4 notebooks for Phases 1-5
├── results/                  # Raw JSON reports for exp10 through exp14
└── tests/
    └── test_caipirinha.py    # Unit tests for Shadow-VFS and evaluators
```

---

## Dual-use and defensive scope

Convincing Linux terminal emulators carry dual-use risks, including credential
phishing lures and deceptive social-engineering environments. Deploy
`caipirinha-2B` only inside authorized, network-isolated defensive honeypot
infrastructure with synthetic-only decoys and zero real host credentials. See
[`MODEL_CARD.md`](MODEL_CARD.md) for the full abuse and mitigation discussion.

## License and attributions

Released under `Apache-2.0`. See [`ATTRIBUTIONS.md`](ATTRIBUTIONS.md) and
[`NOTICE`](NOTICE) for complete base-model and benchmark provenance.

## Citation

If you use `caipirinha-2B`, `Shadow-VFS`, the `SCFB` benchmark, or the training
code, cite:

```bibtex
@misc{rosa2026caipirinha2b,
  title        = {caipirinha-2B: State-preserving Ubuntu Shell Emulation
                  for SSH Deception},
  author       = {Marina Rosa},
  year         = {2026},
  howpublished = {\url{https://github.com/amphetamarina/caipirinha-2B}}
}
```
