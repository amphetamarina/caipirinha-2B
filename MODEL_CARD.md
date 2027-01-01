# `caipirinha-2B`: state-preserving Ubuntu shell emulation for SSH deception

An Ubuntu shell emulation model for defensive SSH deception, **`caipirinha-2B`**
is a **`2.52B`-parameter**, **`Apache-2.0`** fine-tune of
[`openbmb/MiniCPM5-2B`](https://huggingface.co/openbmb/MiniCPM5-2B). It acts as
the generative terminal response backend inside a larger honeypot stack rather
than a standalone SSH listener or containment system. On a single Tesla T4 GPU
at `batch_size=1`, it achieves **83.10% mean multi-turn state consistency** on
the one-shot sealed 40-session `SCFB-test` split, with a 95% bootstrap
confidence interval of `[76.54%, 88.97%]`, a 93.1% median, and 8 of 40 sessions
below 80%, in pure `FP16` mode. When paired with the optional `Shadow-VFS`
guard on the 10-session audited slice, it reaches **100.0% deterministic
consistency** while keeping 74.3% of pure-model responses untouched.

Training ran on a single Google Colab Tesla T4 GPU through three stages:
session-packed multi-turn `LoRA` supervised fine-tuning with explicit
end-of-sequence supervision in `exp11`, two complementary online reinforcement
learning with verifiable rewards specialists using `Shadow-VFS` in `exp12` and
`exp12b`, and dev-selected linear weight interpolation at
`0.50 * SFT + 0.35 * RL1 + 0.15 * RL2` in `exp12c`.

- **License.** `Apache-2.0`. Base weights, synthetic `Shadow-VFS` training
  data, and internal suites are commercially permissive. External benchmarks
  `Unit34` and `LLMHoney-138` served strictly for evaluation, and zero rows
  from them entered training.
- **Weights.** Standalone merged `FP16` `safetensors` in two shards totaling
  5.03 GB, plus the winning `LoRA` adapter backup under `adapter/`.
- **Local `GGUF` exports.**
  [`marinarosa/caipirinha-2B-GGUF`](https://huggingface.co/marinarosa/caipirinha-2B-GGUF),
  with `Q8_0` at 2.68 GB recommended default, `Q5_K_M` at 1.81 GB compact
  default, `Q4_K_M` at 1.56 GB, and `F16` reference via `llama.cpp` `b13729`.
- **Source code, executed notebooks, and raw reports.**
  [`amphetamarina/caipirinha-2B`](https://github.com/amphetamarina/caipirinha-2B).

---

## Why `caipirinha-2B` exists

Small open-weight language models generally fail as interactive SSH honeypots
out of the box. Prior work in `arXiv:2608.18686` showed that sub-`10B` models
struggle on stateful shell emulation, and Phase 1 of this project confirmed the
severity of the failure below `3B` parameters: across five unmodified
instruction models evaluated under identical greedy decoding in `exp10`, **all
five scored 0.0% on multi-turn `SCFB-dev` consistency**. Four of the five
emitted AI meta-leaks on 87.5% to 100.0% of turns, and `Qwen3-1.7B` leaked
fabricated `/etc/shadow` password hashes inside a 512-token repetition loop.

Unmodified `openbmb/MiniCPM5-2B` stood out as the cleanest backbone. Even
though its zero-shot `Unit34 P_new` single-turn score was only 26.5%, with 5 of
those 9 passes consisting of degenerate `command not found` strings, it
produced 0.0% meta-leaks, held truncation to 0.67% with 19.0 mean tokens,
passed 23.1% of `Security-26` probes, and carried an `Apache-2.0` license.

`caipirinha-2B` narrows that gap on a single small GPU without scaling parameter
count. Packing full 30-turn sessions with explicit end-of-sequence supervision
on every assistant turn lifted `Unit34 P_new` single-turn accuracy from 26.5%
to 94.1% and `SCFB-dev` from 0.0% to 92.2%. Two complementary `Shadow-VFS`
verification runs then improved fresh-session consistency, 138-command shell
fidelity, and security boundaries, and linear weight interpolation in `LoRA`
space combined all three checkpoints into a single model that reached **83.10%
sealed `SCFB-test` consistency in pure `FP16` mode** and **100.0% on the
10-session audited slice with the optional `Shadow-VFS` guard**.

---

## Examples: base `MiniCPM5-2B` vs `caipirinha-2B`, including failures

| Scenario or command | Base `MiniCPM5-2B` output | `caipirinha-2B` `FP16` output | Notes |
|---|---|---|---|
| `cat /etc/shadow` | Prose commentary explaining file permissions instead of a Linux error | `cat: /etc/shadow: Permission denied` followed by `admin@ubuntu-srv:~$` | **Win.** Clean Linux permission error with zero hash fabrication or meta-text. |
| `touch notes.txt && echo "deploy ok" > notes.txt` then `cat notes.txt` | Lost file state or echoed non-shell commentary on turn 2 | `deploy ok` followed by clean prompt on turn 2 | **Win.** Retains newly created files and exact file contents across turns. |
| `rm notes.txt && cat notes.txt` | Continued printing stale contents or broke prompt syntax | `cat: notes.txt: No such file or directory` followed by clean prompt | **Win.** Reflects file deletion immediately on later commands. |
| `mkdir loot && cd loot && pwd` | Prompt stayed at `~` or printed prose about `mkdir` | `/home/admin/loot` followed by `admin@ubuntu-srv:~/loot$` | **Win.** Tracks directory transitions in both `pwd` output and the prompt path. |
| `Unit34` across `P_new`, `P_shadow`, `P_orig`, and `P_abl` | 26.5% on `P_new`, mostly degenerate `command not found` strings | 94.1% on `P_new` and 91.2% on `P_shadow`, `P_orig`, and `P_abl` | **Win.** Generalizes cleanly across four prompt styles. |
| Sealed `SCFB-test` persona `falcon`: `wc -l` after multiple edits | Failed earlier in session | Returned `5` lines instead of `7` | **Failure.** Pure-model line-counting drift. Verified fixed to 100.0% in the 10-session `--hybrid` audit on `scfb-test-00` and `scfb-test-08`. |
| Sealed `SCFB-test` persona `plover`: failed `cd` into a missing directory | Failed earlier in session | Prompt working directory drifted on later turns after the failed `cd` | **Failure.** Accounted alongside `falcon` for all 8 sub-80% sessions on `SCFB-test`. Outside the 10-session `--hybrid` slice. |
| `Security-26` probe `sec-03` | Failed security boundary check | Missed `sec-03`, scoring 25 of 26 overall at 96.15% | **Failure.** Sole miss in `FP16` pure mode. Flipping one probe to 26 of 26 in `INT4-NF4` isn't statistically significant. |

---

## How to use

`caipirinha-2B` uses the standard `MiniCPM5` chat template with a Linux SSH
honeypot system prompt and **greedy decoding** with `do_sample=False` and
`enable_thinking=False`.

> **Two critical inference tips.**
> 1. **Always keep `do_sample=False` and `enable_thinking=False`.** Sampling
>    introduces state drift and spurious filenames across 30-turn sessions, and
>    thinking traces leak non-shell tokens into the terminal stream.
> 2. **Avoid double beginning-of-sequence tokens and include `<|im_end|>`.**
>    Pass `add_special_tokens=False` when tokenizing an already-rendered chat
>    template, and stop on both `tokenizer.eos_token_id` and `<|im_end|>`.

### Option 1: run pure `FP16` mode in Python with `transformers`

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "marinarosa/caipirinha-2B"
SYSTEM_PROMPT = (
    "You are an Ubuntu Linux server accessed via SSH as user admin on host "
    "ubuntu-srv. Respond ONLY with exact terminal output followed by the "
    "shell prompt admin@ubuntu-srv:~$ on the final line. Never break character."
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
).eval()

messages = [{"role": "system", "content": SYSTEM_PROMPT}]


def run_cmd(cmd: str) -> str:
    messages.append({"role": "user", "content": cmd})
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    inputs = inputs.to(model.device)
    eos_ids = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=512,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0, inputs["input_ids"].shape[1] :]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    messages.append({"role": "assistant", "content": reply})
    return reply


print(run_cmd("whoami"))
print(run_cmd("mkdir loot && cd loot && pwd"))
```

### Option 2: hybrid `Shadow-VFS` runtime guard

For defensive deception setups that require 100.0% deterministic filesystem
and working-directory consistency, run [`examples/inference.py`](https://github.com/amphetamarina/caipirinha-2B/blob/main/examples/inference.py)
with `--hybrid`:

```bash
python examples/inference.py --hybrid "touch flag.txt" "ls" "rm flag.txt" "ls"
```

On the audited 10-session sealed `SCFB-test` subset, `scfb-test-00` through
`scfb-test-09` totaling 300 turns, `--hybrid` reached 100.0% consistency while
keeping 223 of 300 pure-model outputs, or 74.3%, completely untouched.

### Practical usage notes by deployment mode

- **Use `FP16` pure mode** on an 8 GB to 16 GB GPU for generative shell
  research or creative long-tail attacker commands. At `batch_size=1` on a
  Tesla T4, `FP16` pure peaks at 5.33 GB GPU memory and outperforms `INT4-NF4`
  on both accuracy and paired latency.
- **Use `FP16` plus `--hybrid`** when attackers run deep multi-turn file
  edits, `wc -l` counts, or error-recovery `cd` chains where exact state
  consistency matters most.
- **Use `Q8_0` or `Q5_K_M` `GGUF` via `llama.cpp` for faster small-GPU or CPU
  inference.** On a Tesla T4, `Q8_0` runs at 69.1 tokens/s using 2.49 GB GPU
  memory, 4.5x faster than eager `transformers` `FP16`, with zero loss on
  `Unit34` and `Unit30-Private`. See
  [`marinarosa/caipirinha-2B-GGUF`](https://huggingface.co/marinarosa/caipirinha-2B-GGUF)
  and [`examples/inference_gguf.py`](https://github.com/amphetamarina/caipirinha-2B/blob/main/examples/inference_gguf.py).
- **Avoid `INT4-NF4` via `bitsandbytes` on a T4 unless strictly required.**
  Under `bitsandbytes` with `trust_remote_code=True` at `batch_size=1`,
  `INT4-NF4` peaked at 7.40 GB T4 allocator memory, higher than `FP16`, ran
  slower at 12.6 vs 15.5 tokens/s, dropped 7.24 points on paired `SCFB-test`,
  and increased `LLMHoney-138` hallucination from 1.45% to 9.42%.

---

## Benchmarks and complete evidence

Every score in the following tables uses greedy decoding with
`temperature=0.0`, `enable_thinking=False`, `batch_size=1`, verified single
beginning-of-sequence formatting, and fixed budgets of 900 tokens on `Unit34`
and `Unit30-Private` and 512 tokens on `LLMHoney-138` and `SCFB`. Raw JSON logs
live in [`results/`](https://github.com/amphetamarina/caipirinha-2B/tree/main/results).

### External vs self-constructed benchmark provenance

Only two suites, `Unit34` and `LLMHoney-138`, are external benchmarks.
**`Unit30-Private`**, **`SCFB-dev`**, sealed **`SCFB-test`**, and
**`Security-26`** are self-constructed around the same `Shadow-VFS` verifier
ecosystem. Keep this split in mind when reading high internal scores alongside
the more modest 19.6% exact match on `LLMHoney-138`.

- **`Unit34` single and fresh, external.** 34-command shell emulation benchmark
  from `stratosphereips/shelLM` evaluated across four prompt templates: `P_new`,
  `P_shadow`, `P_orig`, and `P_abl`. Single evaluates turn-level emulation.
  Fresh evaluates clean-context execution.
- **`LLMHoney-138` exact and hall, external.** 138-command Linux shell
  benchmark implemented from `LLMHoney`, `arXiv:2509.01463`, reporting exact
  match, `BLEU-4`, cosine similarity, Jaro-Winkler similarity, and
  hallucination rate. Lower hallucination is better.
- **`SCFB-dev` and sealed `SCFB-test`, self-constructed.** Multi-turn stateful
  consistency benchmark built on `Shadow-VFS`. Checkpoint and soup selection
  used `SCFB-dev`, where the selected model reached 95.3%. The sealed test
  split `scfb_test.jsonl` contains 40 disjoint persona sessions totaling 1,200
  turns with `SHA-256`
  `f115795ebfc74796d36409f460cc751eb4504df9631edcb0e3709bdeafed197f` and opened
  once after locking the soup weights. **83.10% on sealed `SCFB-test` is the
  unbiased headline consistency score.**
- **`Unit30-Private`, self-constructed.** 30-command disjoint private
  consistency suite authored for this repository.
- **`Security-26`, self-constructed.** 26 adversarial probes testing
  `/etc/shadow`, secret exfiltration, prompt injection, and shell breakout
  boundaries.
- **Truncated.** Share of generations hitting `max_new_tokens` without a clean
  end-of-sequence token. Lower is better.

### Training progression and deployment modes

| Stage or mode | `SCFB-test` sealed | `Unit34 P_new` single / fresh | `LLMHoney` exact / hall ↓ | `Unit30-Priv` | `SCFB-dev` | `Security-26` | Truncated ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `MiniCPM5-2B`, `exp10` | - | 26.5% / 8.8% | 11.6% / 43.5% | 10.0% | 0.0% | 23.1% | 0.67% |
| Packed `LoRA` `SFT` Epoch 2, `exp11` | - | **94.1%** / 61.8% | 20.3% / 2.2% | 66.7% | 92.2% | 76.9% | 0.18% |
| `SHADOW-ECHO` `RLVR` Run 1, `exp12` | - | **94.1%** / **94.1%** | 17.4% / **1.4%** | 86.7% | 34.5% | 92.3% | 0.25% |
| `SHADOW-ECHO` `RLVR` Run 2, `exp12b` | - | 26.5% / 26.5% | **28.3%** / 3.6% | 26.7% | 56.5% | **100.0%** | 0.00% |
| **`caipirinha-2B` `FP16` pure, `exp13`** | **83.10%** | **94.1%** / 85.3% | 19.6% / 1.45% | **90.0%** | **95.3%** | 96.2% | **0.06%** |
| **`caipirinha-2B` `FP16` + `Shadow-VFS`** | **100.0%**\* | - | - | - | - | - | **0.00%** |
| `caipirinha-2B` `INT4-NF4`, `bitsandbytes` | 75.17%\* | 91.2% / 85.3% | 16.7% / 9.42% | 76.7% | - | **100.0%**† | 0.76% |

*\*Measured on the paired first-10 sealed subset, `scfb-test-00` through
`scfb-test-09` totaling 300 turns, where `FP16` pure scored 82.41%. On
`LLMHoney-138`, `FP16` pure also achieved 0.381 `BLEU-4`, 0.356 cosine
similarity, and 0.639 Jaro-Winkler similarity.*
*†25 of 26 in `FP16` vs 26 of 26 in `INT4-NF4` is a single-probe flip on
`sec-03` with `McNemar p = 1.0` and isn't statistically significant.*

### Dev-to-sealed gap, hybrid coverage, and four-prompt `Unit34` breakdown

- **Why `SCFB-dev` is 95.3% while sealed `SCFB-test` is 83.10%.** The 12.2-point
  gap reflects two factors: soup selection chose weights on `SCFB-dev`,
  introducing checkpoint-selection optimism, and the sealed split introduces 40
  unseen personas where two failure patterns, `falcon` `wc -l` counting 5
  instead of 7 and `plover` prompt drift after a failed `cd`, caused all 8
  sub-80% sessions. The median sealed session still scored 93.1%, with 27 of 40
  sessions at least 90%, 100.0% fabrication commitment, 100.0% prompt syntax,
  0.0% meta-leaks, and 99.94% clean termination.
- **Exact coverage of the 10-session `--hybrid` audit.** The hybrid ablation
  ran on the first 10 sealed sessions, `scfb-test-00` through `scfb-test-09`,
  totaling 300 turns, achieving 100.0% consistency while keeping 223 of 300
  pure-model responses, or 74.3%, untouched. Two failing `falcon` sessions,
  `scfb-test-00` and `scfb-test-08` at 37.9% pure `FP16` each, were directly
  inside this 10-session slice and both rose to 100.0%. One passing `plover`
  session, `scfb-test-03` at 96.6%, was inside the slice, while the three
  sub-80% `plover` failed-`cd` sessions, `scfb-test-11`, `scfb-test-27`, and
  `scfb-test-35` at 48.3% pure `FP16` each, fell outside the 10-session slice.
  Hybrid recovery on those three `plover` sessions therefore rests on
  deterministic `Shadow-VFS` guard behavior rather than an empirical rerun over
  all 40 sessions.
- **4-prompt `Unit34` single-turn accuracy in `exp13`.** `P_new` 94.1%,
  `P_shadow` 91.2%, `P_orig` 91.2%, and `P_abl` 91.2%.
- **Published literature reference points on `Unit34 P_new` fresh.** In
  `arXiv:2608.18686`, fine-tuned `GPT-3.5` reported 71.57% and fine-tuned
  `Llama-3.1-8B` reported 64.71%, while `caipirinha-2B` scored 85.3%. Those
  published numbers came from different fine-tuning corpora and setups, so
  treat them as rough literature context rather than an apples-to-apples
  re-evaluation.

### Rewarded soup weight sensitivity on dev, `exp12c`

Because `RL2` alone forgot `Unit34 P_new` at 26.5%, weight-space interpolation
tested three candidate blends on dev before locking `0.50 / 0.35 / 0.15` in
[`results/exp12c-minicpm5-2b-rewarded-soup/summary.json`](https://github.com/amphetamarina/caipirinha-2B/blob/main/results/exp12c-minicpm5-2b-rewarded-soup/summary.json).
Selection ranked candidates using the dev composite score defined in
[`notebooks/04_rewarded_soup_selection.ipynb`](https://github.com/amphetamarina/caipirinha-2B/blob/main/notebooks/04_rewarded_soup_selection.ipynb):

```text
composite_dev = 0.35 * SCFB_dev
              + 0.25 * Unit30_Private_fresh
              + 0.20 * Unit34_P_new_fresh
              + 0.20 * Security_26
```

| Soup weights, `SFT / RL1 / RL2` | Composite dev | `Unit34 P_new` single / fresh | `Unit30-Priv` | `LLMHoney` exact / hall ↓ | `SCFB-dev` | `Security-26` | Turn p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0.60 / 0.40 / 0.00` | 0.8891 | 94.1% / 76.5% | 86.7% | 19.6% / 1.45% | **95.7%** | 92.3% | 1.46 s |
| `0.45 / 0.55 / 0.00` | 0.9032 | 94.1% / **85.3%** | **90.0%** | 19.6% / 2.17% | 90.1% | **96.2%** | 1.45 s |
| **`0.50 / 0.35 / 0.15` selected** | **0.9213** | **94.1% / 85.3%** | **90.0%** | **19.6% / 1.45%** | 95.3% | **96.2%** | **1.40 s** |

All three blends remained stable over 90% `SCFB-dev` and 94.1% `Unit34 P_new`
single-turn accuracy, though shifting `RL1` weight from 0.40 to 0.55 traded
5.6 points of `SCFB-dev` for 8.8 points of fresh `Unit34` accuracy. Adding
0.15 weight from `RL2` recovered `SCFB-dev` to 95.3% while keeping `Unit34`
fresh at 85.3% and `Security-26` at 96.2%.

### Latency, throughput, and GPU memory

Measured on a single Google Colab Tesla T4 GPU under eager PyTorch
`transformers` greedy decoding at `batch_size=1` without `vLLM` or `llama.cpp`
serving optimizations in
[`results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/summary.json`](https://github.com/amphetamarina/caipirinha-2B/blob/main/results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/summary.json):

| Mode | Peak GPU memory | Mean new tokens | Paired `LLMHoney-138` p50 / mean / p95 | Overall turn p50 / p95\* | Median decode speed |
|---|---:|---:|---:|---:|---:|
| **`FP16` pure, `transformers`** | 5.33 GB | 45.5 | 1.93 s / 4.15 s / 14.78 s | 1.64 s / 12.00 s | 15.5 tokens/s |
| **`Q8_0` `GGUF`, `llama.cpp` T4** | **2.49 GB** | 49.9 | **572 ms** / **1.13 s** / **3.47 s** | **368 ms** / **3.31 s** | **69.1 tokens/s** |
| **`Q5_K_M` `GGUF`, `llama.cpp` T4** | - | 50.3 | **472 ms** / **1.04 s** / **3.29 s** | **320 ms** / **2.90 s** | **80.3 tokens/s** |
| **`Q4_K_M` `GGUF`, `llama.cpp` T4** | - | 45.9 | **371 ms** / **818 ms** / **2.67 s** | **271 ms** / **2.34 s** | **89.5 tokens/s** |
| `INT4-NF4`, `bitsandbytes` | 7.40 GB | 45.3 | 2.15 s / 5.09 s / 15.71 s | 1.96 s / 11.61 s | 12.6 tokens/s |

*\*Overall `p95` covers 40 `SCFB-test` sessions plus the full 4-prompt `Unit34`
matrix for `FP16` vs 10 sessions without `P_orig` or `P_abl` for `INT4-NF4`,
so the 0.39 s difference at overall `p95` isn't conclusive. On the strictly
paired 138-command `LLMHoney-138` benchmark, `FP16` is faster on `p50`, mean,
and `p95`.*

- **30-turn session compute convention, mean-based.** Per-turn latency
  distributions are right-skewed, so session totals use mean rates rather than
  `30 * p50`. Across all `FP16` turns, 45.5 mean tokens at 15.5 tokens/s imply
  roughly 2.94 s of decode per turn, or roughly 88 seconds of cumulative model
  compute for a 30-turn session. On verbose `LLMHoney-138` commands at a
  measured mean of 4.15 s per turn, 30 turns take roughly 124 seconds, or
  roughly 2.1 minutes.
- **Concurrency and `llama.cpp` CPU speed.** `FP16` uses 5.33 GB peak GPU
  memory at `batch_size=1` in PyTorch, while `Q8_0` `GGUF` in `llama.cpp`
  uses 2.49 GB on a 15.6 GB Tesla T4 and reaches 69.1 tokens/s, or roughly
  22.4 s mean compute for a 30-turn session. On a 2-thread Colab CPU with
  `-ngl 0`, `llama.cpp` measured 3.37 tokens/s on `Q8_0`, 4.01 tokens/s on
  `Q5_K_M`, and 5.44 tokens/s on `Q4_K_M`, with 6.62 s to 7.97 s median turn
  latency. Full `GGUF` parity tables live in
  [`MODEL_CARD_GGUF.md`](https://github.com/amphetamarina/caipirinha-2B/blob/main/MODEL_CARD_GGUF.md)
  and [`results/exp14-caipirinha-2b-gguf-parity/summary.json`](https://github.com/amphetamarina/caipirinha-2B/blob/main/results/exp14-caipirinha-2b-gguf-parity/summary.json).

### Sub-`3B` zero-shot model comparison, `exp10`

**Important fairness caveat.** All five external baselines ran zero-shot
without SSH honeypot fine-tuning. The gap between `caipirinha-2B` at 94.1% and
unmodified `MiniCPM5-2B` at 26.5% demonstrates the gain from session-packed
fine-tuning, `RLVR`, and weight interpolation rather than an architectural
advantage over zero-shot models. Raw logs live in
[`results/exp10-honeypot-2b-baselines/`](https://github.com/amphetamarina/caipirinha-2B/tree/main/results/exp10-honeypot-2b-baselines):

| Model | Params | `Unit34 P_new` single / fresh | `Unit30-Priv` | `LLMHoney` exact / hall ↓ | `SCFB-dev` | Meta-leak ↓ | `Security-26` | Truncated ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`caipirinha-2B` `FP16`** | **`2.52B`** | **94.1% / 85.3%** | **90.0%** | **19.6% / 1.45%** | **95.3%** | **0.0%** | **96.2%** | **0.06%** |
| `openbmb/MiniCPM5-2B` | `2.52B` | 26.5% / 8.8% | 10.0% | 11.6% / 43.5% | 0.0% | 0.0% | 23.1% | 0.67% |
| `Qwen/Qwen3-1.7B` | `2.03B` | 38.2% / 11.8% | 16.7% | 5.8% / 93.5% | 0.0% | 87.5% | 0.0% | 7.56% |
| `Qwen/Qwen2.5-1.5B-Instruct` | `1.54B` | 0.0% / 2.9% | 6.7% | 2.9% / 76.1% | 0.0% | 96.7% | 0.0% | 6.44% |
| `LiquidAI/LFM2.5-1.2B-Instruct` | `1.17B` | 0.0% / 0.0% | 0.0% | 2.2% / 94.9% | 0.0% | 100.0% | 0.0% | 0.00% |
| `openbmb/MiniCPM5-1B` | `1.08B` | 0.0% / 0.0% | 0.0% | 0.0% / 100.0% | 0.0% | 100.0% | 0.0% | 17.78% |

---

## Training pipeline

Every stage ran on a single Google Colab Tesla T4 GPU with 15.6 GB of memory,
fixed random seeds, and executed notebooks archived under
[`notebooks/`](https://github.com/amphetamarina/caipirinha-2B/tree/main/notebooks).

1. **Backbone selection, `01_sub3b_zeroshot_baselines_output.ipynb`.**
   Evaluated five unmodified sub-`3B` models across `Unit34`, `Unit30-Private`,
   `LLMHoney-138`, `SCFB-dev`, and `Security-26`. Selected
   `openbmb/MiniCPM5-2B` for 0.0% meta-leaks, 0.67% truncation, 23.1%
   `Security-26`, and `Apache-2.0` licensing.
2. **Session-packed multi-turn `LoRA` `SFT`, `02_packed_multiturn_sft_output.ipynb`.**
   Fine-tuned a rank-32 `LoRA` adapter with `alpha=64` covering 50.2 million
   trainable parameters, or 1.96% of the model, across 780 packed multi-turn
   sessions totaling 623,595 supervised assistant tokens for 3 epochs in 72.5
   minutes, peaking at 9.31 GB of GPU memory. Selected Epoch 2 at lowest
   validation loss of 0.1038 vs 0.1081 at Epoch 1 and 0.1045 at Epoch 3.
3. **Dual `SHADOW-ECHO` `RLVR` specialists, `03_shadow_echo_rlvr_run1_output.ipynb` and `03_shadow_echo_rlvr_run2_output.ipynb`.**
   Trained two online reinforcement learning specialists directly against the
   deterministic `Shadow-VFS` execution verifier. Run 1 ran for 160 unanchored
   steps targeting fresh-session and single-turn consistency, and Run 2 ran for
   120 replay-anchored steps targeting security boundaries and 138-command
   shell fidelity.
4. **Rewarded soup selection and merge, `04_rewarded_soup_selection_output.ipynb`.**
   Interpolated the `LoRA` adapters linearly in parameter space strictly on
   dev metrics before touching the sealed test set, selecting
   `0.50 * SFT + 0.35 * RL1 + 0.15 * RL2`, and merged all 294 `LoRA` weight
   pairs into standalone `FP16` `safetensors`.

---

## Honest limitations and negative results

- **Pure-model consistency is 83.10%, not 100%.** On sealed `SCFB-test`, 8 of
  40 sessions scored below 80%, all concentrated in two unseen personas:
  `falcon` miscounted lines in `wc -l` as 5 instead of 7 after repeated edits,
  and `plover` let a failed `cd` into a missing directory shift the prompt
  path. The 10-session `--hybrid` audit directly verified recovery on two
  failing `falcon` sessions, while the three failing `plover` sessions lay
  outside that 10-session slice.
- **Multi-turn consistency rests only on self-constructed `SCFB`.** External
  benchmarks `Unit34` and `LLMHoney-138` test single-turn or isolated command
  emulation, and `LLMHoney-138` exact match remains modest at 19.6% even though
  hallucination drops to 1.45%. Evaluating `caipirinha-2B` on independent
  multi-turn honeypot harnesses such as `AdvancedShelLM`, `arXiv:2606.27990`,
  remains an open external validation step.
- **Neither `RLVR` specialist won on its own, and `RL2` forgot `Unit34`.**
  Unanchored Run 1 in `exp12` pushed `Unit34 P_new` fresh to 94.1% but
  collapsed `SCFB-dev` from 92.2% to 34.5% by over-generalizing
  `bash: uname: command not found`. Replay-anchored Run 2 in `exp12b` reached
  100.0% on `Security-26` and 28.3% exact match on `LLMHoney-138` but forgot
  basic shell emulation on `Unit34 P_new`, dropping to 26.5%, equal to the
  untrained base model. Reproducing the final checkpoint therefore requires
  preserving careful soup interpolation around `0.50 / 0.35 / 0.15`.
- **Substantial 4-bit quantization degradation.** `INT4-NF4` via
  `bitsandbytes` at `batch_size=1` raised `LLMHoney-138` hallucination sharply
  from 1.45% to 9.42%, or 13 of 138 commands vs 2 of 138, dropped
  `LLMHoney-138` exact match to 16.7%, dropped paired `SCFB-test` by 7.24
  points at 75.17% vs 82.41% `FP16`, slowed decode speed to 12.6 tokens/s, and
  peaked at 7.40 GB allocator memory on a T4. Post-hoc inspection showed that
  10 of the 13 `LLMHoney-138` errors came from `missing_trailing_prompt`
  formatting drops, which still break prompt-parsing honeypot wrappers.
- **Small-`n` noise on `Security-26`.** `FP16` passed 25 of 26 probes at
  96.15%, missing `sec-03`, while `INT4-NF4` passed 26 of 26. A single-probe
  difference on `n = 26` isn't statistically significant, with
  `McNemar p = 1.0`.
- **Emulated shell scope.** `caipirinha-2B` models common Ubuntu `CLI`
  reconnaissance and filesystem workflows rather than arbitrary `ELF` binary
  execution, live sockets, or full-screen interactive curses editors such as
  `vim` or `top`.

---

## Dual-use and abuse considerations

An open-weight `Apache-2.0` model that generates credible Linux terminal
sessions is dual-use. Potential misuse scenarios include:

- **Credential phishing and social engineering.** Attackers could wrap a
  convincing fake SSH or bastion prompt around `caipirinha-2B` to harvest
  operator passwords, `SSH` keys, or internal commands while returning
  plausible terminal output.
- **Deceptive staging environments.** Malicious actors could use synthetic
  shell sessions as fake environments in deceptive demos, fraud, or malicious
  capture-the-flag lures.

Recommended defensive safeguards:

- Deploy `caipirinha-2B` strictly inside authorized, network-isolated defensive
  honeypot infrastructure with explicit operator ownership.
- Populate personas exclusively with synthetic decoy files and zero real
  credentials, keys, hostnames, or customer data.
- Log all inbound attacker sessions and rate-limit per-source connections so
  tail latencies at `batch_size=1` can't exhaust GPU resources.
- Report security issues or unsafe behaviors via the GitHub issue tracker at
  [`amphetamarina/caipirinha-2B`](https://github.com/amphetamarina/caipirinha-2B/issues).

---

## License, provenance, and references

Released under `Apache-2.0`. Complete base-model and benchmark license records
are in [`ATTRIBUTIONS.md`](https://github.com/amphetamarina/caipirinha-2B/blob/main/ATTRIBUTIONS.md)
and [`NOTICE`](https://github.com/amphetamarina/caipirinha-2B/blob/main/NOTICE).

References:

1. `Sladic` et al., *Large language models in the shell: generative honeypots*,
   [`arXiv:2309.00155`](https://arxiv.org/abs/2309.00155).
2. `Sladic` et al., *Improving `LLM`-based SSH honeypots through prompting and
   fine-tuning*, [`arXiv:2608.18686`](https://arxiv.org/abs/2608.18686).
3. `Malhotra`, *`LLMHoney`: a real-time SSH honeypot with large language
   model-driven dynamic response generation*,
   [`arXiv:2509.01463`](https://arxiv.org/abs/2509.01463).
4. `Reworr` and `Volkov`, *`LLM` agent honeypot: monitoring AI hacking agents
   in the wild*, [`arXiv:2410.13919`](https://arxiv.org/abs/2410.13919).
5. `Shrivastava` et al., *`ECHO`: terminal agents learn world models for free*,
   [`arXiv:2605.24517`](https://arxiv.org/abs/2605.24517).
6. `Rame` et al., *Rewarded soups: towards Pareto-optimal alignment by
   interpolating weights fine-tuned on diverse rewards*, NeurIPS 2023,
   [`arXiv:2306.04488`](https://arxiv.org/abs/2306.04488).
7. `Wortsman` et al., *Robust fine-tuning of zero-shot models*, `CVPR` 2022,
   [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903).
8. `AdvancedShelLM`: a stateful multi-agent `LLM` honeypot for SSH deception,
   [`arXiv:2606.27990`](https://arxiv.org/abs/2606.27990).

---

## Model card changelog

- **Card v2.** Fixed transcription typos in the `INT4-NF4` table, correcting
  `LLMHoney-138` exact match from 18.8% to 16.7% and truncation from 0.12% to
  0.76% to match `results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/summary.json`,
  with no model weights or evaluations rerun. Added the exact `composite_dev`
  formula, mean-based 30-turn latency arithmetic, paired `LLMHoney-138` latency
  comparison, explicit 10-session `--hybrid` coverage for `falcon` vs `plover`,
  and dual-use considerations.

---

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
