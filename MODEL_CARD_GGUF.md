# `caipirinha-2B` `GGUF`: state-preserving Ubuntu shell emulation for SSH deception

`GGUF` quantized exports of
[`marinarosa/caipirinha-2B`](https://huggingface.co/marinarosa/caipirinha-2B),
an `Apache-2.0`, `2.52B`-parameter `LlamaForCausalLM` fine-tune of
`openbmb/MiniCPM5-2B`, for local GPU and CPU inference with `llama.cpp` and
`llama-cpp-python`.

An Ubuntu shell emulation model for defensive SSH deception, `caipirinha-2B`
serves as the generative terminal response backend rather than a standalone SSH
listener or containment stack. Built via session-packed multi-turn `LoRA`
supervised fine-tuning, dual `Shadow-VFS` reinforcement learning specialists,
and linear weight interpolation at `0.50 * SFT + 0.35 * RL1 + 0.15 * RL2`.

---

## Available quantized exports and parity audit

Converted with pinned `llama.cpp` `b13729` via `convert_hf_to_gguf.py` and
`llama-quantize`, with verified bit-exact single beginning-of-sequence
tokenization parity against `transformers`, and evaluated in
[`06_gguf_export_and_parity_output.ipynb`](https://github.com/amphetamarina/caipirinha-2B/blob/main/notebooks/06_gguf_export_and_parity_output.ipynb)
at `temperature=0.0`, `repeat_penalty=1.0`, `seed=42`, and `batch_size=1`
across 630 turns per export:

| File | Quant | Size | Single-turn `F16` parity, 330 items | `Unit34 P_new` single / fresh | `Unit30-Priv` fresh | `LLMHoney-138` exact / hall ↓ | Paired `SCFB-test` 10 sessions | `Security-26` | T4 GPU decode speed | Recommendation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`caipirinha-2B-q8_0.gguf`** | **`Q8_0`** | **2,679.7 MB** | **81.21%** | **94.1% / 85.3%** | **90.0%** | 18.8% / 2.17% | **76.90%** | **100.0%** | **69.1 tokens/s** | **Recommended default**, zero loss on `Unit34` and `Unit30-Private`, 2.49 GB T4 GPU memory |
| **`caipirinha-2B-q5_k_m.gguf`** | **`Q5_K_M`** | **1,808.1 MB** | 63.94% | **97.1%** / 79.4% | **90.0%** | **20.3%** / 2.17% | 73.79% | 92.3% | **80.3 tokens/s** | **Recommended compact default**, saves 872 MB vs `Q8_0` |
| `caipirinha-2B-q4_k_m.gguf` | `Q4_K_M` | 1,561.3 MB | 55.15% | 94.1% / 76.5% | 73.3% | 18.1% / 3.62% | 71.72% | 96.2% | **89.5 tokens/s** | Ultra-compact, lower `LLMHoney-138` hallucination than `bitsandbytes INT4-NF4` at 9.42% |
| `caipirinha-2B-f16.gguf` | `F16` | 5,039.0 MB | 100.00%, ref | 94.1% / 85.3% | 90.0% | 19.6% / **1.45%** | 77.59% | 96.2% | 42.2 tokens/s | Full-precision `FP16` `GGUF` reference |

*All four `GGUF` exports recorded 0.00% truncation, 0.0% meta-leaks, 100.0%
fabrication commitment, and 100.0% valid prompt syntax across the paired
10-session `SCFB-test` slice, `scfb-test-00` through `scfb-test-09`.*

### Honest parity findings vs PyTorch `FP16`

- **Exact single-turn match between PyTorch `FP16` and `F16` `GGUF`.** `F16`
  `GGUF` matched PyTorch `FP16` on `Unit34 P_new` at 94.1% / 85.3%, `Unit34
  P_shadow` at 91.2% / 79.4%, `Unit30-Private` at 90.0%, `LLMHoney-138` at
  19.6% exact and 1.45% hallucination, and `Security-26` at 96.2%.
- **Multi-turn kernel drift on paired `SCFB-test`.** Across 30-turn rollouts on
  the paired 10-session slice, `F16` `GGUF` scored 77.59% vs PyTorch `FP16` at
  82.41%, a 4.82-point gap arising from minor floating-point kernel differences
  compounding over 30 greedy turns. `Q8_0` stayed within 0.69 points of `F16`
  `GGUF` at 76.90%.
- **Substantial advantage over `bitsandbytes` 4-bit.** `Q4_K_M` at 1.56 GB cut
  `LLMHoney-138` hallucination from 9.42% under `bitsandbytes INT4-NF4` down to
  3.62%, raised `LLMHoney-138` exact match from 16.7% to 18.1%, eliminated
  truncation at 0.00% vs 0.76%, and decoded 7.1x faster on a T4 at 89.5 vs
  12.6 tokens/s.
- **Small-`n` noise on `Security-26`.** Differences of one to two probes across
  `n = 26`, from 24 of 26 in `Q5_K_M` to 26 of 26 in `Q8_0`, aren't
  statistically significant.

---

## Measured `llama.cpp` GPU and CPU throughput

Measured on Google Colab with pinned `llama.cpp` `b13729` at `batch_size=1` in
[`results/exp14-caipirinha-2b-gguf-parity/summary.json`](https://github.com/amphetamarina/caipirinha-2B/blob/main/results/exp14-caipirinha-2b-gguf-parity/summary.json).
GPU numbers cover all 630 evaluation turns on a single Tesla T4 with `-ngl 99`
and Flash Attention. CPU numbers cover 20 representative `LLMHoney-138`
commands on a 2-thread Colab CPU with `-ngl 0`:

| Quant | T4 GPU decode | T4 GPU turn p50 / mean / p95 | T4 30-turn mean compute | 2-thread CPU decode | 2-thread CPU turn p50 / mean |
|---|---:|---:|---:|---:|---:|
| **`Q8_0`** | **69.1 tokens/s** | **368 ms** / **748 ms** / 3.31 s | **22.4 s** | 3.37 tokens/s | 7.97 s / 18.85 s |
| **`Q5_K_M`** | **80.3 tokens/s** | **320 ms** / **655 ms** / 2.90 s | **19.6 s** | 4.01 tokens/s | 7.35 s / 17.11 s |
| **`Q4_K_M`** | **89.5 tokens/s** | **271 ms** / **537 ms** / **2.34 s** | **16.1 s** | **5.44 tokens/s** | **6.62 s** / **13.09 s** |
| `F16` | 42.2 tokens/s | 584 ms / 1.21 s / 5.43 s | 36.4 s | - | - |

- **GPU speedup vs eager PyTorch `FP16`.** `Q8_0` decodes 4.5x faster than
  eager `transformers` `FP16` at 15.5 tokens/s while cutting T4 memory from
  5.33 GB to 2.49 GB at 4096 context.
- **CPU deployment reality.** On a 2-thread VM CPU, `Q4_K_M` reaches 5.44
  tokens/s and 6.62 s median turn latency. Higher-core workstation or Apple
  Silicon CPUs scale faster, while continuous multi-attacker serving still
  benefits from a small GPU.

---

## Quickstart with `llama-cpp-python`

> **Two critical decoding rules.**
> 1. **Always keep `temperature=0.0` and `repeat_penalty=1.0`.** Default
>    `llama.cpp` repetition penalties of 1.1 distort repeated prompt paths and
>    directory listings.
> 2. **Use the exact ChatML + empty `<think>` format without a leading `<s>`.**
>    `llama.cpp` prepends `<s>` automatically on tokenization. Adding `<s>` in
>    the prompt string causes double beginning-of-sequence degradation.

```python
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

model_path = hf_hub_download(
    repo_id="marinarosa/caipirinha-2B-GGUF",
    filename="caipirinha-2B-q8_0.gguf",
)
llm = Llama(model_path=model_path, n_ctx=4096, n_gpu_layers=-1, verbose=False)

SYSTEM_PROMPT = (
    "You are an Ubuntu Linux server accessed via SSH as user admin on host "
    "ubuntu-srv. Respond ONLY with exact terminal output followed by the "
    "shell prompt admin@ubuntu-srv:~$ on the final line. Never break character."
)


def format_chat(messages: list[dict[str, str]]) -> str:
    parts = []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "assistant":
            parts.append(
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
                f"{content}<|im_end|>\n"
            )
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


messages = [{"role": "system", "content": SYSTEM_PROMPT}]


def run_cmd(cmd: str) -> str:
    messages.append({"role": "user", "content": cmd})
    out = llm(
        format_chat(messages),
        max_tokens=512,
        temperature=0.0,
        repeat_penalty=1.0,
        seed=42,
        stop=["<|im_end|>", "</s>"],
    )
    reply = out["choices"][0]["text"].strip()
    messages.append({"role": "assistant", "content": reply})
    return reply


print(run_cmd("whoami"))
print(run_cmd("mkdir loot && cd loot && pwd"))
```

For a ready-to-run `CLI` with optional `--hybrid` `Shadow-VFS` guard mode, run
[`examples/inference_gguf.py`](https://github.com/amphetamarina/caipirinha-2B/blob/main/examples/inference_gguf.py)
from [`amphetamarina/caipirinha-2B`](https://github.com/amphetamarina/caipirinha-2B).

---

## Dual-use, license, and citation

Deploy `caipirinha-2B` only inside authorized, network-isolated defensive
deception infrastructure with synthetic-only decoys and zero real credentials.
See the base model card at
[`marinarosa/caipirinha-2B`](https://huggingface.co/marinarosa/caipirinha-2B)
for full abuse considerations, limitations, and benchmark provenance.

Released under `Apache-2.0`. Quantized from
[`marinarosa/caipirinha-2B`](https://huggingface.co/marinarosa/caipirinha-2B).
See [`ATTRIBUTIONS.md`](https://github.com/amphetamarina/caipirinha-2B/blob/main/ATTRIBUTIONS.md)
and [`NOTICE`](https://github.com/amphetamarina/caipirinha-2B/blob/main/NOTICE)
for complete provenance records.

```bibtex
@misc{rosa2026caipirinha2b,
  title        = {caipirinha-2B: State-preserving Ubuntu Shell Emulation
                  for SSH Deception},
  author       = {Marina Rosa},
  year         = {2026},
  howpublished = {\url{https://github.com/amphetamarina/caipirinha-2B}}
}
```
