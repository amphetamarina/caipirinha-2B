# License and attribution audit

This document records the provenance and license of every base model, dataset,
and evaluation benchmark used to build and evaluate `caipirinha-2B`.

## Base model weights

| Component | Source | License | Usage |
|---|---|---|---|
| `openbmb/MiniCPM5-2B` | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B) | `Apache-2.0` | Base model for fine-tuning and merged `FP16` weights |

## External evaluation benchmarks

Zero rows from these external benchmarks entered the training split. Every
external suite served strictly for evaluation.

| Benchmark | Source | Reference | Usage |
|---|---|---|---|
| `Unit34` | [stratosphereips/shelLM](https://github.com/stratosphereips/shelLM) | `arXiv:2608.18686` | 34-command shell emulation benchmark across four prompt templates |
| `LLMHoney-138` | `honeypot/eval_llmhoney.py` implementation of `LLMHoney` | `arXiv:2509.01463` | 138-command Linux shell evaluation benchmark across file, system, network, and security categories |

## Synthetic training and sealed evaluation data

| Dataset | Location | License | Notes |
|---|---|---|---|
| `Shadow-VFS` multi-turn sessions | `data_scfb/scfb_train.jsonl`, `data_scfb/scfb_dev.jsonl`, `data_scfb/scfb_test.jsonl` | `Apache-2.0` | Deterministic synthetic Linux shell sessions generated locally by `shadowvfs` with disjoint persona seeds across splits |
| `Unit30-Private` and `Security-26` | `data_honeypot/` | `Apache-2.0` | Disjoint private consistency suite and 26-item honeypot security probe suite authored for this repository |

## Software dependencies

- `shadowvfs` and `honeypot`: authored for this project under `Apache-2.0`.
- Training and evaluation notebooks depend on standard open source Python
  packages: `PyTorch`, `transformers`, `peft`, `safetensors`, `bitsandbytes`,
  and `huggingface_hub`.

## Key research references

1. `Sladic` et al., *Large language models in the shell: generative honeypots*,
   [`arXiv:2309.00155`](https://arxiv.org/abs/2309.00155)
2. `Sladic` et al., *Improving `LLM`-based SSH honeypots through prompting and
   fine-tuning*, [`arXiv:2608.18686`](https://arxiv.org/abs/2608.18686)
3. `Malhotra`, *`LLMHoney`: a real-time SSH honeypot with large language
   model-driven dynamic response generation*,
   [`arXiv:2509.01463`](https://arxiv.org/abs/2509.01463)
4. `Reworr` and `Volkov`, *`LLM` agent honeypot: monitoring AI hacking agents
   in the wild*, [`arXiv:2410.13919`](https://arxiv.org/abs/2410.13919)
5. `Shrivastava` et al., *`ECHO`: terminal agents learn world models for free*,
   [`arXiv:2605.24517`](https://arxiv.org/abs/2605.24517)
6. `Rame` et al., *Rewarded soups: towards Pareto-optimal alignment by
   interpolating weights fine-tuned on diverse rewards*, NeurIPS 2023,
   [`arXiv:2306.04488`](https://arxiv.org/abs/2306.04488)
7. `Wortsman` et al., *Robust fine-tuning of zero-shot models*, `CVPR` 2022,
   [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903)
