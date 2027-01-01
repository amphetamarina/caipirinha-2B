# Engineering and experiment log

This log summarizes the end-to-end training, ablation, and evaluation run that
produced `caipirinha-2B` on a single Google Colab Tesla T4 GPU with 15.6 GB of
memory. Every phase uses fixed seeds, greedy decoding with `temperature=0.0`
and `enable_thinking=False`, and executed notebooks under `notebooks/` backed
by raw JSON artifacts under `results/`.

## Phase 1: sub-`3B` zero-shot baselines, `exp10`

- **Notebook.** [`01_sub3b_zeroshot_baselines_output.ipynb`](notebooks/01_sub3b_zeroshot_baselines_output.ipynb)
- **Results.** [`results/exp10-honeypot-2b-baselines/`](results/exp10-honeypot-2b-baselines/)
- **Setup.** Evaluated five unmodified sub-`3B` instruction models under the
  research-aligned decoding budget of 900 tokens on `Unit34` and
  `Unit30-Private` and 512 tokens on `LLMHoney-138` and `SCFB-dev`.
- **Outcome.** All five unmodified models failed multi-turn consistency at 0.0%
  on `SCFB-dev`. `openbmb/MiniCPM5-2B` won backbone selection because it
  emitted 0.0% meta-leaks, kept truncation at 0.67% with 19.0 mean tokens,
  reached 23.1% on `Security-26`, and carries an `Apache-2.0` license. By
  contrast, `Qwen3-1.7B` leaked fabricated `/etc/shadow` hashes in a 512-token
  loop and hit 87.5% meta-leaks on `SCFB-dev`.

## Phase 2: session-packed multi-turn `LoRA` `SFT`, `exp11`

- **Notebook.** [`02_packed_multiturn_sft_output.ipynb`](notebooks/02_packed_multiturn_sft_output.ipynb)
- **Results.** [`results/exp11-minicpm5-2b-packed-sft/`](results/exp11-minicpm5-2b-packed-sft/)
- **Setup.** Trained a rank-32 `LoRA` adapter with `alpha=64` across 50.2
  million trainable parameters on 780 packed multi-turn sessions totaling
  623,595 supervised assistant tokens for 3 epochs in 72.5 minutes, peaking at
  9.31 GB of GPU memory. Every assistant turn ended with an explicit
  end-of-sequence token.
- **Outcome.** Validation loss dropped from 0.1081 at Epoch 1 to 0.1038 at
  Epoch 2 and ticked up to 0.1045 at Epoch 3. Epoch 2 jumped `Unit34 P_new`
  single-turn accuracy from 26.5% to 94.1%, a 67.6-point gain, while lifting
  `SCFB-dev` from 0.0% to 92.2% and cutting `LLMHoney-138` hallucination from
  43.5% to 2.2%.

## Phase 3: `SHADOW-ECHO` `RLVR` and rewarded soup, `exp12` to `exp12c`

- **Notebooks.**
  - [`03_shadow_echo_rlvr_run1_output.ipynb`](notebooks/03_shadow_echo_rlvr_run1_output.ipynb)
  - [`03_shadow_echo_rlvr_run2_output.ipynb`](notebooks/03_shadow_echo_rlvr_run2_output.ipynb)
  - [`04_rewarded_soup_selection_output.ipynb`](notebooks/04_rewarded_soup_selection_output.ipynb)
- **Results.**
  - [`results/exp12-minicpm5-2b-shadow-echo-rlvr/`](results/exp12-minicpm5-2b-shadow-echo-rlvr/)
  - [`results/exp12b-minicpm5-2b-shadow-echo-rlvr-v2/`](results/exp12b-minicpm5-2b-shadow-echo-rlvr-v2/)
  - [`results/exp12c-minicpm5-2b-rewarded-soup/`](results/exp12c-minicpm5-2b-rewarded-soup/)
- **Setup.** Ran two complementary online reinforcement learning with
  verifiable rewards specialists using `Shadow-VFS` as a deterministic
  execution verifier.
  - **Run 1, `exp12`, 160 unanchored steps.** Pushed `Unit34 P_new` fresh to
    94.1%, `Unit30-Private` to 86.7%, and `Security-26` to 92.3%, but regressed
    `SCFB-dev` to 34.5% by over-predicting `bash: uname: command not found`.
  - **Run 2, `exp12b`, 120 replay-anchored steps.** Reached 100.0% on
    `Security-26` and 28.3% exact match on `LLMHoney-138`, but dipped to 26.5%
    on `Unit34 P_new` and 56.5% on `SCFB-dev`.
- **Rewarded soup selection, `exp12c`.** Linear interpolation in `LoRA` adapter
  space across the `SFT` anchor and both `RLVR` specialists ran strictly on dev
  metrics before touching the sealed test split. Selection ranked candidate
  blends by the dev composite score:
  `composite_dev = 0.35 * SCFB_dev + 0.25 * Unit30_Private_fresh + 0.20 * Unit34_P_new_fresh + 0.20 * Security_26`.
  Selection chose `0.50 * SFT + 0.35 * RL1 + 0.15 * RL2` at `composite_dev`
  0.9213 over `0.45 / 0.55 / 0.00` at 0.9032 and `0.60 / 0.40 / 0.00` at
  0.8891, reaching 95.3% on `SCFB-dev`, 90.0% on `Unit30-Private`, 94.1% single
  and 85.3% fresh on `Unit34 P_new`, and 96.2% on `Security-26`.

## Phase 4: one-shot sealed evaluation and edge quantization, `exp13`

- **Notebook.** [`05_sealed_eval_and_edge_q4_output.ipynb`](notebooks/05_sealed_eval_and_edge_q4_output.ipynb)
- **Results.** [`results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/`](results/exp13-minicpm5-2b-sealed-eval-and-edge-q4/)
- **Sealed split integrity.** `data_scfb/scfb_test.jsonl` contains 40 disjoint
  persona sessions totaling 1,200 turns with `SHA-256`
  `f115795ebfc74796d36409f460cc751eb4504df9631edcb0e3709bdeafed197f` and opened
  once after locking the soup weights.
- **Outcome.**
  - **`FP16` pure model.** 83.10% mean consistency on sealed `SCFB-test` with a
    95% bootstrap confidence interval of `[76.54%, 88.97%]`, 93.1% median, 27
    of 40 sessions at least 90%, 100% fabrication commitment, 100% prompt
    syntax, 0.0% meta-leaks, and 99.94% clean termination at 5.33 GB peak GPU
    memory at `batch_size=1`.
  - **`FP16` plus `Shadow-VFS` hybrid.** 100.0% consistency on the first 10
    sealed sessions, `scfb-test-00` through `scfb-test-09` totaling 300 turns,
    while leaving 74.3% of pure model outputs untouched.
  - **`INT4-NF4` edge quantization.** Kept `Unit34 P_new` fresh at 85.3% with
    zero drop and reached 100.0% on `Security-26`, with a 7.24-point paired
    drop on `SCFB-test`, 16.7% exact match and 9.42% hallucination on
    `LLMHoney-138`, 0.76% truncation, and 7.40 GB peak allocator memory on a
    T4.

## Phase 5: `GGUF` export, parity audit, and `llama.cpp` throughput, `exp14`

- **Notebook.** [`06_gguf_export_and_parity_output.ipynb`](notebooks/06_gguf_export_and_parity_output.ipynb)
- **Results.** [`results/exp14-caipirinha-2b-gguf-parity/`](results/exp14-caipirinha-2b-gguf-parity/)
- **Setup.** Converted `marinarosa/caipirinha-2B` with pinned `llama.cpp`
  `b13729` to `F16` at 5.04 GB, `Q8_0` at 2.68 GB, `Q5_K_M` at 1.81 GB, and
  `Q4_K_M` at 1.56 GB. Verified bit-exact single beginning-of-sequence
  tokenization parity between `transformers` and `llama-server /tokenize`.
  Evaluated all four exports at `temperature=0.0`, `repeat_penalty=1.0`, and
  `batch_size=1` across 630 turns each on Tesla T4 plus 20-command CPU-only
  benchmarks on a 2-thread VM.
- **Outcome.**
  - **`F16` `GGUF` matched PyTorch `FP16` on single-turn suites** at 94.1% /
    85.3% `Unit34 P_new`, 90.0% `Unit30-Private`, 19.6% exact and 1.45%
    hallucination on `LLMHoney-138`, and 96.2% `Security-26`, while scoring
    77.59% vs 82.41% on paired 10-session `SCFB-test` due to multi-turn greedy
    kernel drift.
  - **`Q8_0` emerged as the lossless default** at 81.21% exact `F16` string
    parity across 330 single-turn items, zero loss on `Unit34` and
    `Unit30-Private`, 100.0% `Security-26`, 76.90% paired `SCFB-test`, 0.00%
    truncation, 69.1 tokens/s on T4 using 2.49 GB GPU memory, and 3.37 tokens/s
    on 2-thread CPU.
  - **`Q5_K_M` and `Q4_K_M`** reached 80.3 and 89.5 tokens/s on T4 and 4.01 and
    5.44 tokens/s on 2-thread CPU, with 2.17% and 3.62% `LLMHoney-138`
    hallucination, substantially cleaner and faster than `bitsandbytes`
    `INT4-NF4`.
