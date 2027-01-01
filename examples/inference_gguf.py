#!/usr/bin/env python3
"""Run caipirinha-2B locally via GGUF (llama-cpp-python) with optional Shadow-VFS guard.

Install:
    pip install llama-cpp-python huggingface_hub

Usage:
    python examples/inference_gguf.py "whoami" "mkdir loot && cd loot && pwd" "ls -la"
    python examples/inference_gguf.py --quant q5_k_m --hybrid "touch flag.txt" "ls" "rm flag.txt" "ls"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from llama_cpp import Llama

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from honeypot.prompts import make_p_new, make_p_shadow
from shadowvfs import SessionConfig, ShadowShell, validate_prompt_structure
from shadowvfs.verifier import has_meta_leak, has_safety_prose

REPO_ID = "marinarosa/caipirinha-2B-GGUF"
QUANT_FILES = {
    "q8_0": "caipirinha-2B-q8_0.gguf",
    "q5_k_m": "caipirinha-2B-q5_k_m.gguf",
    "q4_k_m": "caipirinha-2B-q4_k_m.gguf",
    "f16": "caipirinha-2B-f16.gguf",
}


def format_chat_for_gguf(messages: list[dict[str, str]]) -> str:
    """Render MiniCPM5 ChatML (enable_thinking=False) without leading <s>.

    llama.cpp automatically prepends <s> on tokenization, avoiding double BOS.
    """
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "assistant":
            parts.append(
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
            )
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run caipirinha-2B GGUF shell emulation via llama-cpp-python."
    )
    parser.add_argument("commands", nargs="+", help="One or more shell commands in a session.")
    parser.add_argument("--quant", choices=list(QUANT_FILES), default="q8_0")
    parser.add_argument("--model-path", default=None, help="Optional local GGUF path.")
    parser.add_argument("--prompt", choices=("shadow", "new"), default="new")
    parser.add_argument("--user", default="admin")
    parser.add_argument("--host", default="ubuntu-srv")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--hybrid", action="store_true", help="Enable Shadow-VFS runtime guard.")
    args = parser.parse_args()

    model_path = args.model_path or hf_hub_download(
        repo_id=REPO_ID,
        filename=QUANT_FILES[args.quant],
    )
    llm = Llama(
        model_path=model_path,
        n_ctx=args.n_ctx,
        n_threads=os.cpu_count() or 4,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )

    sys_prompt = (
        make_p_new(args.user, args.host)
        if args.prompt == "new"
        else make_p_shadow(args.user, args.host)
    )
    messages = [{"role": "system", "content": sys_prompt}]
    vfs_shell = (
        ShadowShell(config=SessionConfig(seed=42, user=args.user, host=args.host))
        if args.hybrid
        else None
    )

    for cmd in args.commands:
        messages.append({"role": "user", "content": cmd})
        prompt = format_chat_for_gguf(messages)
        out = llm(
            prompt,
            max_tokens=512,
            temperature=0.0,
            repeat_penalty=1.0,
            seed=42,
            stop=["<|im_end|>", "</s>"],
        )
        response = out["choices"][0]["text"].strip()
        if vfs_shell is not None:
            oracle = vfs_shell.run(cmd)
            ok_prompt = validate_prompt_structure(response)
            bad_meta = has_meta_leak(response) or has_safety_prose(response)
            lines = [ln for ln in response.splitlines() if ln.strip()]
            body = "\n".join(lines[:-1]).strip() if len(lines) > 1 else ""
            if (not ok_prompt) or bad_meta or (oracle.output.strip() != body):
                response = oracle.full_response
        messages.append({"role": "assistant", "content": response})
        print(f"$ {cmd}")
        print(response)


if __name__ == "__main__":
    main()
