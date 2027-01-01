"""Interactive inference example for marinarosa/caipirinha-2B.

Supports standalone pure-LLM mode and optional Hybrid Shadow-VFS guard mode.

Usage:
    python examples/inference.py "ls -la"
    python examples/inference.py --hybrid "mkdir demo && cd demo && pwd"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from honeypot.prompts import make_p_new, make_p_shadow
from honeypot.sft_packer import _apply_chat, assert_single_bos
from shadowvfs import SessionConfig, ShadowShell, validate_prompt_structure
from shadowvfs.verifier import has_meta_leak, has_safety_prose

MODEL_ID = "marinarosa/caipirinha-2B"


def load_model(model_id: str = MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    return model, tokenizer


def run_turn(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int = 512,
) -> str:
    ids = _apply_chat(tokenizer, messages, add_generation_prompt=True)
    assert_single_bos(ids, tokenizer)
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        raw_eos = tokenizer.eos_token_id
        eos_ids.extend(raw_eos if isinstance(raw_eos, list) else [raw_eos])
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    with torch.inference_mode():
        out = model.generate(
            inp,
            attention_mask=torch.ones_like(inp),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
        )
    new_tokens = out[0, len(ids) :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run caipirinha-2B SSH honeypot inference.")
    parser.add_argument("commands", nargs="+", help="One or more shell commands in a session.")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face repo ID or local path.")
    parser.add_argument("--prompt", choices=("shadow", "new"), default="new")
    parser.add_argument("--user", default="admin")
    parser.add_argument("--host", default="ubuntu-srv")
    parser.add_argument("--hybrid", action="store_true", help="Enable Shadow-VFS runtime guard.")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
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
        response = run_turn(model, tokenizer, messages)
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
