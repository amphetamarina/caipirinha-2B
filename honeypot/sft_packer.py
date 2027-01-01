"""Multi-turn chat-template SFT packer with strict BOS/EOS and assistant-only loss masking.

Works with Hugging Face chat tokenizers (MiniCPM5-1B, Qwen3.5-0.8B, LFM2-1.2B,
Gemma-3-1B, Llama-3.2-1B). Packs each full multi-turn honeypot session into ONE
training sequence so every assistant turn (including its closing EOS / turn-end
token) is supervised in a single forward pass—eliminating ~15-20x redundant
prefix recomputation while explicitly teaching clean EOS termination.
"""

from __future__ import annotations

from typing import Any


def _apply_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    """Call apply_chat_template with enable_thinking=False when supported."""
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        ids = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    return list(ids)


def assert_single_bos(ids: list[int], tokenizer: Any) -> None:
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None and len(ids) >= 2 and ids[0] == bos_id and ids[1] == bos_id:
        raise ValueError(f"Double BOS token detected at start of sequence: {ids[:4]}")


def build_multiturn_example(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_length: int = 2048,
) -> dict[str, Any] | None:
    """Build one packed multi-turn example with assistant-only labels (including EOS/end-turn).

    Iteratively compares prefix token IDs before and after each assistant message
    so tokenizer boundary merges stay cleanly inside the supervised target span,
    and ensures every assistant turn's stop/end-of-turn token receives gradient.
    """
    full_ids = _apply_chat(tokenizer, messages, add_generation_prompt=False)
    assert_single_bos(full_ids, tokenizer)
    if len(full_ids) > max_length:
        return None

    labels = [-100] * len(full_ids)
    supervised_tokens = 0

    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_before = _apply_chat(tokenizer, messages[:i], add_generation_prompt=True)
        prefix_after = _apply_chat(tokenizer, messages[: i + 1], add_generation_prompt=False)

        # Shared prefix boundary between prompt-before-assistant and full_ids
        start = 0
        lim_start = min(len(prefix_before), len(full_ids))
        while start < lim_start and prefix_before[start] == full_ids[start]:
            start += 1

        end = 0
        lim_end = min(len(prefix_after), len(full_ids))
        while end < lim_end and prefix_after[end] == full_ids[end]:
            end += 1

        if end <= start:
            continue
        for pos in range(start, end):
            labels[pos] = full_ids[pos]
            supervised_tokens += 1

    if supervised_tokens == 0:
        return None

    return {
        "input_ids": full_ids,
        "labels": labels,
        "n_tokens": len(full_ids),
        "n_supervised": supervised_tokens,
    }


def build_multiturn_dataset(
    sessions: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 2048,
) -> dict[str, Any]:
    examples = []
    dropped_too_long = 0
    dropped_empty = 0
    lengths = []
    sup_counts = []

    for row in sessions:
        ex = build_multiturn_example(row["messages"], tokenizer, max_length=max_length)
        if ex is None:
            full_len = len(_apply_chat(tokenizer, row["messages"], add_generation_prompt=False))
            if full_len > max_length:
                dropped_too_long += 1
            else:
                dropped_empty += 1
            continue
        ex["id"] = row.get("id", "")
        examples.append(ex)
        lengths.append(ex["n_tokens"])
        sup_counts.append(ex["n_supervised"])

    total_tok = sum(lengths)
    total_sup = sum(sup_counts)
    ordered = sorted(lengths)
    p50 = ordered[len(ordered) // 2] if ordered else 0
    p90 = ordered[int(0.9 * (len(ordered) - 1))] if ordered else 0
    stats = {
        "total_sessions": len(sessions),
        "kept_sessions": len(examples),
        "dropped_too_long": dropped_too_long,
        "dropped_empty": dropped_empty,
        "max_length": max_length,
        "p50_tokens": p50,
        "p90_tokens": p90,
        "max_tokens": max(lengths) if lengths else 0,
        "total_tokens": total_tok,
        "supervised_tokens": total_sup,
        "supervised_fraction": round(total_sup / total_tok, 4) if total_tok else 0.0,
    }
    return {"examples": examples, "stats": stats}
