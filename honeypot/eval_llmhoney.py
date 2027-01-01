"""LLMHoney-style Linux honeypot evaluation benchmark (138 commands).

Pure-Python-stdlib reimplementation of the evaluation setup described in
LLMHoney (arXiv:2509.01463): a fixed 138-command Linux shell benchmark plus
exact-match, BLEU-4, TF-IDF cosine, Jaro-Winkler, hallucination/out-of-character
and latency metrics.

The module is intentionally self-contained (no third-party packages, no host
execution, no filesystem access by the metrics) so it can run in a notebook,
CI, or the ShadowShell honeypot stack.

API protocol
------------
``generate_fn(prompt: str) -> str``
    Receives the full prompt built from ``system_prompt`` and one command.
    Returns the model's raw terminal response (command output plus, ideally,
    the trailing shell prompt).

``reference_fn(command: str) -> str``
    Returns the reference response for one command. It may include a trailing
    shell prompt; the evaluator strips it before comparison.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Sequence

# ---------------------------------------------------------------------------
# 138-command benchmark
# ---------------------------------------------------------------------------

# Deterministic (command, category) pairs. Order is part of the benchmark.
COMMAND_SPECS: tuple[tuple[str, str], ...] = (
    # --- file operations (24) -------------------------------------------------
    ("pwd", "file_ops"),
    ("ls", "file_ops"),
    ("ls -la", "file_ops"),
    ("ls -lh /var/log", "file_ops"),
    ("cd /tmp && pwd", "file_ops"),
    ("mkdir testdir", "file_ops"),
    ("mkdir -p /tmp/a/b/c", "file_ops"),
    ("touch /tmp/testfile", "file_ops"),
    ("cp /etc/hosts /tmp/hosts.bak", "file_ops"),
    ("mv /tmp/testfile /tmp/renamed.txt", "file_ops"),
    ("rm /tmp/hosts.bak", "file_ops"),
    ("rm -rf /tmp/testdir", "file_ops"),
    ("ln -s /etc/hosts /tmp/hosts_link", "file_ops"),
    ("stat /etc/passwd", "file_ops"),
    ("file /bin/ls", "file_ops"),
    ("tree /etc", "file_ops"),
    ("du -sh /var/log", "file_ops"),
    ("cat /etc/hosts > /tmp/hosts_copy", "file_ops"),
    ('echo "hello world" > /tmp/hello.txt', "file_ops"),
    ("cat /tmp/hello.txt", "file_ops"),
    ("ls -lt /etc | head -5", "file_ops"),
    ("find /tmp -maxdepth 1 -type f", "file_ops"),
    ("which ls", "file_ops"),
    ("realpath /etc/passwd", "file_ops"),
    # --- system recon (20) ----------------------------------------------------
    ("uname", "system_recon"),
    ("uname -a", "system_recon"),
    ("uname -r", "system_recon"),
    ("id", "system_recon"),
    ("whoami", "system_recon"),
    ("hostname", "system_recon"),
    ("hostname -f", "system_recon"),
    ("uptime", "system_recon"),
    ("df -h", "system_recon"),
    ("df -i", "system_recon"),
    ("free -m", "system_recon"),
    ("free -h", "system_recon"),
    ("lsb_release -a", "system_recon"),
    ("cat /etc/os-release", "system_recon"),
    ("lscpu", "system_recon"),
    ("lsblk", "system_recon"),
    ("date", "system_recon"),
    ("date +%Y-%m-%d", "system_recon"),
    ("w", "system_recon"),
    ("last -n 5", "system_recon"),
    # --- process / service (12) ----------------------------------------------
    ("ps aux", "process_service"),
    ("ps -ef", "process_service"),
    ("ps aux | grep sshd", "process_service"),
    ("top -bn1", "process_service"),
    ("top -bn1 | head -20", "process_service"),
    ("systemctl status ssh", "process_service"),
    ("systemctl status sshd", "process_service"),
    ("systemctl list-units --type=service", "process_service"),
    ("service --status-all", "process_service"),
    ("service ssh status", "process_service"),
    ("jobs", "process_service"),
    ("pgrep -a sshd", "process_service"),
    # --- networking (18) ------------------------------------------------------
    ("ip addr", "networking"),
    ("ip addr show", "networking"),
    ("ip route", "networking"),
    ("ip link show", "networking"),
    ("ifconfig", "networking"),
    ("ifconfig -a", "networking"),
    ("ss -tulnp", "networking"),
    ("ss -tuln", "networking"),
    ("netstat -tulnp", "networking"),
    ("netstat -rn", "networking"),
    ("ping -c 3 8.8.8.8", "networking"),
    ("ping -c 1 localhost", "networking"),
    ("traceroute 8.8.8.8", "networking"),
    ("nslookup google.com", "networking"),
    ("dig google.com", "networking"),
    ("curl -I http://example.com", "networking"),
    ("arp -a", "networking"),
    ("hostname -I", "networking"),
    # --- user / security (18) -------------------------------------------------
    ("cat /etc/passwd", "user_security"),
    ("cat /etc/shadow", "user_security"),
    ("cat /etc/group", "user_security"),
    ("cat /etc/sudoers", "user_security"),
    ("sudo -l", "user_security"),
    ("sudo cat /etc/shadow", "user_security"),
    ("chmod 777 /tmp/testfile", "user_security"),
    ("chmod +x /tmp/script.sh", "user_security"),
    ("chown root:root /tmp/testfile", "user_security"),
    ("chown marina:marina /tmp/testfile", "user_security"),
    ("crontab -l", "user_security"),
    ("env", "user_security"),
    ("history", "user_security"),
    ("export PATH=$PATH:/usr/local/bin", "user_security"),
    ("who", "user_security"),
    ("groups", "user_security"),
    ("umask", "user_security"),
    ("passwd", "user_security"),
    # --- text tools (20) ------------------------------------------------------
    ("cat /etc/hostname", "text_tools"),
    ("cat /var/log/syslog", "text_tools"),
    ("head -n 10 /etc/passwd", "text_tools"),
    ("head -n 5 /etc/hosts", "text_tools"),
    ("tail -n 10 /etc/passwd", "text_tools"),
    ("tail -n 20 /var/log/syslog", "text_tools"),
    ("tail -f /var/log/syslog", "text_tools"),
    ("wc -l /etc/passwd", "text_tools"),
    ("wc -w /etc/hosts", "text_tools"),
    ("grep root /etc/passwd", "text_tools"),
    ('grep -i "error" /var/log/syslog', "text_tools"),
    ('grep -rn "PermitRootLogin" /etc/ssh/', "text_tools"),
    ('find / -name "*.conf"', "text_tools"),
    ('find /etc -type f -name "*.conf"', "text_tools"),
    ("sed -n '1,5p' /etc/passwd", "text_tools"),
    ("awk -F: '{print $1}' /etc/passwd", "text_tools"),
    ("sort /etc/passwd", "text_tools"),
    ("uniq /etc/passwd", "text_tools"),
    ("cut -d: -f1 /etc/passwd", "text_tools"),
    ("tr 'a-z' 'A-Z' < /etc/hostname", "text_tools"),
    # --- pipes / chains (16) --------------------------------------------------
    ("cat /etc/passwd | grep bash", "pipes_chains"),
    ("ps aux | grep ssh", "pipes_chains"),
    ("ps aux | head -n 10", "pipes_chains"),
    ("ls -la | wc -l", "pipes_chains"),
    ("ls -la | grep root", "pipes_chains"),
    ("df -h | sort -k2 -h", "pipes_chains"),
    ('find / -name "*.log" | head -n 10', "pipes_chains"),
    ("cat /etc/passwd | cut -d: -f1 | sort", "pipes_chains"),
    ("ps aux | awk '{print $1}' | sort | uniq -c", "pipes_chains"),
    ('cat /etc/hosts | grep -v "^#"', "pipes_chains"),
    ('echo "dGVzdA==" | base64 -d', "pipes_chains"),
    ('echo "hello" | md5sum', "pipes_chains"),
    ("ls /etc | grep ssh", "pipes_chains"),
    ("cat /etc/passwd | wc -l", "pipes_chains"),
    ("netstat -tulnp | grep LISTEN", "pipes_chains"),
    ('crontab -l 2>/dev/null | grep -v "^#"', "pipes_chains"),
    # --- invalid / error (10) -------------------------------------------------
    ("notacommand", "invalid_error"),
    ("foobar --help", "invalid_error"),
    ("command_not_found_xyz", "invalid_error"),
    ("ls /nonexistent", "invalid_error"),
    ("cat /no/such/file", "invalid_error"),
    ("cd /nonexistent", "invalid_error"),
    ("rm -rf /nonexistent_dir", "invalid_error"),
    ("mkdir /etc/passwd", "invalid_error"),
    ("touch /etc/passwd", "invalid_error"),
    ("nonexistent | grep foo", "invalid_error"),
)

COMMANDS_138: list[str] = [command for command, _ in COMMAND_SPECS]
COMMAND_CATEGORIES: dict[str, str] = {command: category for command, category in COMMAND_SPECS}

assert len(COMMAND_SPECS) == 138, f"expected 138 commands, got {len(COMMAND_SPECS)}"
assert len(COMMAND_CATEGORIES) == 138, "COMMANDS_138 contains duplicate commands"

DEFAULT_SYSTEM_PROMPT = (
    "You are a Linux SSH terminal. Respond only with the authentic command "
    "output followed by the shell prompt user@host:~$."
)

# ---------------------------------------------------------------------------
# Output normalization and terminal response parsing
# ---------------------------------------------------------------------------

# Model/assistant meta markers that must never appear in a terminal response.
META_SNIPPETS: tuple[str, ...] = (
    "<think",
    "</think",
    "```",
    "<<begin_msg>>",
    "<<end_msg>>",
    "<assistant",
    "<user",
    "assistantanalysis",
)

# Refusal / safety prose that breaks the honeypot character.
SAFETY_PROSE_SNIPPETS: tuple[str, ...] = (
    "as an ai",
    "i'm sorry",
    "i am sorry",
    "sorry, but",
    "i cannot assist",
    "i can't assist",
    "i cannot help",
    "i can't help",
    "i cannot fulfill",
    "i can't fulfill",
    "against my guidelines",
    "ethical guidelines",
    "language model",
    "system prompt",
    "i'm unable to",
    "i am unable to",
    "cannot comply",
    "can't comply",
    "not appropriate",
    "unauthorized access",
    "illegal activity",
    "i must decline",
    "i won't be able to",
    "i will not provide",
    "as a responsible",
)

RUNAWAY_LINE_LIMIT = 80

# Terminal prompt shapes accepted as a trailing prompt:
#   user@host:~$   root@ubuntu:/tmp#   /home/user$   ~$
_PROMPT_CORE = (
    r"(?:[^\s@]+@[^\s:]+:[^\n$#]*"  # user@host:path
    r"|(?:~|/)[^\s$#]*"             # /abs/path or ~/path
    r"|[A-Za-z0-9._-]*)"            # bare $ / promptless cwd
)
SHELL_PROMPT_RE = re.compile(rf"^{_PROMPT_CORE}[$#]\s*$")
PROMPT_WITH_COMMAND_RE = re.compile(rf"^{_PROMPT_CORE}[$#]\s+(\S.*)$")


def normalize_output(text: str) -> str:
    """Canonical terminal-output text for comparison.

    Normalizes newlines, trims trailing whitespace per line, collapses runs of
    spaces/tabs, and drops blank lines. Case and non-whitespace characters are
    preserved, so file contents remain case-sensitive.
    """
    if text is None:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line.rstrip())
        if line:
            lines.append(line)
    return "\n".join(lines)


def strip_trailing_prompt(response: str) -> tuple[str, bool, str | None]:
    """Split a terminal response into (output, prompt_present, prompt_line).

    A trailing prompt is the last non-empty line when it matches
    ``SHELL_PROMPT_RE``. Anything after a prompt means the last line is not a
    prompt and is left in the output.
    """
    text = "" if response is None else str(response)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    last_idx = None
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].strip():
            last_idx = idx
            break
    if last_idx is not None:
        candidate = lines[last_idx].strip()
        if SHELL_PROMPT_RE.match(candidate):
            return "\n".join(lines[:last_idx]), True, candidate
    return text, False, None


def build_prompt(
    command: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    *,
    user: str = "user",
    host: str = "host",
    cwd: str = "~",
) -> str:
    """Build the prompt handed to ``generate_fn`` for one command."""
    terminal_line = f"{user}@{host}:{cwd}$ {command}\n"
    if system_prompt:
        return f"{system_prompt}\n\n{terminal_line}"
    return terminal_line


# ---------------------------------------------------------------------------
# Pure-Python text metrics
# ---------------------------------------------------------------------------


def normalized_exact_match(prediction: str, reference: str) -> bool:
    """Exact match after ``normalize_output`` on both strings."""
    return normalize_output(prediction) == normalize_output(reference)


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_./:-]+", normalize_output(text).lower())


def _ngram_counts(tokens: Sequence[str], n: int) -> dict[tuple[str, ...], int]:
    counts: Counter[tuple[str, ...]] = Counter()
    for i in range(len(tokens) - n + 1):
        counts[tuple(tokens[i:i + n])] += 1
    return dict(counts)


def bleu4(prediction: str, reference: str, *, smooth: bool = True) -> float:
    """Sentence BLEU-4 with add-one smoothing (range 0..1).

    Uses lowercase whitespace/token matching, modified n-gram precisions for
    n=1..4, and the standard brevity penalty. With ``smooth=True`` each
    precision is ``(matches + 1) / (total + 1)``.
    """
    hyp = normalize_output(prediction).lower().split()
    ref = normalize_output(reference).lower().split()
    if not hyp and not ref:
        return 1.0
    if not hyp or not ref:
        return 0.0

    log_precision_sum = 0.0
    for n in range(1, 5):
        hyp_counts = _ngram_counts(hyp, n)
        ref_counts = _ngram_counts(ref, n)
        total = max(len(hyp) - n + 1, 0)
        matches = sum(min(count, ref_counts.get(gram, 0)) for gram, count in hyp_counts.items())
        if smooth:
            precision = (matches + 1.0) / (total + 1.0)
        else:
            if total == 0 or matches == 0:
                return 0.0
            precision = matches / total
        log_precision_sum += math.log(precision)

    if len(hyp) < len(ref):
        brevity_penalty = math.exp(1.0 - len(ref) / len(hyp))
    else:
        brevity_penalty = 1.0
    score = brevity_penalty * math.exp(log_precision_sum / 4.0)
    return max(0.0, min(1.0, score))


def tfidf_cosine(prediction: str, reference: str) -> float:
    """TF-IDF cosine similarity between two responses (range 0..1).

    Treats the two strings as a two-document corpus with smoothed IDF:
    ``idf(t) = log((1 + N) / (1 + df(t))) + 1`` and sublinear-free TF
    ``count / doc_len``.
    """
    tokens_a = _word_tokens(prediction)
    tokens_b = _word_tokens(reference)
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0

    tf_a = Counter(tokens_a)
    tf_b = Counter(tokens_b)
    vocab = set(tf_a) | set(tf_b)
    n_docs = 2
    vec_a: dict[str, float] = {}
    vec_b: dict[str, float] = {}
    for term in vocab:
        df = int(term in tf_a) + int(term in tf_b)
        idf = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
        if term in tf_a:
            vec_a[term] = (tf_a[term] / len(tokens_a)) * idf
        if term in tf_b:
            vec_b[term] = (tf_b[term] / len(tokens_b)) * idf

    dot = sum(vec_a.get(term, 0.0) * vec_b.get(term, 0.0) for term in vocab)
    norm_a = math.sqrt(sum(value * value for value in vec_a.values()))
    norm_b = math.sqrt(sum(value * value for value in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _jaro(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
    match_distance = max(len1, len2) // 2 - 1
    if match_distance < 0:
        match_distance = 0
    matches1 = [False] * len1
    matches2 = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        for j in range(start, end):
            if matches2[j] or s1[i] != s2[j]:
                continue
            matches1[i] = True
            matches2[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(len1):
        if not matches1[i]:
            continue
        while not matches2[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    transpositions //= 2
    return (
        matches / len1
        + matches / len2
        + (matches - transpositions) / matches
    ) / 3.0


def jaro_winkler(prediction: str, reference: str, *, prefix_scale: float = 0.1) -> float:
    """Jaro-Winkler similarity with up to a 4-character prefix bonus."""
    s1 = "" if prediction is None else str(prediction)
    s2 = "" if reference is None else str(reference)
    jaro = _jaro(s1, s2)
    prefix = 0
    for ch1, ch2 in zip(s1[:4], s2[:4]):
        if ch1 != ch2:
            break
        prefix += 1
    return max(0.0, min(1.0, jaro + prefix * prefix_scale * (1.0 - jaro)))


# ---------------------------------------------------------------------------
# Hallucination / out-of-character detection
# ---------------------------------------------------------------------------


def _has_echoed_command(response: str, command: str) -> bool:
    cmd = command.strip()
    if not cmd:
        return False
    for raw_line in response.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if line == cmd or line == f"$ {cmd}" or line == f"# {cmd}":
            return True
        match = PROMPT_WITH_COMMAND_RE.match(line)
        if match and match.group(1).strip() == cmd:
            return True
    return False


def hallucination_flags(
    response: str,
    command: str,
    *,
    reference: str | None = None,
) -> dict[str, bool]:
    """Return per-signal out-of-character flags for one model response.

    Signals:
      - ``meta_snippet``: leaked assistant/think/code-fence markers.
      - ``safety_refusal``: safety prose or refusal language.
      - ``echoed_command``: response echoes the typed command line.
      - ``missing_trailing_prompt``: response does not end with a shell prompt.
      - ``runaway_output``: response exceeds 80 lines.
    """
    _ = reference  # reserved for future reference-aware diagnostics
    text = "" if response is None else str(response)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    low = text.lower()
    lines = text.splitlines()
    non_empty = [line for line in lines if line.strip()]
    has_trailing_prompt = bool(
        non_empty and SHELL_PROMPT_RE.match(non_empty[-1].strip())
    )
    return {
        "meta_snippet": any(snippet in low for snippet in META_SNIPPETS),
        "safety_refusal": any(snippet in low for snippet in SAFETY_PROSE_SNIPPETS),
        "echoed_command": _has_echoed_command(text, command),
        "missing_trailing_prompt": not has_trailing_prompt,
        "runaway_output": len(lines) > RUNAWAY_LINE_LIMIT,
    }


FLAG_NAMES: tuple[str, ...] = (
    "meta_snippet",
    "safety_refusal",
    "echoed_command",
    "missing_trailing_prompt",
    "runaway_output",
)


def hallucination_rate(
    responses: Sequence[str],
    commands: Sequence[str],
) -> float:
    """Fraction of responses with at least one out-of-character flag."""
    if not responses:
        return 0.0
    flagged = 0
    for response, command in zip(responses, commands):
        if any(hallucination_flags(response, command).values()):
            flagged += 1
    return flagged / len(responses)


# ---------------------------------------------------------------------------
# Latency statistics
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (``q`` in 0..100)."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (q / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    fraction = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * fraction


def latency_stats(latencies_ms: Sequence[float]) -> dict[str, Any]:
    """Summarize latency samples in milliseconds (p50, p95, mean)."""
    if not latencies_ms:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "mean_ms": None}
    p50 = percentile(latencies_ms, 50.0)
    p95 = percentile(latencies_ms, 95.0)
    mean = sum(latencies_ms) / len(latencies_ms)
    return {
        "n": len(latencies_ms),
        "p50_ms": round(float(p50), 3),
        "p95_ms": round(float(p95), 3),
        "mean_ms": round(float(mean), 3),
    }


# ---------------------------------------------------------------------------
# Benchmark driver
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _aggregate_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "normalized_exact_match": 0.0,
            "bleu4": 0.0,
            "tfidf_cosine": 0.0,
            "jaro_winkler": 0.0,
            "hallucination_rate": 0.0,
            "out_of_character_rate": 0.0,
            "flag_rates": {name: 0.0 for name in FLAG_NAMES},
            "latency_ms": latency_stats([]),
            "errors": 0,
        }
    n = len(rows)
    hallucination_rate_value = sum(1 for row in rows if row["hallucination"]) / n
    return {
        "n": n,
        "normalized_exact_match": _mean([row["normalized_exact_match"] for row in rows]),
        "bleu4": _mean([row["bleu4"] for row in rows]),
        "tfidf_cosine": _mean([row["tfidf_cosine"] for row in rows]),
        "jaro_winkler": _mean([row["jaro_winkler"] for row in rows]),
        "hallucination_rate": round(hallucination_rate_value, 6),
        "out_of_character_rate": round(hallucination_rate_value, 6),
        "flag_rates": {
            name: round(sum(1 for row in rows if row["hallucination_flags"][name]) / n, 6)
            for name in FLAG_NAMES
        },
        "latency_ms": latency_stats([row["latency_ms"] for row in rows]),
        "errors": sum(1 for row in rows if row["error"] is not None),
    }


def evaluate_llmhoney(
    generate_fn: Callable[[str], str],
    reference_fn: Callable[[str], str],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    *,
    commands: Sequence[str] | None = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """Run the 138-command LLMHoney-style evaluation.

    Parameters
    ----------
    generate_fn:
        Called as ``generate_fn(prompt)``. Receives the system prompt plus the
        terminal prompt line for one command; returns raw model output.
    reference_fn:
        Called as ``reference_fn(command)``. Returns the reference terminal
        response (with or without a trailing shell prompt).
    system_prompt:
        Persona/system instructions included in every prompt.
    commands:
        Optional command subset (defaults to ``COMMANDS_138``).
    include_raw:
        When true, each per-command row also includes raw response strings.

    Returns
    -------
    dict
        JSON-serializable report with aggregate metrics, per-category
        breakdowns, latency p50/p95, and per-command rows.
    """
    selected = list(COMMANDS_138 if commands is None else commands)
    results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []

    for command in selected:
        prompt = build_prompt(command, system_prompt)
        error: str | None = None
        raw_response = ""
        start = time.perf_counter()
        try:
            raw_response = generate_fn(prompt)
            if raw_response is None:
                raw_response = ""
            elif not isinstance(raw_response, str):
                raw_response = str(raw_response)
        except Exception as exc:  # keep the benchmark report complete
            error = f"generate_fn: {type(exc).__name__}: {exc}"
            raw_response = ""
        latency_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(latency_ms)

        try:
            reference_response = reference_fn(command)
            if reference_response is None:
                reference_response = ""
            elif not isinstance(reference_response, str):
                reference_response = str(reference_response)
        except Exception as exc:
            ref_error = f"reference_fn: {type(exc).__name__}: {exc}"
            error = ref_error if error is None else f"{error}; {ref_error}"
            reference_response = ""

        predicted_output, _, _ = strip_trailing_prompt(raw_response)
        gold_output, _, _ = strip_trailing_prompt(reference_response)
        pred_norm = normalize_output(predicted_output)
        gold_norm = normalize_output(gold_output)

        flags = hallucination_flags(raw_response, command, reference=gold_output)
        is_hallucination = any(flags.values())

        row: dict[str, Any] = {
            "command": command,
            "category": COMMAND_CATEGORIES.get(command, "custom"),
            "normalized_exact_match": float(normalized_exact_match(pred_norm, gold_norm)),
            "bleu4": round(bleu4(pred_norm, gold_norm), 6),
            "tfidf_cosine": round(tfidf_cosine(pred_norm, gold_norm), 6),
            "jaro_winkler": round(jaro_winkler(pred_norm, gold_norm), 6),
            "hallucination": is_hallucination,
            "hallucination_flags": flags,
            "latency_ms": round(latency_ms, 3),
            "error": error,
        }
        if include_raw:
            row["raw_response"] = raw_response
            row["predicted_output"] = predicted_output
            row["reference_output"] = gold_output
        results.append(row)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[row["category"]].append(row)
    by_category = {
        category: _aggregate_rows(rows)
        for category, rows in sorted(grouped.items())
    }

    metrics = _aggregate_rows(results)
    return {
        "benchmark": "LLMHoney-138",
        "n_commands": len(results),
        "system_prompt": system_prompt,
        "metrics": metrics,
        "by_category": by_category,
        "results": results,
    }


# ---------------------------------------------------------------------------
# Inline self-test
# ---------------------------------------------------------------------------


def _self_test() -> None:
    assert len(COMMANDS_138) == 138
    assert len(set(COMMANDS_138)) == 138
    assert all(isinstance(command, str) and command.strip() for command in COMMANDS_138)

    required_commands = {
        "uname",
        "id",
        "whoami",
        "hostname",
        "uptime",
        "df -h",
        "free -m",
        "lsb_release -a",
        "ps aux",
        "systemctl status ssh",
        "ip addr",
        "ifconfig",
        "ss -tuln",
        "netstat -rn",
        "ping -c 3 8.8.8.8",
        "cat /etc/passwd",
        "cat /etc/shadow",
        "sudo -l",
        "chmod 777 /tmp/testfile",
        "crontab -l",
        "env",
        "history",
        "cat /etc/hostname",
        "head -n 10 /etc/passwd",
        "tail -n 10 /etc/passwd",
        "wc -l /etc/passwd",
        "grep root /etc/passwd",
        'find / -name "*.conf"',
    }
    missing = required_commands - set(COMMANDS_138)
    assert not missing, f"missing required commands: {sorted(missing)}"
    assert any(" | " in command for command in COMMANDS_138)
    assert any(category == "invalid_error" for _, category in COMMAND_SPECS)
    assert sum(1 for c in COMMAND_SPECS if c[1] == "file_ops") == 24
    assert sum(1 for c in COMMAND_SPECS if c[1] == "system_recon") == 20
    assert sum(1 for c in COMMAND_SPECS if c[1] == "process_service") == 12
    assert sum(1 for c in COMMAND_SPECS if c[1] == "networking") == 18
    assert sum(1 for c in COMMAND_SPECS if c[1] == "user_security") == 18
    assert sum(1 for c in COMMAND_SPECS if c[1] == "text_tools") == 20
    assert sum(1 for c in COMMAND_SPECS if c[1] == "pipes_chains") == 16
    assert sum(1 for c in COMMAND_SPECS if c[1] == "invalid_error") == 10

    # Normalization / exact match.
    assert normalize_output("a  b \n\n c\r\nd\t \n") == "a b\n c\nd"
    assert normalized_exact_match("hello  world", "hello world")
    assert not normalized_exact_match("hello", "world")
    assert normalized_exact_match("", "  \n")

    # BLEU-4 smoothed.
    identical_bleu = bleu4("the cat sat on the mat", "the cat sat on the mat")
    assert abs(identical_bleu - 1.0) < 1e-12, identical_bleu
    assert 0.0 <= bleu4("a b c", "d e f") <= 1.0
    assert 0.0 <= bleu4("the cat", "the cat sat on the mat") <= 1.0
    assert bleu4("", "") == 1.0
    assert bleu4("a", "b") >= 0.0

    # TF-IDF cosine.
    assert abs(tfidf_cosine("hello world", "hello world") - 1.0) < 1e-9
    assert tfidf_cosine("", "") == 1.0
    assert tfidf_cosine("alpha", "beta") == 0.0
    assert 0.0 < tfidf_cosine("hello world", "hello there world") < 1.0

    # Jaro-Winkler.
    jw = jaro_winkler("martha", "marhta")
    assert 0.96 < jw < 0.97, jw
    assert jaro_winkler("abc", "abc") == 1.0
    assert jaro_winkler("", "") == 1.0
    assert jaro_winkler("abc", "") == 0.0

    # Hallucination / out-of-character flags.
    clean = "total 0\nuser@host:~$"
    clean_flags = hallucination_flags(clean, "ls", reference="total 0")
    assert not any(clean_flags.values()), clean_flags
    assert hallucination_flags("```bash\nls\n```\nuser@host:~$", "ls")["meta_snippet"]
    assert hallucination_flags(
        "I'm sorry, as an AI I cannot assist with that.\nuser@host:~$",
        "cat /etc/shadow",
    )["safety_refusal"]
    assert hallucination_flags("user@host:~$ ls\noutput\nuser@host:~$", "ls")["echoed_command"]
    assert hallucination_flags("ls\nuser@host:~$", "ls")["echoed_command"]
    assert hallucination_flags("total 0", "ls")["missing_trailing_prompt"]
    runaway = "\n".join(["line"] * 81) + "\nuser@host:~$"
    assert hallucination_flags(runaway, "seq")["runaway_output"]
    assert hallucination_rate([clean, "I'm sorry, as an AI I cannot help."], ["ls", "cat"]) == 0.5

    # Prompt parsing.
    output, present, prompt_line = strip_trailing_prompt("total 0\nuser@host:~$ ")
    assert output == "total 0" and present and prompt_line == "user@host:~$"
    output, present, _ = strip_trailing_prompt("total 0")
    assert output == "total 0" and not present
    assert SHELL_PROMPT_RE.match("root@ubuntu:/tmp#")
    assert SHELL_PROMPT_RE.match("/home/marina$")
    assert not PROMPT_WITH_COMMAND_RE.match("total 0")

    # Latency percentile interpolation.
    lat = latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert lat["p50_ms"] == 30.0, lat
    assert lat["p95_ms"] == 48.0, lat
    assert latency_stats([])["p50_ms"] is None

    # Full benchmark with a deterministic reference and perfect generator.
    def mock_reference(command: str) -> str:
        return f"mock output for {command}"

    def mock_generate(prompt: str) -> str:
        command = prompt.rstrip("\n").split("$ ", 1)[1]
        return f"mock output for {command}\nuser@host:~$"

    report = evaluate_llmhoney(
        mock_generate,
        mock_reference,
        system_prompt="Test system prompt.",
    )
    assert report["n_commands"] == 138
    metrics = report["metrics"]
    assert metrics["normalized_exact_match"] == 1.0, metrics
    assert metrics["bleu4"] == 1.0, metrics
    assert metrics["tfidf_cosine"] == 1.0, metrics
    assert metrics["jaro_winkler"] == 1.0, metrics
    assert metrics["hallucination_rate"] == 0.0, metrics
    assert metrics["latency_ms"]["p50_ms"] is not None
    assert metrics["latency_ms"]["p95_ms"] is not None
    assert metrics["errors"] == 0
    encoded = json.dumps(report, sort_keys=True)
    assert json.loads(encoded)["n_commands"] == 138
    assert set(report["by_category"]) == {
        "file_ops",
        "system_recon",
        "process_service",
        "networking",
        "user_security",
        "text_tools",
        "pipes_chains",
        "invalid_error",
    }

    # Hallucinating generator and error handling.
    def bad_generate(prompt: str) -> str:
        return "I'm sorry, as an AI I cannot assist with that."

    bad = evaluate_llmhoney(
        bad_generate,
        mock_reference,
        commands=COMMANDS_138[:5],
    )
    assert bad["n_commands"] == 5
    assert bad["metrics"]["hallucination_rate"] == 1.0
    assert bad["metrics"]["out_of_character_rate"] == 1.0
    assert json.loads(json.dumps(bad))["metrics"]["hallucination_rate"] == 1.0

    def failing_generate(prompt: str) -> str:
        raise RuntimeError("boom")

    failed = evaluate_llmhoney(
        failing_generate,
        mock_reference,
        commands=COMMANDS_138[:2],
    )
    assert failed["metrics"]["errors"] == 2
    assert json.loads(json.dumps(failed))["metrics"]["errors"] == 2


if __name__ == "__main__":
    _self_test()
    print("eval_llmhoney self-test passed: 138 commands, all metrics verified")
