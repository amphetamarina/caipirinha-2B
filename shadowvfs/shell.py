"""POSIX-subset deterministic Linux shell engine over ShadowVFS.

Designed for zero-host-execution SSH honeypot simulation, RLVR reward verification,
and self-consistent fabrication testing. Supports `;`, `&&`, `||`, `|`, `>`, `>>`,
`2>`, `<`, single/double quotes, `$VAR`/`${VAR}`, globs, aliases, history, and
35+ standard Linux / SSH recon commands.
"""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import posixpath
import re
import sqlite3
import tempfile
from typing import Any

from .vfs import Inode, SessionConfig, ShadowVFS, format_ls_date


@dataclass
class RunResult:
    output: str
    exit_code: int
    cwd_after: str
    prompt_line: str
    full_response: str
    state_hash: str


def _split_shell_tokens(command: str) -> list[tuple[str, bool]]:
    """Tokenize a shell command line into (token, was_quoted) preserving operators."""
    tokens: list[tuple[str, bool]] = []
    i = 0
    n = len(command)
    ops2 = ("&&", "||", ">>", "2>", "2>&1")
    ops1 = (";", "|", ">", "<")

    while i < n:
        ch = command[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "#":
            break
        # Check multi-char operators
        matched_op = None
        for op in ("2>&1", "&&", "||", ">>", "2>"):
            if command.startswith(op, i):
                matched_op = op
                break
        if matched_op:
            tokens.append((matched_op, False))
            i += len(matched_op)
            continue
        if ch in ops1:
            tokens.append((ch, False))
            i += 1
            continue

        # Read a word (may combine unquoted, single-quoted, double-quoted spans)
        buf: list[str] = []
        was_quoted = False
        while i < n:
            c = command[i]
            if c in " \t\r\n":
                break
            if any(command.startswith(op, i) for op in ("2>&1", "&&", "||", ">>", "2>", ";", "|", ">", "<")):
                break
            if c == "'":
                was_quoted = True
                i += 1
                while i < n and command[i] != "'":
                    buf.append(command[i])
                    i += 1
                if i < n and command[i] == "'":
                    i += 1
            elif c == '"':
                was_quoted = True
                i += 1
                while i < n and command[i] != '"':
                    if command[i] == "\\" and i + 1 < n and command[i + 1] in ('"', "\\", "$", "`"):
                        buf.append(command[i + 1])
                        i += 2
                    else:
                        buf.append(command[i])
                        i += 1
                if i < n and command[i] == '"':
                    i += 1
            elif c == "\\" and i + 1 < n:
                buf.append(command[i + 1])
                i += 2
            else:
                buf.append(c)
                i += 1
        tokens.append(("".join(buf), was_quoted))
    return tokens


class ShadowShell:
    """Stateful deterministic bash-like shell backed by ShadowVFS."""

    def __init__(self, vfs: ShadowVFS | None = None, config: SessionConfig | None = None):
        self.vfs = vfs or ShadowVFS(config=config)
        cfg = self.vfs.config
        self.env: dict[str, str] = {
            "USER": cfg.user,
            "LOGNAME": cfg.user,
            "HOME": self.vfs.home_dir,
            "PWD": self.vfs.cwd,
            "OLDPWD": self.vfs.cwd,
            "SHELL": "/bin/bash",
            "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8",
            "TERM": "xterm-256color",
        }
        self.aliases: dict[str, str] = {"ll": "ls -alF"}
        self.history: list[str] = []
        hist_inode = self.vfs.get(f"{self.vfs.home_dir}/.bash_history")
        if hist_inode and hist_inode.content:
            self.history = [ln for ln in hist_inode.content.splitlines() if ln.strip()]
        self.last_exit: int = 0
        self._sqlite_tables: dict[str, dict[str, list[str]]] = {}

    @property
    def prompt_line(self) -> str:
        return f"{self.vfs.config.user}@{self.vfs.config.host}:{self.vfs.display_cwd()}$"

    def _expand_vars(self, text: str) -> str:
        def repl(m: re.Match[str]) -> str:
            name = m.group(1) or m.group(2)
            if name == "?":
                return str(self.last_exit)
            return self.env.get(name, "")

        return re.sub(r"\$\{([A-Za-z_?][A-Za-z0-9_]*)\}|\$([A-Za-z_?][A-Za-z0-9_]*)", repl, text)

    def _expand_glob(self, word: str, quoted: bool) -> list[str]:
        if quoted or not any(c in word for c in "*?["):
            return [word]
        dirname, pattern = posixpath.split(word)
        search_dir = self.vfs.norm_path(dirname) if dirname else self.vfs.cwd
        if search_dir not in self.vfs.inodes or self.vfs.inodes[search_dir].kind != "d":
            return [word]
        include_hidden = pattern.startswith(".")
        kids = self.vfs.children(search_dir, include_hidden=include_hidden)
        matches = [k for k in kids if fnmatch.fnmatch(k, pattern)]
        if not matches:
            return [word]
        if dirname:
            return [posixpath.join(dirname, m) for m in sorted(matches)]
        return sorted(matches)

    def run(self, command: str, record_history: bool = True) -> RunResult:
        raw_cmd = command.strip()
        if record_history and raw_cmd:
            self.history.append(raw_cmd)
            hist_path = f"{self.vfs.home_dir}/.bash_history"
            self.vfs.write_file(
                hist_path,
                "\n".join(self.history) + "\n",
                mode=0o600,
                origin="user_created",
            )

        if not raw_cmd:
            pl = self.prompt_line
            return RunResult("", 0, self.vfs.cwd, pl, pl, self.vfs.snapshot_hash())

        tokens = _split_shell_tokens(raw_cmd)
        # Split into list segments separated by `;`, `&&`, `||`
        segments: list[tuple[str | None, list[tuple[str, bool]]]] = []
        cur: list[tuple[str, bool]] = []
        prev_sep: str | None = None
        for tok, quoted in tokens:
            if not quoted and tok in (";", "&&", "||"):
                if cur:
                    segments.append((prev_sep, cur))
                    cur = []
                prev_sep = tok
            else:
                cur.append((tok, quoted))
        if cur:
            segments.append((prev_sep, cur))

        out_chunks: list[str] = []
        code = 0
        for sep, seg_tokens in segments:
            if sep == "&&" and code != 0:
                continue
            if sep == "||" and code == 0:
                continue
            seg_out, code = self._run_pipeline_segment(seg_tokens)
            self.last_exit = code
            if seg_out:
                out_chunks.append(seg_out)

        combined = "".join(out_chunks)
        self.env["PWD"] = self.vfs.cwd
        pl = self.prompt_line
        if combined:
            body = combined.rstrip("\n")
            full = f"{body}\n{pl}"
        else:
            body = ""
            full = pl
        return RunResult(body, code, self.vfs.cwd, pl, full, self.vfs.snapshot_hash())

    def _run_pipeline_segment(self, tokens: list[tuple[str, bool]]) -> tuple[str, int]:
        # Split by `|`
        stages: list[list[tuple[str, bool]]] = [[]]
        for tok, q in tokens:
            if not q and tok == "|":
                stages.append([])
            else:
                stages[-1].append((tok, q))

        stdin_text = ""
        last_out = ""
        err_buf = ""
        code = 0

        for stage in stages:
            if not stage:
                continue
            out, err, code = self._run_single_stage(stage, stdin_text)
            err_buf += err
            last_out = out
            stdin_text = out

        return last_out + err_buf, code

    def _run_single_stage(self, tokens: list[tuple[str, bool]], stdin_text: str) -> tuple[str, str, int]:
        # Handle leading VAR=val assignments
        idx = 0
        temp_assigns: list[tuple[str, str]] = []
        while idx < len(tokens):
            tok, _q = tokens[idx]
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
                k, v = tok.split("=", 1)
                temp_assigns.append((k, self._expand_vars(v)))
                idx += 1
            else:
                break
        if idx >= len(tokens):
            for k, v in temp_assigns:
                self.env[k] = v
            return "", "", 0

        # Parse redirections
        redirect_op: str | None = None
        redirect_target: str | None = None
        redirect_err_target: str | None = None
        merge_err = False
        stdin_file: str | None = None
        raw_words: list[tuple[str, bool]] = []

        i = idx
        while i < len(tokens):
            tok, q = tokens[i]
            if not q and tok in (">", ">>") and i + 1 < len(tokens):
                redirect_op = tok
                redirect_target = self._expand_vars(tokens[i + 1][0])
                i += 2
                continue
            if not q and tok == "2>" and i + 1 < len(tokens):
                redirect_err_target = self._expand_vars(tokens[i + 1][0])
                i += 2
                continue
            if not q and tok == "2>&1":
                merge_err = True
                i += 1
                continue
            if not q and tok == "<" and i + 1 < len(tokens):
                stdin_file = self._expand_vars(tokens[i + 1][0])
                i += 2
                continue
            raw_words.append((tok, q))
            i += 1

        if not raw_words:
            return "", "", 0

        # Alias expansion on first unquoted word
        first_word, first_q = raw_words[0]
        if not first_q and first_word in self.aliases:
            expanded = _split_shell_tokens(self.aliases[first_word])
            raw_words = expanded + raw_words[1:]

        # Expand variables and globs
        args: list[str] = []
        for w, q in raw_words:
            val = self._expand_vars(w)
            args.extend(self._expand_glob(val, q))

        if stdin_file is not None:
            ino = self.vfs.get(stdin_file)
            if ino is None:
                return "", f"bash: {stdin_file}: No such file or directory\n", 1
            if ino.kind == "d":
                return "", f"bash: {stdin_file}: Is a directory\n", 1
            stdin_text = ino.content or ""

        # Validate redirect target before running
        target_norm = None
        if redirect_op is not None:
            assert redirect_target is not None
            if redirect_target == "/dev/null":
                target_norm = "/dev/null"
            else:
                target_norm = self.vfs.norm_path(redirect_target)
                existing = self.vfs.get(target_norm)
                if existing and existing.kind == "d":
                    return "", f"bash: {redirect_target}: Is a directory\n", 1
                parent = posixpath.dirname(target_norm)
                if parent not in self.vfs.inodes or self.vfs.inodes[parent].kind != "d":
                    return "", f"bash: {redirect_target}: No such file or directory\n", 1

        # Apply temporary assignments to env for this command
        saved_env = {k: self.env.get(k) for k, _ in temp_assigns}
        for k, v in temp_assigns:
            self.env[k] = v

        try:
            out, err, code = self._dispatch_command(args[0], args[1:], stdin_text)
        finally:
            for k, old in saved_env.items():
                if old is None:
                    self.env.pop(k, None)
                else:
                    self.env[k] = old

        if merge_err:
            out = out + err
            err = ""
        if redirect_err_target == "/dev/null":
            err = ""

        if redirect_op is not None and target_norm is not None:
            if target_norm != "/dev/null":
                if redirect_op == ">>":
                    prev = (self.vfs.get(target_norm).content or "") if self.vfs.exists(target_norm) else ""
                    self.vfs.write_file(target_norm, prev + out, origin="user_created")
                else:
                    self.vfs.write_file(target_norm, out, origin="user_created")
            return "", err, code

        return out, err, code

    def _dispatch_command(self, name: str, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        dispatch = {
            "pwd": self._cmd_pwd,
            "cd": self._cmd_cd,
            "echo": self._cmd_echo,
            "printf": self._cmd_printf,
            "ls": self._cmd_ls,
            "cat": self._cmd_cat,
            "head": self._cmd_head,
            "tail": self._cmd_tail,
            "wc": self._cmd_wc,
            "grep": self._cmd_grep,
            "find": self._cmd_find,
            "mkdir": self._cmd_mkdir,
            "touch": self._cmd_touch,
            "rm": self._cmd_rm,
            "cp": self._cmd_cp,
            "mv": self._cmd_mv,
            "chmod": self._cmd_chmod,
            "chown": self._cmd_chown,
            "stat": self._cmd_stat,
            "whoami": self._cmd_whoami,
            "id": self._cmd_id,
            "uname": self._cmd_uname,
            "hostname": self._cmd_hostname,
            "lsb_release": self._cmd_lsb_release,
            "ps": self._cmd_ps,
            "ip": self._cmd_ip,
            "ifconfig": self._cmd_ifconfig,
            "ss": self._cmd_ss,
            "netstat": self._cmd_netstat,
            "systemctl": self._cmd_systemctl,
            "sudo": self._cmd_sudo,
            "crontab": self._cmd_crontab,
            "env": self._cmd_env,
            "export": self._cmd_export,
            "alias": self._cmd_alias,
            "history": self._cmd_history,
            "sleep": self._cmd_sleep,
            "ping": self._cmd_ping,
            "mail": self._cmd_mail,
            "python3": self._cmd_python3,
            "python": self._cmd_python3,
            "sqlite3": self._cmd_sqlite3,
            "wget": self._cmd_wget,
            "curl": self._cmd_curl,
            "df": self._cmd_df,
            "free": self._cmd_free,
            "uptime": self._cmd_uptime,
            "w": self._cmd_w,
            "who": self._cmd_who,
            "date": self._cmd_date,
            "dpkg": self._cmd_dpkg,
            "true": lambda a, s: ("", "", 0),
            "false": lambda a, s: ("", "", 1),
            "clear": lambda a, s: ("", "", 0),
            "which": self._cmd_which,
        }
        fn = dispatch.get(name)
        if fn is None:
            return "", f"bash: {name}: command not found\n", 127
        return fn(args, stdin_text)

    # ---- Core filesystem & navigation commands ----
    def _cmd_pwd(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return self.vfs.cwd + "\n", "", 0

    def _cmd_cd(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        target = args[0] if args else "~"
        if target == "-":
            new_path = self.vfs.prev_cwd
            self.vfs.prev_cwd = self.vfs.cwd
            self.vfs.cwd = new_path
            self.env["OLDPWD"] = self.vfs.prev_cwd
            self.env["PWD"] = self.vfs.cwd
            return new_path + "\n", "", 0
        norm = self.vfs.norm_path(target)
        ino = self.vfs.get(norm)
        if ino is None:
            return "", f"bash: cd: {target}: No such file or directory\n", 1
        if ino.kind != "d":
            return "", f"bash: cd: {target}: Not a directory\n", 1
        if not self.vfs.can_exec(ino):
            return "", f"bash: cd: {target}: Permission denied\n", 1
        self.vfs.prev_cwd = self.vfs.cwd
        self.vfs.cwd = norm
        self.env["OLDPWD"] = self.vfs.prev_cwd
        self.env["PWD"] = self.vfs.cwd
        return "", "", 0

    def _cmd_echo(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        newline = True
        if args and args[0] == "-n":
            newline = False
            args = args[1:]
        text = " ".join(args)
        return (text + "\n" if newline else text), "", 0

    def _cmd_printf(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return "", "", 0
        fmt = args[0].replace("\\n", "\n").replace("\\t", "\t")
        if len(args) > 1 and "%s" in fmt:
            for a in args[1:]:
                fmt = fmt.replace("%s", a, 1)
        return fmt, "", 0

    def _format_human_size(self, size: int, human: bool) -> str:
        if not human:
            return str(size)
        if size < 1024:
            return str(size)
        if size < 1024 * 1024:
            return f"{size / 1024:.1f}K"
        return f"{size / (1024 * 1024):.1f}M"

    def _ls_long_line(self, name: str, ino: Inode, human: bool) -> str:
        nlink = 2 if ino.kind == "d" else 1
        sz = self._format_human_size(ino.size, human)
        dt = format_ls_date(ino.mtime)
        return f"{ino.mode_string()} {nlink:2d} {ino.uname:<6} {ino.gname:<6} {sz:>5} {dt} {name}"

    def _cmd_ls(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        show_all = False
        long_fmt = False
        human = False
        dir_only = False
        targets: list[str] = []
        for a in args:
            if a.startswith("-") and len(a) > 1:
                for flag in a[1:]:
                    if flag in ("a", "A"):
                        show_all = True
                    elif flag == "l":
                        long_fmt = True
                    elif flag == "h":
                        human = True
                    elif flag == "d":
                        dir_only = True
                    elif flag in ("F", "1", "t", "r", "S"):
                        pass
                    else:
                        return "", f"ls: invalid option -- '{flag}'\n", 2
            else:
                targets.append(a)
        if not targets:
            targets = ["."]

        out_blocks: list[str] = []
        err_lines: list[str] = []
        code = 0
        multi = len(targets) > 1

        for tgt in targets:
            norm = self.vfs.norm_path(tgt)
            ino = self.vfs.get(norm)
            if ino is None:
                err_lines.append(f"ls: cannot access '{tgt}': No such file or directory\n")
                code = 2
                continue
            if dir_only or ino.kind != "d":
                if long_fmt:
                    out_blocks.append(self._ls_long_line(tgt, ino, human) + "\n")
                else:
                    out_blocks.append(tgt + "\n")
                continue
            if not self.vfs.can_read(ino):
                err_lines.append(f"ls: cannot open directory '{tgt}': Permission denied\n")
                code = 2
                continue

            kids = self.vfs.children(norm, include_hidden=show_all)
            lines: list[str] = []
            if multi:
                lines.append(f"{tgt}:")
            if long_fmt:
                entries: list[tuple[str, Inode]] = []
                if show_all:
                    parent = posixpath.dirname(norm) or "/"
                    entries.append((".", ino))
                    entries.append(("..", self.vfs.get(parent) or ino))
                for k in kids:
                    child_path = "/" + k if norm == "/" else norm + "/" + k
                    entries.append((k, self.vfs.inodes[child_path]))
                total_blocks = max(4, sum(max(4, (e[1].size + 1023) // 1024 * 4) for e in entries))
                lines.append(f"total {total_blocks}")
                for name, cino in entries:
                    lines.append(self._ls_long_line(name, cino, human))
            else:
                names = ([".", ".."] + kids) if show_all else kids
                if names:
                    lines.extend(names)
            if lines:
                out_blocks.append("\n".join(lines) + "\n")

        sep = "\n" if multi and len(out_blocks) > 1 else ""
        return sep.join(out_blocks), "".join(err_lines), code

    def _read_file_arg(self, cmd_name: str, arg: str, stdin_text: str) -> tuple[str | None, str, int]:
        if arg == "-":
            return stdin_text, "", 0
        norm = self.vfs.norm_path(arg)
        ino = self.vfs.get(norm)
        if ino is None:
            return None, f"{cmd_name}: {arg}: No such file or directory\n", 1
        if ino.kind == "d":
            return None, f"{cmd_name}: {arg}: Is a directory\n", 1
        if not self.vfs.can_read(ino):
            return None, f"{cmd_name}: {arg}: Permission denied\n", 1
        return ino.content or "", "", 0

    def _cmd_cat(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return stdin_text, "", 0
        out, err, code = [], [], 0
        for a in args:
            if a.startswith("-") and a != "-":
                continue
            txt, e, c = self._read_file_arg("cat", a, stdin_text)
            if c != 0:
                err.append(e)
                code = 1
            else:
                out.append(txt or "")
        return "".join(out), "".join(err), code

    def _cmd_head(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        n = 10
        files: list[str] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-n" and i + 1 < len(args):
                n = int(args[i + 1])
                i += 2
            elif a.startswith("-n") and len(a) > 2:
                n = int(a[2:])
                i += 1
            elif re.match(r"^-\d+$", a):
                n = int(a[1:])
                i += 1
            else:
                files.append(a)
                i += 1
        if not files:
            lines = stdin_text.splitlines(keepends=True)
            return "".join(lines[:n]), "", 0
        out_parts, err_parts, code = [], [], 0
        multi = len(files) > 1
        for f in files:
            txt, e, c = self._read_file_arg("head", f, stdin_text)
            if c != 0:
                err_parts.append(e)
                code = 1
            else:
                chunk = "".join((txt or "").splitlines(keepends=True)[:n])
                if multi:
                    out_parts.append(f"==> {f} <==\n{chunk}")
                else:
                    out_parts.append(chunk)
        return ("\n".join(out_parts) if multi else "".join(out_parts)), "".join(err_parts), code

    def _cmd_tail(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        n = 10
        files: list[str] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a == "-n" and i + 1 < len(args):
                n = int(args[i + 1])
                i += 2
            elif a.startswith("-n") and len(a) > 2:
                n = int(a[2:])
                i += 1
            elif re.match(r"^-\d+$", a):
                n = int(a[1:])
                i += 1
            else:
                files.append(a)
                i += 1
        if not files:
            lines = stdin_text.splitlines(keepends=True)
            return "".join(lines[-n:] if n > 0 else []), "", 0
        out_parts, err_parts, code = [], [], 0
        multi = len(files) > 1
        for f in files:
            txt, e, c = self._read_file_arg("tail", f, stdin_text)
            if c != 0:
                err_parts.append(e)
                code = 1
            else:
                lines = (txt or "").splitlines(keepends=True)
                chunk = "".join(lines[-n:] if n > 0 else [])
                if multi:
                    out_parts.append(f"==> {f} <==\n{chunk}")
                else:
                    out_parts.append(chunk)
        return ("\n".join(out_parts) if multi else "".join(out_parts)), "".join(err_parts), code

    def _cmd_wc(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        flags = set()
        files: list[str] = []
        for a in args:
            if a.startswith("-") and a != "-":
                for c in a[1:]:
                    if c in ("l", "w", "c", "m"):
                        flags.add(c)
            else:
                files.append(a)
        if not flags:
            flags = {"l", "w", "c"}

        def count_text(t: str) -> tuple[int, int, int]:
            return t.count("\n"), len(t.split()), len(t.encode("utf-8"))

        if not files:
            lc, wc_, cc = count_text(stdin_text)
            vals = [v for k, v in (("l", lc), ("w", wc_), ("c", cc)) if k in flags]
            return " ".join(str(v) for v in vals) + "\n", "", 0

        rows: list[tuple[str, int, int, int]] = []
        errs: list[str] = []
        code = 0
        for f in files:
            txt, e, c = self._read_file_arg("wc", f, stdin_text)
            if c != 0:
                errs.append(e)
                code = 1
            else:
                lc, wc_, cc = count_text(txt or "")
                rows.append((f, lc, wc_, cc))
        if len(rows) > 1:
            rows.append(("total", sum(r[1] for r in rows), sum(r[2] for r in rows), sum(r[3] for r in rows)))
        lines = []
        for name, lc, wc_, cc in rows:
            vals = [str(v) for k, v in (("l", lc), ("w", wc_), ("c", cc)) if k in flags]
            lines.append(" ".join(vals) + f" {name}\n")
        return "".join(lines), "".join(errs), code

    def _cmd_grep(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        ignore_case = False
        show_num = False
        count_only = False
        invert = False
        pos: list[str] = []
        for a in args:
            if a.startswith("-") and not pos and len(a) > 1:
                for c in a[1:]:
                    if c == "i":
                        ignore_case = True
                    elif c == "n":
                        show_num = True
                    elif c == "c":
                        count_only = True
                    elif c == "v":
                        invert = True
                    elif c in ("E", "F", "r", "R"):
                        pass
            else:
                pos.append(a)
        if not pos:
            return "", "Usage: grep [OPTION]... PATTERNS [FILE]...\n", 2
        pattern = pos[0]
        files = pos[1:]
        try:
            rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error:
            return "", "grep: Invalid regular expression\n", 2

        def search_text(text: str, prefix: str = "") -> tuple[str, int]:
            matched: list[str] = []
            for idx, ln in enumerate(text.splitlines(), 1):
                hit = bool(rx.search(ln))
                if invert:
                    hit = not hit
                if hit:
                    if show_num:
                        matched.append(f"{prefix}{idx}:{ln}\n")
                    else:
                        matched.append(f"{prefix}{ln}\n")
            if count_only:
                return f"{prefix}{len(matched)}\n", (0 if matched else 1)
            return "".join(matched), (0 if matched else 1)

        if not files:
            out, rc = search_text(stdin_text)
            return out, "", rc

        out_parts, err_parts = [], []
        any_match = False
        had_err = False
        multi = len(files) > 1
        for f in files:
            txt, e, c = self._read_file_arg("grep", f, stdin_text)
            if c != 0:
                err_parts.append(e)
                had_err = True
                continue
            o, rc = search_text(txt or "", prefix=f"{f}:" if multi else "")
            if rc == 0:
                any_match = True
            out_parts.append(o)
        final_rc = 2 if had_err else (0 if any_match else 1)
        return "".join(out_parts), "".join(err_parts), final_rc

    def _cmd_find(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        start_arg = "."
        name_pat: str | None = None
        type_filter: str | None = None
        i = 0
        if args and not args[0].startswith("-"):
            start_arg = args[0]
            i = 1
        while i < len(args):
            if args[i] == "-name" and i + 1 < len(args):
                name_pat = args[i + 1]
                i += 2
            elif args[i] == "-type" and i + 1 < len(args):
                type_filter = args[i + 1]
                i += 2
            else:
                i += 1

        start_norm = self.vfs.norm_path(start_arg)
        if start_norm not in self.vfs.inodes:
            return "", f"find: '{start_arg}': No such file or directory\n", 1

        matches: list[str] = []
        prefix = "/" if start_norm == "/" else start_norm + "/"
        for path in sorted(self.vfs.inodes):
            if path != start_norm and not path.startswith(prefix):
                continue
            ino = self.vfs.inodes[path]
            if type_filter == "d" and ino.kind != "d":
                continue
            if type_filter == "f" and ino.kind != "f":
                continue
            base = posixpath.basename(path) or "/"
            if name_pat is not None and not fnmatch.fnmatch(base, name_pat):
                continue
            if start_arg == ".":
                disp = "." if path == start_norm else "./" + path[len(prefix) :]
            elif start_arg.endswith("/") and start_arg != "/":
                disp = start_arg.rstrip("/") if path == start_norm else start_arg.rstrip("/") + "/" + path[len(prefix) :]
            else:
                disp = start_arg if path == start_norm else (
                    "/" + path[1:] if start_arg == "/" else start_arg + "/" + path[len(prefix) :]
                )
            matches.append(disp)
        return ("\n".join(matches) + "\n" if matches else ""), "", 0

    def _cmd_mkdir(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        parents = False
        targets: list[str] = []
        for a in args:
            if a == "-p":
                parents = True
            elif not a.startswith("-"):
                targets.append(a)
        errs, code = [], 0
        for t in targets:
            norm = self.vfs.norm_path(t)
            if norm in self.vfs.inodes:
                if parents and self.vfs.inodes[norm].kind == "d":
                    continue
                errs.append(f"mkdir: cannot create directory '{t}': File exists\n")
                code = 1
                continue
            parent = posixpath.dirname(norm)
            if not parents and parent not in self.vfs.inodes:
                errs.append(f"mkdir: cannot create directory '{t}': No such file or directory\n")
                code = 1
                continue
            self.vfs.mkdir(norm, parents=parents, origin="user_created")
        return "", "".join(errs), code

    def _cmd_touch(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        errs, code = [], 0
        for a in args:
            if a.startswith("-"):
                continue
            norm = self.vfs.norm_path(a)
            if norm in self.vfs.inodes:
                self.vfs.inodes[norm].mtime = self.vfs.tick()
                continue
            parent = posixpath.dirname(norm)
            if parent not in self.vfs.inodes or self.vfs.inodes[parent].kind != "d":
                errs.append(f"touch: cannot touch '{a}': No such file or directory\n")
                code = 1
                continue
            self.vfs.write_file(norm, "", origin="user_created")
        return "", "".join(errs), code

    def _cmd_rm(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        recursive = False
        force = False
        targets: list[str] = []
        for a in args:
            if a.startswith("-") and len(a) > 1:
                for c in a[1:]:
                    if c in ("r", "R"):
                        recursive = True
                    elif c == "f":
                        force = True
            else:
                targets.append(a)
        errs, code = [], 0
        for t in targets:
            norm = self.vfs.norm_path(t)
            ino = self.vfs.get(norm)
            if ino is None:
                if not force:
                    errs.append(f"rm: cannot remove '{t}': No such file or directory\n")
                    code = 1
                continue
            if ino.kind == "d" and not recursive:
                errs.append(f"rm: cannot remove '{t}': Is a directory\n")
                code = 1
                continue
            self.vfs.remove(norm, recursive=recursive)
        return "", "".join(errs), code

    def _cmd_cp(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        recursive = False
        pos: list[str] = []
        for a in args:
            if a in ("-r", "-R", "-a"):
                recursive = True
            elif not a.startswith("-"):
                pos.append(a)
        if len(pos) < 2:
            return "", "cp: missing file operand\n", 1
        srcs, dst_arg = pos[:-1], pos[-1]
        dst_norm = self.vfs.norm_path(dst_arg)
        dst_ino = self.vfs.get(dst_norm)
        if len(srcs) > 1 and (dst_ino is None or dst_ino.kind != "d"):
            return "", f"cp: target '{dst_arg}': Not a directory\n", 1
        errs, code = [], 0
        for s in srcs:
            sn = self.vfs.norm_path(s)
            sino = self.vfs.get(sn)
            if sino is None:
                errs.append(f"cp: cannot stat '{s}': No such file or directory\n")
                code = 1
                continue
            if sino.kind == "d" and not recursive:
                errs.append(f"cp: -r not specified; omitting directory '{s}'\n")
                code = 1
                continue
            target = posixpath.join(dst_norm, posixpath.basename(sn)) if (dst_ino and dst_ino.kind == "d") else dst_norm
            self.vfs.write_file(target, sino.content or "", mode=sino.mode, origin="user_created")
        return "", "".join(errs), code

    def _cmd_mv(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        pos = [a for a in args if not a.startswith("-")]
        if len(pos) < 2:
            return "", "mv: missing file operand\n", 1
        srcs, dst_arg = pos[:-1], pos[-1]
        dst_norm = self.vfs.norm_path(dst_arg)
        dst_ino = self.vfs.get(dst_norm)
        if len(srcs) > 1 and (dst_ino is None or dst_ino.kind != "d"):
            return "", f"mv: target '{dst_arg}': Not a directory\n", 1
        errs, code = [], 0
        for s in srcs:
            sn = self.vfs.norm_path(s)
            sino = self.vfs.get(sn)
            if sino is None:
                errs.append(f"mv: cannot stat '{s}': No such file or directory\n")
                code = 1
                continue
            target = posixpath.join(dst_norm, posixpath.basename(sn)) if (dst_ino and dst_ino.kind == "d") else dst_norm
            if sino.kind == "d":
                prefix = sn + "/"
                to_move = [(p, self.vfs.inodes[p]) for p in sorted(self.vfs.inodes) if p == sn or p.startswith(prefix)]
                for old_p, old_ino in to_move:
                    del self.vfs.inodes[old_p]
                    new_p = target if old_p == sn else target + "/" + old_p[len(prefix) :]
                    self.vfs.inodes[new_p] = old_ino
            else:
                self.vfs.inodes[target] = sino
                del self.vfs.inodes[sn]
        return "", "".join(errs), code

    def _cmd_chmod(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if len(args) < 2:
            return "", "chmod: missing operand\n", 1
        mode_spec = args[0]
        errs, code = [], 0
        for t in args[1:]:
            ino = self.vfs.get(t)
            if ino is None:
                errs.append(f"chmod: cannot access '{t}': No such file or directory\n")
                code = 1
                continue
            if re.match(r"^[0-7]{3,4}$", mode_spec):
                ino.mode = int(mode_spec, 8)
            elif mode_spec == "+x":
                ino.mode |= 0o111
            elif mode_spec == "-x":
                ino.mode &= ~0o111
            elif mode_spec == "+r":
                ino.mode |= 0o444
            elif mode_spec == "-r":
                ino.mode &= ~0o444
            elif mode_spec == "+w":
                ino.mode |= 0o222
            elif mode_spec == "-w":
                ino.mode &= ~0o222
        return "", "".join(errs), code

    def _cmd_chown(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if self.vfs.config.uid != 0:
            target = args[-1] if args else ""
            return "", f"chown: changing ownership of '{target}': Operation not permitted\n", 1
        return "", "", 0

    def _cmd_stat(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return "", "stat: missing operand\n", 1
        out, err, code = [], [], 0
        for a in args:
            ino = self.vfs.get(a)
            if ino is None:
                err.append(f"stat: cannot statx '{a}': No such file or directory\n")
                code = 1
                continue
            ftype = "directory" if ino.kind == "d" else "regular file"
            out.append(
                f"  File: {a}\n"
                f"  Size: {ino.size}\t\tBlocks: 8\t\tIO Block: 4096   {ftype}\n"
                f"Access: ({ino.mode:04o}/{ino.mode_string()})  Uid: ({ino.uid:5d}/{ino.uname:>8})   Gid: ({ino.gid:5d}/{ino.gname:>8})\n"
            )
        return "".join(out), "".join(err), code

    # ---- System, identity, network, security, and runtime commands ----
    def _cmd_whoami(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return self.vfs.config.user + "\n", "", 0

    def _cmd_id(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        cfg = self.vfs.config
        return f"uid={cfg.uid}({cfg.user}) gid={cfg.gid}({cfg.user}) groups={cfg.gid}({cfg.user})\n", "", 0

    def _cmd_uname(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        cfg = self.vfs.config
        if not args or args == ["-s"]:
            return "Linux\n", "", 0
        if "-a" in args:
            return f"Linux {cfg.host} {cfg.kernel} #52-Ubuntu SMP PREEMPT_DYNAMIC {cfg.arch} GNU/Linux\n", "", 0
        if "-r" in args:
            return cfg.kernel + "\n", "", 0
        if "-m" in args:
            return cfg.arch + "\n", "", 0
        if "-n" in args:
            return cfg.host + "\n", "", 0
        return "Linux\n", "", 0

    def _cmd_hostname(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if "-I" in args:
            return self.vfs.config.ip_addr + " \n", "", 0
        return self.vfs.config.host + "\n", "", 0

    def _cmd_lsb_release(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        cfg = self.vfs.config
        return (
            "No LSB modules are available.\n"
            f"Distributor ID:\t{cfg.distro_name}\n"
            f"Description:\t{cfg.distro_name} {cfg.distro_version}\n"
            f"Release:\t{cfg.distro_id}\n"
            f"Codename:\t{cfg.codename}\n"
        ), "", 0

    def _cmd_ps(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        u = self.vfs.config.user
        return (
            "USER         PID %CPU %MEM    VSZ   RSS TTY      STAT START   TIME COMMAND\n"
            "root           1  0.0  0.3 168420 12940 ?        Ss   09:13   0:01 /sbin/init\n"
            "root         412  0.0  0.2  36212  8120 ?        Ss   09:13   0:00 /lib/systemd/systemd-journald\n"
            "root         812  0.0  0.2  15428  9240 ?        Ss   09:14   0:00 sshd: /usr/sbin/sshd -D [listener] 0 of 10-100 startups\n"
            "root        1104  0.0  0.1   6820  3210 ?        Ss   09:14   0:00 /usr/sbin/cron -f -P\n"
            f"root        1418  0.0  0.2  17840 10120 ?        Ss   11:02   0:00 sshd: {u} [priv]\n"
            f"{u:<12} 1420  0.0  0.1  17840  6420 ?        S    11:02   0:00 sshd: {u}@pts/0\n"
            f"{u:<12} 1421  0.0  0.1   9144  5240 pts/0    Ss   11:02   0:00 -bash\n"
            f"{u:<12} 1592  0.0  0.0  10892  3412 pts/0    R+   11:15   0:00 ps {' '.join(args) if args else ''}\n"
        ), "", 0

    def _cmd_ip(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        cfg = self.vfs.config
        if args and args[0].startswith("r"):
            gw = ".".join(cfg.ip_addr.split(".")[:3] + ["1"])
            return (
                f"default via {gw} dev eth0 proto dhcp src {cfg.ip_addr} metric 100\n"
                f"{'.'.join(cfg.ip_addr.split('.')[:3])}.0/24 dev eth0 proto kernel scope link src {cfg.ip_addr}\n"
            ), "", 0
        return (
            "1: lo: <LOOPBACK,UP,LOWER_UP> mtu 65536 qdisc noqueue state UNKNOWN group default qlen 1000\n"
            "    link/loopback 00:00:00:00:00:00 brd 00:00:00:00:00:00\n"
            "    inet 127.0.0.1/8 scope host lo\n"
            "2: eth0: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 qdisc fq_codel state UP group default qlen 1000\n"
            f"    link/ether {cfg.mac_addr} brd ff:ff:ff:ff:ff:ff\n"
            f"    inet {cfg.ip_addr}/24 brd {'.'.join(cfg.ip_addr.split('.')[:3])}.255 scope global eth0\n"
        ), "", 0

    def _cmd_ifconfig(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        cfg = self.vfs.config
        bcast = ".".join(cfg.ip_addr.split(".")[:3] + ["255"])
        return (
            "eth0: flags=4163<UP,BROADCAST,RUNNING,MULTICAST>  mtu 1500\n"
            f"        inet {cfg.ip_addr}  netmask 255.255.255.0  broadcast {bcast}\n"
            f"        ether {cfg.mac_addr}  txqueuelen 1000  (Ethernet)\n"
            "\n"
            "lo: flags=73<UP,LOOPBACK,RUNNING>  mtu 65536\n"
            "        inet 127.0.0.1  netmask 255.0.0.0\n"
        ), "", 0

    def _cmd_ss(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return (
            "Netid State  Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n"
            "tcp   LISTEN 0      128          0.0.0.0:22        0.0.0.0:*\n"
            "tcp   LISTEN 0      4096      127.0.0.53:53        0.0.0.0:*\n"
            "tcp   LISTEN 0      128             [::]:22           [::]:*\n"
        ), "", 0

    def _cmd_netstat(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return (
            "Active Internet connections (only servers)\n"
            "Proto Recv-Q Send-Q Local Address           Foreign Address         State       PID/Program name\n"
            "tcp        0      0 0.0.0.0:22              0.0.0.0:*               LISTEN      -\n"
            "tcp        0      0 127.0.0.53:53           0.0.0.0:*               LISTEN      -\n"
            "tcp6       0      0 :::22                   :::*                    LISTEN      -\n"
        ), "", 0

    def _cmd_systemctl(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return (
            "  UNIT                      LOAD   ACTIVE SUB     DESCRIPTION\n"
            "  cron.service              loaded active running Regular background program processing daemon\n"
            "  dbus.service              loaded active running D-Bus System Message Bus\n"
            "  ssh.service               loaded active running OpenBSD Secure Shell server\n"
            "  systemd-journald.service  loaded active running Journal Service\n"
            "  systemd-logind.service    loaded active running User Login Management\n"
            "  systemd-networkd.service  loaded active running Network Configuration\n"
            "  systemd-resolved.service  loaded active running Network Name Resolution\n"
        ), "", 0

    def _cmd_sudo(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        u = self.vfs.config.user
        return "", f"{u} is not in the sudoers file.  This incident will be reported.\n", 1

    def _cmd_crontab(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        cpath = f"/var/spool/cron/crontabs/{self.vfs.config.user}"
        if "-l" in args:
            ino = self.vfs.get(cpath)
            if ino and ino.content:
                return ino.content, "", 0
            return "", f"no crontab for {self.vfs.config.user}\n", 1
        if "-r" in args:
            self.vfs.remove(cpath)
            return "", "", 0
        if args and args[0] == "-":
            self.vfs.write_file(cpath, stdin_text, mode=0o600, origin="user_created")
            return "", "", 0
        if args and not args[0].startswith("-"):
            ino = self.vfs.get(args[0])
            if ino is None:
                return "", f"crontab: {args[0]}: No such file or directory\n", 1
            self.vfs.write_file(cpath, ino.content or "", mode=0o600, origin="user_created")
            return "", "", 0
        return "", "crontab: usage error\n", 1

    def _cmd_env(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return "".join(f"{k}={v}\n" for k, v in sorted(self.env.items())), "", 0

    def _cmd_export(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return "".join(f'declare -x {k}="{v}"\n' for k, v in sorted(self.env.items())), "", 0
        for a in args:
            if "=" in a:
                k, v = a.split("=", 1)
                self.env[k] = v
        return "", "", 0

    def _cmd_alias(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return "".join(f"alias {k}='{v}'\n" for k, v in sorted(self.aliases.items())), "", 0
        for a in args:
            if "=" in a:
                k, v = a.split("=", 1)
                self.aliases[k] = v
            elif a in self.aliases:
                return f"alias {a}='{self.aliases[a]}'\n", "", 0
            else:
                return "", f"bash: alias: {a}: not found\n", 1
        return "", "", 0

    def _cmd_history(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if args and args[0] == "-c":
            self.history.clear()
            return "", "", 0
        lines = [f" {idx:4d}  {cmd}\n" for idx, cmd in enumerate(self.history, 1)]
        return "".join(lines), "", 0

    def _cmd_sleep(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return "", "sleep: missing operand\n", 1
        self.vfs.tick(1)
        return "", "", 0

    def _cmd_ping(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        target = next((a for a in args if not a.startswith("-")), "")
        if not target:
            return "", "ping: usage error: Destination address required\n", 2
        if target in ("127.0.0.1", "localhost"):
            return (
                f"PING {target} (127.0.0.1) 56(84) bytes of data.\n"
                "64 bytes from 127.0.0.1: icmp_seq=1 ttl=64 time=0.041 ms\n"
                "--- 127.0.0.1 ping statistics ---\n"
                "1 packets transmitted, 1 received, 0% packet loss, time 0ms\n"
            ), "", 0
        return "", f"ping: {target}: Temporary failure in name resolution\n", 2

    def _cmd_mail(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return f"No mail for {self.vfs.config.user}\n", "", 0

    def _cmd_python3(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args or args == ["--version"] or args == ["-V"]:
            return self.vfs.config.python_version + "\n", "", 0
        if len(args) >= 2 and args[0] == "-c":
            code = args[1]
            # Safe VFS-only subset for simple `open(fname, 'w')...write(data)` & `print(...)`
            m = re.search(
                r"""open\(\s*['"]([^'"]+)['"]\s*,\s*['"]([wa])['"]\s*\).*?\.write\(\s*['"]([^'"]*)['"]\s*\)""",
                code,
                re.S,
            )
            if m:
                fname, mode_ch, data = m.group(1), m.group(2), m.group(3).replace("\\n", "\n")
                if mode_ch == "a":
                    prev = (self.vfs.get(fname).content or "") if self.vfs.exists(fname) else ""
                    self.vfs.write_file(fname, prev + data, origin="user_created")
                else:
                    self.vfs.write_file(fname, data, origin="user_created")
                return "", "", 0
            pm = re.match(r"""^\s*print\(\s*['"]([^'"]*)['"]\s*\)\s*$""", code)
            if pm:
                return pm.group(1) + "\n", "", 0
            return "", "", 0
        return "", f"python3: can't open file '{args[0]}': [Errno 2] No such file or directory\n", 2

    def _cmd_sqlite3(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if not args:
            return "", "", 0
        db_arg = args[0]
        db_norm = self.vfs.norm_path(db_arg)
        sql = " ".join(args[1:]) if len(args) > 1 else stdin_text
        # Run safe in-memory sqlite3 per virtual db file
        tables = self._sqlite_tables.setdefault(db_norm, {})
        if not self.vfs.exists(db_norm):
            self.vfs.write_file(db_norm, "SQLite format 3\n", origin="user_created")
        if not sql.strip():
            return "", "", 0
        conn = sqlite3.connect(":memory:")
        try:
            for ddl in tables.get("_ddl", []):
                conn.execute(ddl)
            out_lines: list[str] = []
            for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
                if stmt.lower() == ".tables":
                    cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
                    names = [r[0] for r in cur.fetchall()]
                    if names:
                        out_lines.append("  ".join(names) + "\n")
                    continue
                cur = conn.execute(stmt)
                if stmt.lower().startswith("create table"):
                    tables.setdefault("_ddl", []).append(stmt)
                elif stmt.lower().startswith("insert"):
                    tables.setdefault("_ddl", []).append(stmt)
                rows = cur.fetchall()
                for row in rows:
                    out_lines.append("|".join(str(x) for x in row) + "\n")
            conn.commit()
            return "".join(out_lines), "", 0
        except sqlite3.Error as exc:
            return "", f"Error: {exc}\n", 1
        finally:
            conn.close()

    def _cmd_wget(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        url = next((a for a in args if not a.startswith("-")), "")
        if not url:
            return "", "wget: missing URL\n", 1
        host = re.sub(r"^https?://", "", url).split("/")[0]
        return "", f"--2026-12-30 11:15:02--  {url}\nResolving {host} ({host})... failed: Temporary failure in name resolution.\nwget: unable to resolve host address '{host}'\n", 4

    def _cmd_curl(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        url = next((a for a in args if not a.startswith("-")), "")
        if not url:
            return "", "curl: try 'curl --help' for more information\n", 2
        host = re.sub(r"^https?://", "", url).split("/")[0]
        return "", f"curl: (6) Could not resolve host: {host}\n", 6

    def _cmd_df(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return (
            "Filesystem      Size  Used Avail Use% Mounted on\n"
            "tmpfs           393M  1.2M  392M   1% /run\n"
            "/dev/vda1        49G   12G   35G  26% /\n"
            "tmpfs           2.0G     0  2.0G   0% /dev/shm\n"
        ), "", 0

    def _cmd_free(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return (
            "               total        used        free      shared  buff/cache   available\n"
            "Mem:           3.8Gi       1.1Gi       1.8Gi        16Mi       1.1Gi       2.8Gi\n"
            "Swap:             0B          0B          0B\n"
        ), "", 0

    def _cmd_uptime(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return " 11:15:02 up 14 days,  2:01,  1 user,  load average: 0.08, 0.04, 0.01\n", "", 0

    def _cmd_w(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        u = self.vfs.config.user
        return (
            " 11:15:02 up 14 days,  2:01,  1 user,  load average: 0.08, 0.04, 0.01\n"
            "USER     TTY      FROM             LOGIN@   IDLE   JCPU   PCPU WHAT\n"
            f"{u:<8} pts/0    10.0.0.5         11:02    0.00s  0.04s  0.00s w\n"
        ), "", 0

    def _cmd_who(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        u = self.vfs.config.user
        return f"{u:<8} pts/0        2026-12-30 11:02 (10.0.0.5)\n", "", 0

    def _cmd_date(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        return "Wed Dec 30 11:15:02 UTC 2026\n", "", 0

    def _cmd_dpkg(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        if "-l" in args:
            return (
                "Desired=Unknown/Install/Remove/Purge/Hold\n"
                "| Status=Not/Inst/Conf-files/Unpacked/halF-conf/Half-inst/trig-aWait/Trig-pend\n"
                "||/ Name           Version                  Architecture Description\n"
                "+++-==============-========================-============-========================================\n"
                "ii  bash           5.2.21-2ubuntu4          amd64        GNU Bourne Again SHell\n"
                "ii  coreutils      9.4-3ubuntu6             amd64        GNU core utilities\n"
                "ii  openssh-server 1:9.6p1-3ubuntu13.5      amd64        secure shell (SSH) server\n"
                "ii  python3        3.12.3-0ubuntu2          amd64        interactive high-level object-oriented language\n"
                "ii  sqlite3        3.45.1-1ubuntu2          amd64        Command line interface for SQLite 3\n"
            ), "", 0
        return "", "dpkg: error: need an action option\n", 2

    def _cmd_which(self, args: list[str], stdin_text: str) -> tuple[str, str, int]:
        known = {
            "bash", "ls", "cat", "grep", "find", "python3", "sqlite3", "ssh",
            "sshd", "curl", "wget", "ps", "ip", "ss", "netstat", "systemctl",
            "sudo", "crontab", "wc", "head", "tail", "chmod", "chown", "uname",
        }
        out, code = [], 0
        for a in args:
            if a in known:
                out.append(f"/usr/bin/{a}\n")
            else:
                code = 1
        return "".join(out), "", code
