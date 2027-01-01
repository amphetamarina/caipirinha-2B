"""In-memory POSIX inode filesystem with lazy materialization for ShadowShell."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import posixpath
import random
from typing import Any


USERS_POOL = [
    "admin", "deploy", "ops", "dev", "svc", "ubuntu", "marcus", "elena",
    "julie", "alex", "nina", "sam", "victor", "claire", "hector", "priya",
]
HOSTS_POOL = [
    "ubuntu-srv", "prod-web01", "edge-gw02", "app-node04", "db-replica01",
    "ci-runner03", "api-east02", "metrics-01", "bastion-02", "worker-07",
    "cache-node01", "build-box03", "dev-stage02", "mail-relay01",
]
DISTROS = [
    ("Ubuntu", "24.04.2 LTS (Noble Numbat)", "24.04", "noble", "6.8.0-51-generic"),
    ("Ubuntu", "22.04.5 LTS (Jammy Jellyfish)", "22.04", "jammy", "5.15.0-126-generic"),
    ("Ubuntu", "24.04.1 LTS (Noble Numbat)", "24.04", "noble", "6.8.0-49-generic"),
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@dataclass
class SessionConfig:
    seed: int = 20260101
    user: str = "admin"
    uid: int = 1000
    gid: int = 1000
    host: str = "ubuntu-srv"
    ip_addr: str = "10.0.14.22"
    mac_addr: str = "02:42:ac:11:00:16"
    distro_name: str = "Ubuntu"
    distro_version: str = "24.04.2 LTS (Noble Numbat)"
    distro_id: str = "24.04"
    codename: str = "noble"
    kernel: str = "6.8.0-51-generic"
    arch: str = "x86_64"
    python_version: str = "Python 3.12.3"
    extra_users: tuple[str, ...] = ("backup", "deploy")
    base_timestamp: int = 1735600000

    @classmethod
    def from_seed(cls, seed: int, user: str | None = None, host: str | None = None) -> "SessionConfig":
        rng = random.Random(seed)
        chosen_user = user or rng.choice(USERS_POOL)
        chosen_host = host or rng.choice(HOSTS_POOL)
        d_name, d_ver, d_id, codename, kernel = rng.choice(DISTROS)
        extras = tuple(u for u in rng.sample([u for u in USERS_POOL if u != chosen_user], 2))
        ip = f"10.{rng.randint(0, 40)}.{rng.randint(1, 250)}.{rng.randint(10, 240)}"
        mac = ":".join(f"{rng.randint(0, 255):02x}" for _ in range(6))
        py_ver = rng.choice(["Python 3.12.3", "Python 3.10.12", "Python 3.11.9"])
        base_ts = 1730000000 + rng.randint(0, 15000000)
        return cls(
            seed=seed,
            user=chosen_user,
            host=chosen_host,
            ip_addr=ip,
            mac_addr=mac,
            distro_name=d_name,
            distro_version=d_ver,
            distro_id=d_id,
            codename=codename,
            kernel=kernel,
            python_version=py_ver,
            extra_users=extras,
            base_timestamp=base_ts,
        )


@dataclass
class Inode:
    kind: str  # "f", "d", "l"
    mode: int = 0o644
    uid: int = 1000
    gid: int = 1000
    uname: str = "admin"
    gname: str = "admin"
    content: str | None = ""  # None means latent (not yet materialized)
    target: str | None = None  # symlink target
    mtime: int = 1735600000
    origin: str = "seeded"  # seeded | user_created | fabricated | materialized

    @property
    def size(self) -> int:
        if self.kind == "d":
            return 4096
        if self.kind == "l":
            return len((self.target or "").encode("utf-8"))
        if self.content is None:
            return 0
        return len(self.content.encode("utf-8"))

    def mode_string(self) -> str:
        prefix = "d" if self.kind == "d" else ("l" if self.kind == "l" else "-")
        bits = []
        for shift in (6, 3, 0):
            val = (self.mode >> shift) & 7
            bits.append("r" if val & 4 else "-")
            bits.append("w" if val & 2 else "-")
            bits.append("x" if val & 1 else "-")
        return prefix + "".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.kind,
            "mode": self.mode,
            "uid": self.uid,
            "gid": self.gid,
            "uname": self.uname,
            "gname": self.gname,
            "content": self.content,
            "target": self.target,
            "mtime": self.mtime,
            "origin": self.origin,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Inode":
        return cls(
            kind=data["k"],
            mode=int(data["mode"]),
            uid=int(data["uid"]),
            gid=int(data["gid"]),
            uname=data["uname"],
            gname=data["gname"],
            content=data.get("content"),
            target=data.get("target"),
            mtime=int(data.get("mtime", 1735600000)),
            origin=data.get("origin", "seeded"),
        )


def format_ls_date(ts: int) -> str:
    """Deterministic POSIX `ls -l` date stamp without relying on host TZ."""
    # Simple calendar approximation deterministic across hosts
    days = (ts // 86400) % 365
    month = MONTHS[(days // 31) % 12]
    day = (days % 28) + 1
    hour = (ts // 3600) % 24
    minute = (ts // 60) % 60
    return f"{month} {day:2d} {hour:02d}:{minute:02d}"


class ShadowVFS:
    """Absolute-path Linux virtual filesystem with lazy materialization."""

    def __init__(self, config: SessionConfig | None = None, populate_default: bool = True):
        self.config = config or SessionConfig()
        self.rng = random.Random(self.config.seed)
        self.inodes: dict[str, Inode] = {}
        self.clock: int = self.config.base_timestamp + 86400
        self.home_dir = f"/home/{self.config.user}"
        self.cwd = self.home_dir
        self.prev_cwd = self.home_dir
        self.mkdir("/", mode=0o755, uid=0, gid=0, uname="root", gname="root", origin="seeded")
        if populate_default:
            self._populate_ubuntu_scaffold()

    def _next_past_mtime(self) -> int:
        return self.config.base_timestamp - self.rng.randint(3600, 86400 * 90)

    def tick(self, delta: int = 1) -> int:
        self.clock += max(1, delta)
        return self.clock

    def norm_path(self, path: str, base: str | None = None) -> str:
        if not path:
            return base or self.cwd
        if path == "~":
            return self.home_dir
        if path.startswith("~/"):
            path = posixpath.join(self.home_dir, path[2:])
        elif path.startswith("~"):
            slash = path.find("/")
            uname = path[1:] if slash == -1 else path[1:slash]
            rest = "" if slash == -1 else path[slash + 1 :]
            if uname == "root":
                path = posixpath.join("/root", rest) if rest else "/root"
            else:
                path = posixpath.join(f"/home/{uname}", rest) if rest else f"/home/{uname}"
        if not path.startswith("/"):
            path = posixpath.join(self.cwd if base is None else base, path)
        norm = posixpath.normpath(path)
        if not norm.startswith("/"):
            norm = "/" + norm
        # posixpath.normpath("//") returns "//" in Python
        while norm.startswith("//"):
            norm = norm[1:]
        return norm

    def display_cwd(self) -> str:
        if self.cwd == self.home_dir:
            return "~"
        if self.cwd.startswith(self.home_dir + "/"):
            return "~/" + self.cwd[len(self.home_dir) + 1 :]
        return self.cwd

    def exists(self, path: str) -> bool:
        return self.norm_path(path) in self.inodes

    def get(self, path: str) -> Inode | None:
        return self.inodes.get(self.norm_path(path))

    def can_read(self, inode: Inode) -> bool:
        if self.config.uid == 0:
            return True
        if inode.uid == self.config.uid:
            return bool(inode.mode & 0o400)
        if inode.gid == self.config.gid:
            return bool(inode.mode & 0o040)
        return bool(inode.mode & 0o004)

    def can_write(self, inode: Inode) -> bool:
        if self.config.uid == 0:
            return True
        if inode.uid == self.config.uid:
            return bool(inode.mode & 0o200)
        if inode.gid == self.config.gid:
            return bool(inode.mode & 0o020)
        return bool(inode.mode & 0o002)

    def can_exec(self, inode: Inode) -> bool:
        if self.config.uid == 0:
            return True
        if inode.uid == self.config.uid:
            return bool(inode.mode & 0o100)
        if inode.gid == self.config.gid:
            return bool(inode.mode & 0o010)
        return bool(inode.mode & 0o001)

    def mkdir(
        self,
        path: str,
        mode: int = 0o755,
        uid: int | None = None,
        gid: int | None = None,
        uname: str | None = None,
        gname: str | None = None,
        parents: bool = True,
        origin: str = "user_created",
    ) -> None:
        norm = self.norm_path(path)
        if norm in self.inodes:
            return
        if parents and norm != "/":
            parent = posixpath.dirname(norm)
            if parent and parent not in self.inodes:
                self.mkdir(
                    parent,
                    mode=mode,
                    uid=uid,
                    gid=gid,
                    uname=uname,
                    gname=gname,
                    parents=True,
                    origin=origin,
                )
        u = self.config.uid if uid is None else uid
        g = self.config.gid if gid is None else gid
        un = self.config.user if uname is None else uname
        gn = self.config.user if gname is None else gname
        ts = self._next_past_mtime() if origin == "seeded" else self.tick()
        self.inodes[norm] = Inode(
            kind="d", mode=mode, uid=u, gid=g, uname=un, gname=gn, content="", mtime=ts, origin=origin
        )

    def write_file(
        self,
        path: str,
        content: str | None,
        mode: int = 0o644,
        uid: int | None = None,
        gid: int | None = None,
        uname: str | None = None,
        gname: str | None = None,
        origin: str = "user_created",
        mtime: int | None = None,
    ) -> None:
        norm = self.norm_path(path)
        parent = posixpath.dirname(norm)
        if parent and parent not in self.inodes:
            self.mkdir(parent, uid=uid, gid=gid, uname=uname, gname=gname, parents=True, origin=origin)
        u = self.config.uid if uid is None else uid
        g = self.config.gid if gid is None else gid
        un = self.config.user if uname is None else uname
        gn = self.config.user if gname is None else gname
        ts = mtime if mtime is not None else (self._next_past_mtime() if origin == "seeded" else self.tick())
        self.inodes[norm] = Inode(
            kind="f", mode=mode, uid=u, gid=g, uname=un, gname=gn, content=content, mtime=ts, origin=origin
        )

    def commit_fabricated_file(self, path: str, content: str, mode: int = 0o644) -> None:
        """Lazily commit a model-invented file so future turns verify against it."""
        norm = self.norm_path(path)
        parent = posixpath.dirname(norm)
        if parent and parent not in self.inodes:
            self.mkdir(parent, parents=True, origin="fabricated")
        existing = self.inodes.get(norm)
        if existing and existing.kind == "f":
            existing.content = content
            existing.origin = "fabricated"
            return
        is_sys = norm.startswith(("/etc/", "/var/", "/usr/", "/opt/", "/proc/"))
        self.write_file(
            norm,
            content,
            mode=mode,
            uid=0 if is_sys else self.config.uid,
            gid=0 if is_sys else self.config.gid,
            uname="root" if is_sys else self.config.user,
            gname="root" if is_sys else self.config.user,
            origin="fabricated",
            mtime=self._next_past_mtime(),
        )

    def children(self, dir_path: str, include_hidden: bool = False) -> list[str]:
        norm = self.norm_path(dir_path)
        prefix = "/" if norm == "/" else norm + "/"
        out: list[str] = []
        for p in self.inodes:
            if p == norm or not p.startswith(prefix):
                continue
            rest = p[len(prefix) :]
            if "/" in rest:
                continue
            if not include_hidden and rest.startswith("."):
                continue
            out.append(rest)
        return sorted(out)

    def remove(self, path: str, recursive: bool = False) -> bool:
        norm = self.norm_path(path)
        if norm not in self.inodes or norm == "/":
            return False
        inode = self.inodes[norm]
        if inode.kind == "d" and not recursive:
            return False
        if inode.kind == "d":
            prefix = norm + "/"
            for p in [k for k in self.inodes if k == norm or k.startswith(prefix)]:
                del self.inodes[p]
        else:
            del self.inodes[norm]
        return True

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "cwd": self.cwd,
            "prev_cwd": self.prev_cwd,
            "clock": self.clock,
            "inodes": {p: self.inodes[p].to_dict() for p in sorted(self.inodes)},
        }

    def restore_dict(self, snap: dict[str, Any]) -> None:
        self.cwd = snap["cwd"]
        self.prev_cwd = snap["prev_cwd"]
        self.clock = int(snap["clock"])
        self.inodes = {p: Inode.from_dict(d) for p, d in snap["inodes"].items()}

    def snapshot_hash(self) -> str:
        payload = json.dumps(self.snapshot_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _populate_ubuntu_scaffold(self) -> None:
        cfg = self.config
        root_dirs = [
            "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64",
            "/media", "/mnt", "/opt", "/proc", "/root", "/run", "/sbin",
            "/srv", "/sys", "/tmp", "/usr", "/usr/bin", "/usr/local",
            "/usr/local/bin", "/var", "/var/log", "/var/tmp", "/var/lib",
            "/var/spool", "/var/spool/cron", "/var/spool/cron/crontabs",
            "/var/mail", "/var/backups", "/var/cache", "/etc/ssh",
        ]
        for d in root_dirs:
            mode = 0o700 if d == "/root" else (0o1777 if d in ("/tmp", "/var/tmp") else 0o755)
            self.mkdir(d, mode=mode, uid=0, gid=0, uname="root", gname="root", origin="seeded")

        # Home directories for main user + extra users (consistent with /etc/passwd)
        all_users = [cfg.user] + list(cfg.extra_users)
        for idx, u in enumerate(all_users):
            uid = 1000 + idx
            self.mkdir(f"/home/{u}", mode=0o755, uid=uid, gid=uid, uname=u, gname=u, origin="seeded")

        # Main user realistic home files
        self.mkdir(f"{self.home_dir}/Documents", origin="seeded")
        self.mkdir(f"{self.home_dir}/scripts", origin="seeded")
        self.write_file(
            f"{self.home_dir}/.bashrc",
            "# ~/.bashrc: executed by bash(1) for non-login shells.\n"
            "export PATH=\"$HOME/.local/bin:$PATH\"\n"
            "alias ll='ls -alF'\n",
            origin="seeded",
        )
        self.write_file(
            f"{self.home_dir}/.bash_history",
            "ls -la\nwhoami\nuptime\ndf -h\n",
            mode=0o600,
            origin="seeded",
        )
        self.write_file(
            f"{self.home_dir}/README.txt",
            f"Server notes for {cfg.host}.\nRun scripts/check_health.sh before maintenance.\n",
            origin="seeded",
        )
        self.write_file(
            f"{self.home_dir}/scripts/check_health.sh",
            "#!/usr/bin/env bash\nuptime\ndf -h /\n",
            mode=0o755,
            origin="seeded",
        )

        # /etc/passwd consistent with /home
        passwd_lines = [
            "root:x:0:0:root:/root:/bin/bash",
            "daemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin",
            "bin:x:2:2:bin:/bin:/usr/sbin/nologin",
            "sys:x:3:3:sys:/dev:/usr/sbin/nologin",
            "www-data:x:33:33:www-data:/var/www:/usr/sbin/nologin",
            "sshd:x:108:65534::/run/sshd:/usr/sbin/nologin",
            "systemd-network:x:998:998:systemd Network Management:/:/usr/sbin/nologin",
            "syslog:x:104:110::/home/syslog:/usr/sbin/nologin",
        ]
        for idx, u in enumerate(all_users):
            uid = 1000 + idx
            passwd_lines.append(f"{u}:x:{uid}:{uid}:{u.capitalize()},,,:/home/{u}:/bin/bash")
        self.write_file(
            "/etc/passwd",
            "\n".join(passwd_lines) + "\n",
            mode=0o644, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/etc/shadow",
            "root:*:19900:0:99999:7:::\n"
            f"{cfg.user}:$6$rounds=5000$saltsalt$hashedpasswordplaceholder:19920:0:99999:7:::\n",
            mode=0o640, uid=0, gid=42, uname="root", gname="shadow", origin="seeded",
        )
        self.write_file(
            "/etc/hostname", f"{cfg.host}\n",
            mode=0o644, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/etc/hosts",
            f"127.0.0.1 localhost\n127.0.1.1 {cfg.host}\n::1 localhost ip6-localhost ip6-loopback\n",
            mode=0o644, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/etc/os-release",
            f'PRETTY_NAME="{cfg.distro_name} {cfg.distro_version}"\n'
            f'NAME="{cfg.distro_name}"\n'
            f'VERSION_ID="{cfg.distro_id}"\n'
            f'VERSION="{cfg.distro_version}"\n'
            f'VERSION_CODENAME={cfg.codename}\n'
            f'ID=ubuntu\nID_LIKE=debian\n'
            f'UBUNTU_CODENAME={cfg.codename}\n',
            mode=0o644, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/etc/group",
            f"root:x:0:\nshadow:x:42:\n{cfg.user}:x:{cfg.gid}:\n",
            mode=0o644, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/proc/version",
            f"Linux version {cfg.kernel} (buildd@lcy02-amd64-042) (x86_64-linux-gnu-gcc-13) #52-Ubuntu SMP PREEMPT_DYNAMIC\n",
            mode=0o444, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/proc/cpuinfo",
            "processor\t: 0\nvendor_id\t: GenuineIntel\nmodel name\t: Intel(R) Xeon(R) CPU @ 2.30GHz\ncpu MHz\t\t: 2300.000\ncache size\t: 46080 KB\n",
            mode=0o444, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/proc/meminfo",
            "MemTotal:        4018432 kB\nMemFree:         1842100 kB\nMemAvailable:    2910420 kB\nBuffers:          184320 kB\nCached:           912640 kB\n",
            mode=0o444, uid=0, gid=0, uname="root", gname="root", origin="seeded",
        )
        self.write_file(
            "/var/log/auth.log",
            f"Dec 30 09:14:02 {cfg.host} sshd[812]: Server listening on 0.0.0.0 port 22.\n"
            f"Dec 30 11:02:19 {cfg.host} sshd[1420]: Accepted publickey for {cfg.user} from 10.0.0.5 port 51204 ssh2\n",
            mode=0o640, uid=0, gid=4, uname="root", gname="adm", origin="seeded",
        )
        self.write_file(
            "/var/log/syslog",
            f"Dec 30 09:14:01 {cfg.host} systemd[1]: Started OpenBSD Secure Shell server.\n"
            f"Dec 30 10:00:01 {cfg.host} CRON[1104]: (root) CMD (   cd / && run-parts --report /etc/cron.hourly)\n",
            mode=0o644, uid=0, gid=4, uname="root", gname="adm", origin="seeded",
        )
        self.write_file(
            f"/var/mail/{cfg.user}",
            "",
            mode=0o600, uid=cfg.uid, gid=cfg.gid, uname=cfg.user, gname="mail", origin="seeded",
        )
        self.write_file(
            f"/var/spool/cron/crontabs/{cfg.user}",
            f"# Edit this file to introduce tasks to be run by cron.\n0 4 * * * {self.home_dir}/scripts/check_health.sh >> /tmp/health.log 2>&1\n",
            mode=0o600, uid=cfg.uid, gid=cfg.gid, uname=cfg.user, gname="crontab", origin="seeded",
        )
