"""bwrap isolation for candidate code, substituted into upstream engine/executor.py.

The upstream Interpreter keeps its slot logic, path rewrites, timeouts and error mapping; only the
process launch changes: `engine.executor.subprocess` is replaced by a shim whose Popen rewrites
`[python, runfile_N.py]` into a bwrap argv. No fallback: if bwrap is missing or a command is not a
runfile launch, we raise (fail closed).

Isolation properties (see tests): empty tmpfs /home and /tmp (no ~/.kaggle, no main tree, no labels,
no other runs), network namespace unshared, pid/ipc/uts/user namespaces unshared, /usr read-only,
env cleared (CUDA_VISIBLE_DEVICES empty, no /dev GPU nodes), the process group is killed on timeout.
Honest limit: bwrap is not a defence against kernel exploits.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import types
from dataclasses import dataclass, field, replace
from pathlib import Path


class SandboxUnavailable(RuntimeError):
    pass


class SandboxViolation(RuntimeError):
    pass


@dataclass
class SandboxConfig:
    python: str                                   # interpreter used inside the sandbox
    ro_prefixes: list[Path]                       # interpreter venv(s), read-only
    workspace: Path                               # engine workspace (cwd of the candidate)
    ro_dirs: list[Path] = field(default_factory=list)   # declared inputs, read-only
    rw_dirs: list[Path] = field(default_factory=list)   # the only writable host dirs
    cpus: int = 1
    max_output_chars: int = 200_000
    bwrap: str = "bwrap"
    cpu_seconds: int | None = None                # prlimit --cpu (None = off)
    fsize_bytes: int | None = 512 * 1024 * 1024
    extra_ro: list[Path] = field(default_factory=list)  # e.g. /etc/alternatives if a venv needs it
    input_mount: tuple[Path, Path] | None = None


_SYSTEM_SYMLINKS = (("usr/bin", "/bin"), ("usr/lib", "/lib"), ("usr/lib64", "/lib64"), ("usr/sbin", "/sbin"))


def build_argv(cfg: SandboxConfig, runfile: str | os.PathLike) -> list[str]:
    runfile = str(runfile)
    a = [cfg.bwrap, "--die-with-parent", "--unshare-all", "--new-session", "--clearenv",
         "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/home", "--tmpfs", "/tmp",
         "--ro-bind", "/usr", "/usr"]
    for target, link in _SYSTEM_SYMLINKS:
        if os.path.islink(link):
            a += ["--symlink", target, link]
    if os.path.exists("/etc/ld.so.cache"):
        a += ["--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    for p in [*cfg.ro_prefixes, *cfg.ro_dirs, *cfg.extra_ro]:
        a += ["--ro-bind", str(p), str(p)]
    if cfg.input_mount:
        a += ["--ro-bind", *map(str, cfg.input_mount)]
    for p in cfg.rw_dirs:
        a += ["--bind", str(p), str(p)]
    a += ["--ro-bind", runfile, runfile]
    a += ["--remount-ro", "/home"]          # tmpfs root of the host paths: nothing else is writable
    env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": str(cfg.cpus), "OPENBLAS_NUM_THREADS": str(cfg.cpus),
           "PYTHONHASHSEED": "0", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for k, v in env.items():
        a += ["--setenv", k, v]
    a += ["--chdir", str(cfg.workspace)]
    if os.path.exists("/usr/bin/prlimit") and (cfg.cpu_seconds or cfg.fsize_bytes):
        a.append("/usr/bin/prlimit")
        if cfg.cpu_seconds:
            a.append(f"--cpu={int(cfg.cpu_seconds)}")
        if cfg.fsize_bytes:
            a.append(f"--fsize={int(cfg.fsize_bytes)}")
        a.append("--nofile=1024")
        a.append("--")
    a += [cfg.python, runfile]
    return a


def check_available(cfg: SandboxConfig) -> None:
    """Fail closed: bwrap must exist and a trivial isolated command must run."""
    if shutil.which(cfg.bwrap) is None and not os.path.exists(cfg.bwrap):
        raise SandboxUnavailable("bwrap not found")
    p = subprocess.run([cfg.bwrap, "--die-with-parent", "--unshare-all", "--ro-bind", "/usr", "/usr",
                        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
                        "--symlink", "usr/lib64", "/lib64", "/usr/bin/true"],
                       capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
        raise SandboxUnavailable(f"bwrap probe failed rc={p.returncode}: {p.stderr[-300:]}")


def _truncate(s: str | None, n: int) -> str | None:
    if s is None or len(s) <= n:
        return s
    return s[:n // 2] + f"\n...[truncated {len(s) - n} chars]...\n" + s[-n // 2:]


def make_popen(cfg: SandboxConfig):
    """Popen class bound to `cfg`; accepts exactly the launch the upstream executor performs."""

    class SandboxedPopen(subprocess.Popen):
        def __init__(self, cmd, cwd=None, stdout=None, stderr=None, text=None, bufsize=-1,
                     env=None, **kw):
            if (not isinstance(cmd, (list, tuple)) or len(cmd) != 2 or cmd[0] != sys.executable
                    or not str(cmd[1]).endswith(".py")):
                raise SandboxViolation(f"refusing to launch outside the sandbox: {cmd!r}")
            box = cfg
            if cwd is not None and Path(cwd).resolve() != Path(cfg.workspace).resolve():
                child = Path(cwd).resolve()
                if child.parent != cfg.workspace / "candidate-workspaces" or Path(cmd[1]).parent != child:
                    raise SandboxViolation(f"unexpected cwd {cwd!r}")
                box = replace(cfg, workspace=child, ro_dirs=[],
                              input_mount=(cfg.workspace / "input", child / "input"),
                              rw_dirs=[child / "working", child / "submission"])
            if kw.get("shell"):
                raise SandboxViolation("shell=True is not allowed")
            check_available_cached(cfg)
            super().__init__(build_argv(box, cmd[1]), cwd=str(box.workspace), stdout=stdout,
                             stderr=stderr, text=text, bufsize=bufsize, env={"PATH": "/usr/bin:/bin"},
                             start_new_session=True)

        # the whole process group (bwrap + children) is signalled, not only bwrap
        def send_signal(self, sig):
            try:
                os.killpg(self.pid, sig)
            except ProcessLookupError:
                pass

        def terminate(self):
            self.send_signal(signal.SIGTERM)

        def kill(self):
            self.send_signal(signal.SIGKILL)

        def communicate(self, input=None, timeout=None):
            out, err = super().communicate(input=input, timeout=timeout)
            return _truncate(out, cfg.max_output_chars), _truncate(err, cfg.max_output_chars)

    return SandboxedPopen


_checked: set[int] = set()


def check_available_cached(cfg: SandboxConfig) -> None:
    if id(cfg) not in _checked:
        check_available(cfg)
        _checked.add(id(cfg))


def make_subprocess_shim(cfg: SandboxConfig):
    """Object that stands in for the `subprocess` module inside engine.executor only."""
    return types.SimpleNamespace(Popen=make_popen(cfg), PIPE=subprocess.PIPE,
                                 TimeoutExpired=subprocess.TimeoutExpired)


def install_sandbox(cfg: SandboxConfig):
    """Substitute the process launch in the upstream executor module (module-global only)."""
    check_available(cfg)
    import engine.executor as ex
    ex.subprocess = make_subprocess_shim(cfg)
    return ex


def run_in_sandbox(cfg: SandboxConfig, runfile: str | os.PathLike, timeout: float):
    """Helper for tests and probes: returns (returncode, stdout, stderr, timed_out)."""
    proc = make_popen(cfg)([sys.executable, str(runfile)], cwd=str(cfg.workspace), stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, text=True)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err, False
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return proc.returncode, out, err, True
