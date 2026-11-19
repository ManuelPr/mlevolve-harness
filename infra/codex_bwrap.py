"""Start native Codex with a private staged home and a read-only Codex workspace policy."""
import json
import os
from pathlib import Path
import shutil


def stage_home(home, model, effort):
    source = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
    config = Path(home) / ".codex"
    config.mkdir(mode=0o700)
    credentials = config / "auth.json"
    with source.open("rb") as src, os.fdopen(os.open(credentials, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
                                           "wb") as dst:
        shutil.copyfileobj(src, dst)
    lines = ['cli_auth_credentials_store = "file"']
    lines += [f"model = {json.dumps(model)}"] if model else []
    lines += [f"model_reasoning_effort = {json.dumps(effort)}"] if effort else []
    (config / "config.toml").write_text("\n".join(lines) + "\n")


def native_binary(command):
    path = shutil.which(command)
    if path:
        binary = Path(path).resolve()
        with binary.open("rb") as handle:
            if handle.read(4) == b"\x7fELF":
                return str(binary)
    raise RuntimeError("set MLEVOLVE_CODEX_BINARY to the absolute path of the native Linux Codex binary")


def wrap(argv, workspace, home, io):
    binary = native_binary(argv[0])
    isolated_home = "/home/mlevolve-worker"
    args = ["bwrap", "--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-uts",
            "--unshare-cgroup-try", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for name in ("bin", "lib", "lib64", "sbin"):
        if Path("/" + name).is_symlink():
            args += ["--symlink", f"usr/{name}", "/" + name]
        elif Path("/" + name).is_dir():
            args += ["--ro-bind", "/" + name, "/" + name]
    for path in ("/etc/ssl/certs", "/etc/pki", "/etc/resolv.conf", "/etc/hosts", "/etc/ld.so.cache"):
        args += ["--ro-bind-try", path, path]
    args += ["--bind", home, isolated_home, "--ro-bind", binary, "/opt/mlevolve/codex",
             "--ro-bind", workspace, workspace, "--bind", io, io,
             "--setenv", "HOME", isolated_home, "--setenv", "CODEX_HOME", isolated_home + "/.codex",
             "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "LANG", "C.UTF-8",
             "--chdir", workspace, "--", "/opt/mlevolve/codex"]
    return args + list(argv[1:])
