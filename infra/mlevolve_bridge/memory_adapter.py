"""Embedding models for upstream GlobalMemoryLayer, without downloads or sentence_transformers.

`hash:<dim>`  deterministic hashing embedder (tests, lexical only; blake2b token buckets, L2-normalised).
`bge:<path>`  adapter for the local bge-base model via a helper subprocess in the project venv
              (bge_helper.py, CPU). Provided but NOT exercised by the tests against the real model.
Upstream builds `EmbeddingModel(model_type="local", model_name=<memory_embedding_model_path>, device=..)`;
`install_embedding(path_spec)` swaps the class bound in agents.memory.global_memory.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def hash_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in _TOKEN.findall(t.lower()):
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            v = int.from_bytes(h, "little")
            out[i, v % dim] += 1.0 if (v >> 63) & 1 else -1.0
        n = np.linalg.norm(out[i])
        if n > 0:
            out[i] /= n
    return out


def _base():
    from agents.memory.embedding_models import EmbeddingModel
    return EmbeddingModel


def make_hash_class():
    Base = _base()

    class HashEmbedding(Base):
        def __init__(self, model_type="local", model_name="hash:256", device=None, **kw):
            dim = int(str(model_name).split(":", 1)[1]) if ":" in str(model_name) else 256
            super().__init__(model_type="custom", model_name=str(model_name), dimension=dim, device="cpu")

        def encode(self, texts, show_progress_bar: bool = False):
            return hash_embed(list(texts), self.dimension)

    return HashEmbedding


def make_bge_class(project_python: str, helper: str | None = None, extra_args: list[str] | None = None,
                   dimension: int = 768):
    """Persistent helper process (JSON lines, base64 float32). Lazy: nothing starts until encode()."""
    Base = _base()
    helper_path = helper or str(Path(__file__).with_name("bge_helper.py"))

    class BgeSubprocessEmbedding(Base):
        def __init__(self, model_type="local", model_name="", device=None, **kw):
            path = str(model_name).split(":", 1)[1] if str(model_name).startswith("bge:") else str(model_name)
            super().__init__(model_type="custom", model_name=path, dimension=dimension, device="cpu")
            self._proc = None
            self._lock = threading.Lock()

        def helper_argv(self) -> list[str]:
            return [project_python, "-I", helper_path, "--model", self.model_name, *(extra_args or [])]

        def _start(self):
            self._proc = subprocess.Popen(self.helper_argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True, bufsize=1)

        def encode(self, texts, show_progress_bar: bool = False):
            with self._lock:
                if self._proc is None or self._proc.poll() is not None:
                    self._start()
                self._proc.stdin.write(json.dumps({"texts": list(texts)}) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    raise RuntimeError("bge helper died")
                msg = json.loads(line)
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                arr = np.frombuffer(base64.b64decode(msg["emb_b64"]), dtype=np.float32)
                return arr.reshape(msg["shape"]).copy()

        def close(self):
            if self._proc and self._proc.poll() is None:
                self._proc.stdin.close()
                self._proc.wait(timeout=10)

    return BgeSubprocessEmbedding


def install_embedding(spec: str, project_python: str | None = None):
    """Bind the embedder class used by upstream global memory. spec: 'hash:256' | 'bge:<path>'."""
    import agents.memory.global_memory as gm
    if spec.startswith("hash:"):
        cls = make_hash_class()
    elif spec.startswith("bge:"):
        if not project_python:
            raise ValueError("bge embedder needs project_python")
        cls = make_bge_class(project_python)
    else:
        raise ValueError(f"unsupported memory embedding spec {spec!r}")
    gm.EmbeddingModel = cls
    return cls
