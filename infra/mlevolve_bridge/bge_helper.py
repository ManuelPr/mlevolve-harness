"""Helper process for the bge adapter: reads JSON lines {"texts": [...]}, answers
{"emb_b64": base64 float32, "shape": [n, d]}. Runs in the project venv (CPU only).
`--fake` skips the model (hash embedder) so the protocol is testable without weights."""
import argparse
import base64
import hashlib
import json
import re
import sys

import numpy as np


def _fake(texts, dim=16):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[A-Za-z0-9_]+", t.lower()):
            out[i, int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little") % dim] += 1
        n = np.linalg.norm(out[i])
        out[i] /= n if n else 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    enc = _fake
    if not a.fake:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        mod = AutoModel.from_pretrained(a.model).to("cpu").eval()

        def enc(texts):
            with torch.no_grad():
                b = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
                h = mod(**b).last_hidden_state[:, 0]          # bge: CLS pooling
                h = torch.nn.functional.normalize(h, dim=-1)
            return h.numpy().astype(np.float32)
    for line in sys.stdin:
        try:
            texts = json.loads(line)["texts"]
            e = np.ascontiguousarray(enc(texts), dtype=np.float32)
            print(json.dumps({"emb_b64": base64.b64encode(e.tobytes()).decode(), "shape": list(e.shape)}), flush=True)
        except Exception as ex:  # report, keep serving
            print(json.dumps({"error": repr(ex)}), flush=True)


if __name__ == "__main__":
    main()
