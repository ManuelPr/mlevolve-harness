"""Synthetic OOF-like task for the MLEvolve bridge tests (fixed seed, no real data).

Layout produced by build_task():
  <out>/task/            visible to candidates (bound read-only into the sandbox)
      description.md, dev.npz (members m0..m3 + y + groups), score_members.npz (members + ids),
      sample_submission.csv
  <out>/evaluator/       NEVER bound into the sandbox, read only by frozen_eval.py
      score_labels.npy, score_ids.npy, meta.json
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

N_ROWS = 900
N_CLASSES = 6
N_MEMBERS = 4
GROUP_SIZE = 5
N_DEV_GROUPS = 120  # 120 * 5 = 600 dev rows, 60 groups = 300 score rows
# signal strength and noise scale per member (member 3 is almost pure noise but loud)
SIGNAL = (1.6, 1.2, 0.8, 0.1)
NOISE = (1.0, 1.0, 1.0, 3.0)
GROUP_NOISE = 0.8

DESCRIPTION = """# Synthetic ensembling task

Goal: predict the class (0..5) of each row in `input/score_members.npz`.
Metric: balanced accuracy (higher is better).

Files in `./input/`:
- `dev.npz`: arrays `m0..m3` (n_dev x 6 logits of four base models), `y` (labels), `groups` (prompt-like group id).
- `score_members.npz`: arrays `m0..m3` (n_score x 6 logits) and `ids`. No labels are provided.
- `sample_submission.csv`: columns `id,label`.

Write `./submission/submission.csv` with columns `id,label` (one integer label 0..5 per score row, same ids).
You may fit anything on the dev rows. Keep groups intact when validating on dev (use `groups`).
Print `Final Validation Score: <balanced accuracy on a held-out part of dev>` as the last line.
Constraints: CPU only, no network, numpy/pandas/scikit-learn only, runtime under two minutes.
"""


def build_task(out_dir: str | os.PathLike, seed: int = 0) -> dict:
    out = Path(out_dir)
    task, ev = out / "task", out / "evaluator"
    task.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_groups = N_ROWS // GROUP_SIZE
    groups = np.repeat(np.arange(n_groups), GROUP_SIZE)
    y = rng.integers(0, N_CLASSES, size=N_ROWS)
    members = []
    for k in range(N_MEMBERS):
        logits = rng.normal(0, NOISE[k], size=(N_ROWS, N_CLASSES))
        logits += GROUP_NOISE * rng.normal(0, 1, size=(n_groups, N_CLASSES))[groups]
        logits[np.arange(N_ROWS), y] += SIGNAL[k]
        members.append(logits.astype(np.float32))
    perm = rng.permutation(n_groups)
    dev_groups = set(perm[:N_DEV_GROUPS].tolist())
    dev_mask = np.array([g in dev_groups for g in groups])
    sc_mask = ~dev_mask
    np.savez(task / "dev.npz", y=y[dev_mask], groups=groups[dev_mask],
             **{f"m{k}": members[k][dev_mask] for k in range(N_MEMBERS)})
    ids = np.arange(int(sc_mask.sum()))
    np.savez(task / "score_members.npz", ids=ids,
             **{f"m{k}": members[k][sc_mask] for k in range(N_MEMBERS)})
    (task / "description.md").write_text(DESCRIPTION, encoding="utf-8")
    (task / "sample_submission.csv").write_text(
        "id,label\n" + "".join(f"{i},0\n" for i in ids), encoding="utf-8")
    np.save(ev / "score_labels.npy", y[sc_mask].astype(np.int64))
    np.save(ev / "score_ids.npy", ids.astype(np.int64))
    meta = {"seed": seed, "n_rows": N_ROWS, "n_dev": int(dev_mask.sum()), "n_score": int(sc_mask.sum()),
            "n_classes": N_CLASSES, "metric": "balanced_accuracy", "evaluator_version": "synthetic-1"}
    (ev / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"task_dir": str(task), "evaluator_dir": str(ev), **meta}


if __name__ == "__main__":
    import sys
    print(json.dumps(build_task(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)))
