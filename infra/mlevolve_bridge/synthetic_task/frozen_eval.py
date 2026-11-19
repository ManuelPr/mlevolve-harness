"""Frozen synthetic evaluator. Runs OUTSIDE the sandbox as its own process (python -I).

Treats the candidate submission as untrusted data: size cap, csv module only, exact id set,
label range check. Never imports or executes anything from the candidate. Writes a JSON verdict.
Usage: frozen_eval.py --eval-dir DIR --submission CSV --out JSON
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

MAX_BYTES = 1_000_000
VERSION = "synthetic-1"


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    recalls = []
    for c in range(n_classes):
        m = y_true == c
        if m.any():
            recalls.append(float((y_pred[m] == c).mean()))
    return float(np.mean(recalls))


def evaluate(eval_dir: str, submission: str) -> dict:
    res = {"ok": False, "metric": None, "maximize": True, "n_rows": 0, "errors": [],
           "submission_sha256": None, "evaluator_version": VERSION}
    try:
        meta = json.load(open(os.path.join(eval_dir, "meta.json")))
        labels = np.load(os.path.join(eval_dir, "score_labels.npy"), allow_pickle=False)
        ids = np.load(os.path.join(eval_dir, "score_ids.npy"), allow_pickle=False)
        if not os.path.isfile(submission):
            res["errors"].append("submission file not found")
            return res
        size = os.path.getsize(submission)
        if size > MAX_BYTES:
            res["errors"].append(f"submission too large ({size} bytes)")
            return res
        raw = open(submission, "rb").read()
        res["submission_sha256"] = hashlib.sha256(raw).hexdigest()
        rows = list(csv.reader(raw.decode("utf-8", errors="strict").splitlines()))
        if not rows or [c.strip() for c in rows[0]] != ["id", "label"]:
            res["errors"].append("header must be exactly: id,label")
            return res
        body = rows[1:]
        res["n_rows"] = len(body)
        if len(body) != len(ids):
            res["errors"].append(f"expected {len(ids)} rows, got {len(body)}")
            return res
        got_ids, preds = [], []
        for r in body:
            if len(r) != 2:
                res["errors"].append("malformed row")
                return res
            try:
                got_ids.append(int(r[0]))
                v = float(r[1])
            except ValueError:
                res["errors"].append("non-numeric id or label")
                return res
            if not math.isfinite(v) or v != int(v) or not 0 <= int(v) < meta["n_classes"]:
                res["errors"].append("label must be an integer in 0..%d" % (meta["n_classes"] - 1))
                return res
            preds.append(int(v))
        if sorted(got_ids) != sorted(ids.tolist()) or len(set(got_ids)) != len(got_ids):
            res["errors"].append("ids do not match the expected id set")
            return res
        order = {i: k for k, i in enumerate(ids.tolist())}
        pred = np.zeros(len(ids), dtype=np.int64)
        for i, p in zip(got_ids, preds):
            pred[order[i]] = p
        res["metric"] = balanced_accuracy(labels, pred, meta["n_classes"])
        res["ok"] = True
    except Exception as e:  # fail closed: any parser problem is a rejection
        res["errors"].append(f"{type(e).__name__}: {e}")
        res["ok"] = False
        res["metric"] = None
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--submission", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = evaluate(a.eval_dir, a.submission)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
