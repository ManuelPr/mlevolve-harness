"""Scripted candidate programs for the mock backend (synthetic task). Plain strings, no LLM.

Scenarios:
  default  draft (uniform softmax average) -> improve (no-op refactor, same score) -> improve (dev-accuracy weights)
  debug    draft (crashes: KeyError) -> debug (fixed) -> improve (dev-accuracy weights)
"""
from __future__ import annotations

_HEAD = '''import numpy as np
import pandas as pd

dev = np.load("./input/dev.npz")
sc = np.load("./input/score_members.npz")
K = 4
'''

_COMMON = '''
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def balanced_accuracy(y, p, n=6):
    return float(np.mean([(p[y == c] == c).mean() for c in range(n) if (y == c).any()]))

groups = dev["groups"]
ug = np.unique(groups)
hold = np.isin(groups, ug[int(0.8 * len(ug)):])      # group-aware hold-out on dev
y = dev[%(ykey)s]
'''

_TAIL = '''
score_prob = sum(w[k] * softmax(sc[f"m{k}"]) for k in range(K))
pd.DataFrame({"id": sc["ids"], "label": score_prob.argmax(1)}).to_csv("./submission/submission.csv", index=False)
print(f"Final Validation Score: {val:.4f}")
'''


def _script(comment: str, weights_code: str, ykey: str = '"y"') -> str:
    return (f"# {comment}\n" + _HEAD + (_COMMON % {"ykey": ykey}) + weights_code + "\n"
            "val_prob = sum(w[k] * softmax(dev[f\"m{k}\"][hold]) for k in range(K))\n"
            "val = balanced_accuracy(y[hold], val_prob.argmax(1))\n" + _TAIL)


UNIFORM = "w = [1.0] * K\n"
WEIGHTED = ('accs = [balanced_accuracy(y[~hold], dev[f"m{k}"][~hold].argmax(1)) for k in range(K)]\n'
            "w = [max(a - 1.0 / 6.0, 0.0) for a in accs]\n")


def script(kind: str) -> tuple[str, str]:
    if kind == "uniform":
        return ("Uniform average of the four members' softmax probabilities.",
                _script("approach: uniform average of softmax probabilities of the four members", UNIFORM))
    if kind == "noop":
        return ("Refactor only: identical blend, extra comments.",
                _script("approach: uniform average of softmax probabilities (refactored, no behaviour change)", UNIFORM))
    if kind == "weighted":
        return ("Weight each member by its dev accuracy above chance.",
                _script("approach: weight members by dev balanced accuracy above chance, drop weak members", WEIGHTED))
    if kind == "buggy":
        return ("Uniform average (first attempt).",
                _script("approach: uniform average of softmax probabilities", UNIFORM, ykey='"labels"'))
    if kind == "fixed":
        return ("Fix: the label array is called y, not labels.",
                _script("approach: uniform average of softmax probabilities, fixed label key", UNIFORM))
    raise KeyError(kind)


_SCENARIOS = {
    "default": {"draft": ["uniform"], "improve": ["noop", "weighted"], "debug": ["fixed"]},
    "debug": {"draft": ["buggy"], "debug": ["fixed"], "improve": ["weighted"]},
}


def scripts(scenario: str, stage: str, n: int) -> tuple[str, str]:
    seq = _SCENARIOS[scenario][stage]
    return script(seq[min(n, len(seq)) - 1])
