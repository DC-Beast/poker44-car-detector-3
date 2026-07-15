"""Feature composition for miner #03 — action-type ratio / line-texture view.

Distinct model identity: this miner is a purely *behavioral-ratio* reading of a
chunk. It ignores bet-sizing geometry and stack depth entirely and instead
describes *how a player distributes their decisions*: the per-hand fold / check
/ call / bet / raise mix (mean + dispersion across the hands of a chunk), how
noisy that mix is (action entropy), how aggressive it is, and how deep the hand
lines run. It then adds a chunk-pooled action distribution and two line-texture
transition ratios (aggression persistence, and how often passive lines flip to
aggression). Bots tend to run flatter, lower-entropy, more mechanically
persistent decision distributions than humans do -- signals a linear logistic
model reads directly once the columns are standardized.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from poker44.detector import primitives as P

FEATURE_VERSION = "m03-logreg-ratios-1"

# Per-hand signals summarized as mean + std across the hands of a chunk.
_MEANSTD_SIGNALS = [
    "r_fold", "r_check", "r_call", "r_bet", "r_raise",
    "aggression", "action_entropy", "n_streets", "n_actions",
]
_STATS = ("mean", "std")

# Chunk-pooled action distribution (over every action in the chunk) + entropy.
_POOLED = ["pool_fold", "pool_check", "pool_call", "pool_bet", "pool_raise", "pool_entropy"]

# Line-texture transition ratios computed over pooled action bigrams.
_TRANS = ["trans_aggr_persist", "trans_passive_to_aggr"]

_AGGR = frozenset({"bet", "raise"})
_PASSIVE = frozenset({"fold", "check", "call"})


def feature_names() -> List[str]:
    names: List[str] = []
    for sig in _MEANSTD_SIGNALS:
        for stat in _STATS:
            names.append(f"{sig}_{stat}")
    names.extend(_POOLED)
    names.extend(_TRANS)
    names.append("n_hands")
    return names


def _pooled_ratios(chunk: List[Dict[str, Any]]) -> List[float]:
    counts: Counter = Counter()
    for hand in chunk:
        counts.update(P.action_type(a) for a in P.actions_of(hand))
    total = max(1, sum(counts.get(t, 0) for t in P.ACTION_TYPES))
    ratios = [counts.get(t, 0) / total for t in P.ACTION_TYPES]
    ratios.append(P.entropy([counts.get(t, 0) for t in P.ACTION_TYPES]))
    return ratios


def _transition_ratios(chunk: List[Dict[str, Any]]) -> List[float]:
    bigrams: Counter = Counter()
    for hand in chunk:
        bigrams.update(P.action_bigrams(hand))
    from_aggr = sum(c for (a, _b), c in bigrams.items() if a in _AGGR)
    aggr_persist = (
        sum(c for (a, b), c in bigrams.items() if a in _AGGR and b in _AGGR) / from_aggr
        if from_aggr else 0.0
    )
    from_passive = sum(c for (a, _b), c in bigrams.items() if a in _PASSIVE)
    passive_to_aggr = (
        sum(c for (a, b), c in bigrams.items() if a in _PASSIVE and b in _AGGR) / from_passive
        if from_passive else 0.0
    )
    return [aggr_persist, passive_to_aggr]


def chunk_features(chunk: List[Dict[str, Any]]) -> List[float]:
    hands = chunk if isinstance(chunk, list) else []
    mat = P.per_hand_matrix(hands)
    out: List[float] = []
    for sig in _MEANSTD_SIGNALS:
        vals = mat.get(sig, [0.0])
        agg = P.aggregate(vals, prefix=sig, stats=_STATS)
        out.append(agg[f"{sig}_mean"])
        out.append(agg[f"{sig}_std"])
    out.extend(_pooled_ratios(hands))
    out.extend(_transition_ratios(hands))
    out.append(float(len(hands)))
    return out
