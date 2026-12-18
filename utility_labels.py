from functools import lru_cache
from itertools import combinations
from math import lcm

import numpy as np

RULES = ("av", "pav", "phragmen")


TIE = 1e-9


@lru_cache(maxsize=None)
def subsets(m, size):
    rows = [[int(c in chosen) for c in range(m)]
            for chosen in combinations(range(m), size)]
    out = np.array(rows, dtype=np.int64).reshape(-1, m)
    out.flags.writeable = False
    return out


@lru_cache(maxsize=None)
def ballot_list(m, max_approvals):
    out = np.vstack([subsets(m, size) for size in range(max_approvals + 1)])
    out.flags.writeable = False
    return out


def election_gains(others, counts, sincere, rule, max_approvals, k):
    ballots = ballot_list(len(sincere), max_approvals)
    if rule == "phragmen":
        value = phragmen_winners(others, counts, ballots, k) @ sincere
    else:
        value = thiele_value(others, counts, sincere, max_approvals, k, rule)
    row = np.flatnonzero((ballots == sincere).all(axis=1))[0]
    return value - value[row]

def thiele_weights(rule, k):
    if rule == "av":
        return np.arange(k + 1)
    scale = lcm(*range(1, k + 1))
    return np.cumsum([0] + [scale // i for i in range(1, k + 1)])


@lru_cache(maxsize=None)
def ballot_scores(m, max_approvals, k, rule):
    overlap = ballot_list(m, max_approvals) @ subsets(m, k).T
    out = thiele_weights(rule, k)[overlap]
    out.flags.writeable = False
    return out


def thiele_value(others, counts, sincere, max_approvals, k, rule):
    committees = subsets(len(sincere), k)                         # (C, m)
    w = thiele_weights(rule, k)
    base = counts @ w[others @ committees.T]          # others' score, (C,)
    scores = base + ballot_scores(len(sincere), max_approvals, k, rule)
    tied = scores == scores.max(axis=1, keepdims=True)            # (B, C)
    approved_winners = committees @ sincere                       # (C,)
    return (tied @ approved_winners) / tied.sum(axis=1)


def phragmen_winners(others, counts, ballots, k):
    B, m = ballots.shape
    approves = np.concatenate(
        [np.broadcast_to(others, (B,) + others.shape), ballots[:, None, :]],
        axis=1)                                                   # (B, V, m)
    weight = np.append(counts, 1)                                 # (V,)
    supporters = np.einsum("bvc,v->bc", approves, weight)         # (B, m)
    load = np.zeros((B, len(weight)))                             # (B, V)
    elected = np.zeros((B, m), dtype=bool)
    rows = np.arange(B)
    for _ in range(k):
        with np.errstate(divide="ignore"):    
            new_load = (1 + np.einsum("bvc,v,bv->bc", approves, weight, load)
                        ) / supporters
        new_load[elected] = np.nan
        lowest = np.nanmin(new_load, axis=1, keepdims=True)
        c = np.argmax(new_load <= lowest + TIE, axis=1)   
        elected[rows, c] = True
        load = np.where(approves[rows, :, c] == 1, new_load[rows, c, None], load)
    return elected.astype(np.int64)
