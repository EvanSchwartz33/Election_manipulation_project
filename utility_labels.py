"""
Training labels for the free-riding project: how much the manipulator gains
from each ballot she could submit.

A ballot is a 0/1 vector over the m candidates (1 = approved). She may
submit any ballot with at most `max_approvals` approvals; `ballot_list`
gives them in label-column order. For one election, the label has one
entry per such ballot b:

    gain(b) = V(b) - V(A),

where A is her sincere ballot and V(b) is the expected number of candidates
in A who win when she submits b (everyone else's ballots fixed). So
gain(A) = 0. The expectation is over the rule's tie-breaking only.

Rules (committee size k):
  "av", "pav"  The committee with the highest score wins; ties are broken by
               a uniform lottery over the tied committees.
  "phragmen"   Sequential Phragmén; ties go to the lowest-numbered candidate.
"""
from functools import lru_cache
from itertools import combinations
from math import lcm

import numpy as np

RULES = ("av", "pav", "phragmen")


TIE = 1e-9


@lru_cache(maxsize=None)
def subsets(m, size):
    """All sets of `size` candidates, as rows of a 0/1 matrix, in
    lexicographic order: {0,1,2}, {0,1,3}, ... (cached; read-only)."""
    rows = [[int(c in chosen) for c in range(m)]
            for chosen in combinations(range(m), size)]
    out = np.array(rows, dtype=np.int64).reshape(-1, m)
    out.flags.writeable = False
    return out


@lru_cache(maxsize=None)
def ballot_list(m, max_approvals):
    """The ballots she may submit: 0, 1, ..., max_approvals approvals,
    ordered by number of approvals, then lexicographically. Row j is the
    ballot in label column j (cached; read-only)."""
    out = np.vstack([subsets(m, size) for size in range(max_approvals + 1)])
    out.flags.writeable = False
    return out


def election_gains(others, counts, sincere, rule, max_approvals, k):
    """Gain of each ballot she may submit over voting sincerely, for one
    election.

    others   (T, m) 0/1  the other voters' ballots (each distinct one once)
    counts   (T,)        how many voters cast each of them
    sincere  (m,) 0/1    her sincere ballot
    max_approvals        she may approve at most this many candidates
    k                    committee size
    Returns (B,) gains, in the order of ballot_list(m, max_approvals).
    """
    ballots = ballot_list(len(sincere), max_approvals)
    if rule == "phragmen":
        value = phragmen_winners(others, counts, ballots, k) @ sincere
    elif rule in ("av", "pav"):
        value = thiele_value(others, counts, sincere, max_approvals, k, rule)
    else:
        raise ValueError(f"rule must be one of {RULES}")
    row = np.flatnonzero((ballots == sincere).all(axis=1))
    if len(row) != 1:
        raise ValueError("her sincere ballot is not one of the allowed ballots")
    return value - value[row[0]]


# ----------------------------------------------------------------------------
# AV and PAV
# ----------------------------------------------------------------------------

def thiele_weights(rule, k):
    """Score of a voter with j = 0..k approved winners. AV: j. PAV:
    1 + 1/2 + ... + 1/j, times lcm(1..k) so scores are whole numbers and
    ties are exact."""
    if rule == "av":
        return np.arange(k + 1)
    scale = lcm(*range(1, k + 1))
    return np.cumsum([0] + [scale // i for i in range(1, k + 1)])


@lru_cache(maxsize=None)
def ballot_scores(m, max_approvals, k, rule):
    """Score each committee gets from each ballot she may submit: (B, C).
    The same for every election, so it is computed once (read-only)."""
    overlap = ballot_list(m, max_approvals) @ subsets(m, k).T
    out = thiele_weights(rule, k)[overlap]
    out.flags.writeable = False
    return out


def thiele_value(others, counts, sincere, max_approvals, k, rule):
    """Expected number of her approved candidates who win under AV or PAV,
    for each ballot she may submit: (B,)."""
    committees = subsets(len(sincere), k)                         # (C, m)
    w = thiele_weights(rule, k)
    base = counts @ w[others @ committees.T]          # others' score, (C,)
    # Her ballot adds between 0 and w[k] to each committee's score, so a
    # committee more than w[k] behind the best can never win: skip it.
    keep = base >= base.max() - w[k]
    scores = base[keep] + ballot_scores(len(sincere), max_approvals, k, rule)[:, keep]
    tied = scores == scores.max(axis=1, keepdims=True)            # (B, C')
    approved_winners = committees[keep] @ sincere                 # (C',)
    return (tied @ approved_winners) / tied.sum(axis=1)


# ----------------------------------------------------------------------------
# Sequential Phragmén
# ----------------------------------------------------------------------------

def phragmen_winners(others, counts, ballots, k):
    """Sequential Phragmén winners for each ballot she submits: (B, m) 0/1.

    Electing a candidate puts one unit of load on its supporters, shared so
    that they all end up with the same load. Each round elects the candidate
    whose supporters would end up with the lowest load.
    """
    B, m = ballots.shape
    if (counts.sum() + 1) ** (2 * k) >= 1 / TIE:
        raise ValueError("too many voters for the Phragmén tie tolerance")
    # Voters: the others' ballots, then hers; approves[b] is the profile
    # when she submits ballots[b].
    approves = np.concatenate(
        [np.broadcast_to(others, (B,) + others.shape), ballots[:, None, :]],
        axis=1)                                                   # (B, V, m)
    weight = np.append(counts, 1)                                 # (V,)
    supporters = np.einsum("bvc,v->bc", approves, weight)         # (B, m)
    load = np.zeros((B, len(weight)))                             # (B, V)
    elected = np.zeros((B, m), dtype=bool)
    rows = np.arange(B)
    for _ in range(k):
        with np.errstate(divide="ignore"):     # no supporters: infinite load
            new_load = (1 + np.einsum("bvc,v,bv->bc", approves, weight, load)
                        ) / supporters
        new_load[elected] = np.nan
        lowest = np.nanmin(new_load, axis=1, keepdims=True)
        c = np.argmax(new_load <= lowest + TIE, axis=1)   # first of the tied
        elected[rows, c] = True
        load = np.where(approves[rows, :, c] == 1, new_load[rows, c, None], load)
    return elected.astype(np.int64)
