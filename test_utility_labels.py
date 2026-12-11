"""Check the labels against the abcvoting library.

Run:  python3 test_utility_labels.py [n_elections]
Needs numpy and abcvoting (pip install numpy abcvoting), and
election_simulator.py in the same folder.
"""
import random
import sys
import tempfile
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from abcvoting import abcrules
from abcvoting.preferences import Profile

import election_simulator as es
from make_labels import intervals_from_tally, write_labels
from utility_labels import RULES, ballot_list, election_gains


def abc_value(ballots, sincere, rule, k):
    """Exact expected number of her approved winners, from abcvoting.
    `ballots`: 0/1 rows, everyone's (hers included)."""
    prof = Profile(num_cand=len(sincere))
    for b in ballots:
        prof.add_voter([int(c) for c in np.flatnonzero(b)])
    if rule == "phragmen":
        comms = abcrules.compute_seqphragmen(
            prof, k, resolute=True, algorithm="standard-fractions")
    else:
        comms = abcrules.compute(rule, prof, k, resolute=False,
                                 algorithm="standard" if rule == "av"
                                 else "brute-force")
    A = set(np.flatnonzero(sincere))
    return Fraction(sum(len(A & set(c)) for c in comms), len(comms))


def abc_gains(others, sincere, rule, max_approvals, k):
    """Gains in ballot_list order; `others`: one 0/1 row per voter."""
    v = abc_value(list(others) + [sincere], sincere, rule, k)
    return np.array([float(abc_value(list(others) + [b], sincere, rule, k) - v)
                     for b in ballot_list(len(sincere), max_approvals)])


def report(name, err, count):
    print(f"  {name:48s} {count:8d} labels, max error {err:.1e}")
    return err < 1e-6


def random_ballot(rng, m, size):
    b = np.zeros(m, dtype=np.int64)
    b[rng.choice(m, size, replace=False)] = 1
    return b


def check_folder(folder, els, m, L, k):
    """Compare a make_labels output folder with abcvoting."""
    ok = True
    ballots = np.load(Path(folder) / "ballots.npy")
    expected = [c for r in range(L + 1) for c in combinations(range(m), r)]
    ok &= [tuple(np.flatnonzero(b)) for b in ballots] == expected   # order
    sincere = np.load(Path(folder) / "sincere.npy")
    intervals = [tuple(range(s, s + L)) for s in range(m - L + 1)]
    for rule in RULES:
        y = np.load(Path(folder) / f"{rule}.npy", mmap_mode="r")
        ok &= y.shape == (len(els), len(ballots))
        ok &= bool((y[np.arange(len(els)), sincere] == 0).all())
        err = 0.0
        for e, el in enumerate(els):
            A = ballots[sincere[e]].astype(np.int64)
            ok &= tuple(np.flatnonzero(A)) in intervals
            x = intervals_from_tally(el["final_counts"], L)
            others = [np.isin(np.arange(m), iv).astype(np.int64)
                      for iv, c in zip(intervals, x) for _ in range(c)]
            err = max(err, np.abs(y[e] - abc_gains(others, A, rule, L, k)).max())
        ok &= report(f"m={m:2d}, {L} approvals, {k} seats, {rule}", err, y.size)
    return ok


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(0)
    ok = True

    print("1. Labels vs abcvoting, 6 candidates, 10 other voters with random"
          " ballots")
    for L in (2, 3):
        for rule in RULES:
            err, cnt = 0.0, 0
            for _ in range(n):
                others = rng.integers(0, 2, (10, 6))
                A = random_ballot(rng, 6, L)
                g = election_gains(others, np.ones(10, dtype=np.int64), A,
                                   rule, L, 3)
                err = max(err, np.abs(g - abc_gains(others, A, rule, L, 3)).max())
                cnt += len(g)
            ok &= report(f"{rule}, ballots of up to {L} approvals", err, cnt)

    print("2. make_labels output vs abcvoting, simulator elections")
    with tempfile.TemporaryDirectory() as tmp:
        for m, n_el in ((6, n), (15, max(4, n // 8))):
            prng = random.Random(m)
            els = [es.simulate_election(prng, 3, m) for _ in range(n_el)]
            meta = write_labels(els, tmp, seed=m)
            ok &= meta["max_approvals"] == es.SEATS and meta["seats"] == es.SEATS
            ok &= check_folder(tmp, els, m, es.SEATS, es.SEATS)

        print("3. Ballot length read from the data: simulator patched to"
              " make 2- and 4-approval ballots, 3 seats")
        original = es.SEATS
        try:
            for L in (2, 4):
                es.SEATS = L
                prng = random.Random(L)
                els = [es.simulate_election(prng, 3, 8) for _ in range(n // 2)]
                meta = write_labels(els, tmp, seed=L, seats=3)
                ok &= meta["max_approvals"] == L
                ok &= check_folder(tmp, els, 8, L, 3)
        finally:
            es.SEATS = original

    print("4. AV is strategyproof: no ballot beats the sincere one")
    worst = max(election_gains(rng.integers(0, 2, (10, 6)),
                               np.ones(10, dtype=np.int64),
                               random_ballot(rng, 6, 3), "av", 3, 3).max()
                for _ in range(5000))
    print(f"  max AV gain, 5000 random elections: {worst:.1e}")
    ok &= worst <= 1e-12

    print("ALL CHECKS PASSED" if ok else "MISMATCH FOUND")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
