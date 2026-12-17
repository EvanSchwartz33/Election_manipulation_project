#!/usr/bin/env python3
"""Compute training labels (gains) for elections made by election_simulator.py.

Run:  python3 make_labels.py elections.json -o labels --seed 0

What the labels are
-------------------
Each election gets one manipulator, an extra voter whose sincere ballot is
drawn exactly like the other voters' ballots (election_simulator's
generate_ballot with the election's prior). She may submit any ballot with
at most as many approvals as the other voters' ballots have, including fewer.
The committee size is election_simulator.SEATS. For each ballot b she could submit, the label is

gain = (expected number of her sincerely approved candidates who win when she submits b)
        - (the same when she votes sincerely)

so her sincere ballot's gain is 0. The other voters are the n_voters voters
in final_counts.

Output folder
-----------------------------------------------------------------------
  <rule>.npy     float32 (N, B): row e is election e's label, one gain per
                 ballot (B = 576 for 15 candidates and L = 3)
  ballots.npy    int8 (B, m): row j marks the candidates of the ballot in
                 column j. Order: by number of approvals, then
                 lexicographically: {}, {0}, ..., {m-1}, {0,1}, {0,2}, ...,
                 {m-L, ..., m-1}
  sincere.npy    int64 (N,): column of her sincere ballot in election e
  meta.json      m, seats, max_approvals, seed, rules

In training:
    y = np.load("labels/pav.npy", mmap_mode="r")[election_ids]
    A = np.load("labels/ballots.npy")[np.load("labels/sincere.npy")[election_ids]]
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from election_simulator import SEATS, generate_ballot
from utility_labels import RULES, ballot_list, election_gains

CHUNK = 5000           # elections per progress line


def ballot_length(elections):
    """Approvals per ballot in the data: total approvals / n_voters."""
    lengths = set()
    for e in elections:
        total, n = sum(e["final_counts"]), e["n_voters"]
        if total % n:
            raise ValueError(f"{total} approvals by {n} voters: ballots do "
                             "not all have the same number of approvals")
        lengths.add(total // n)
    if len(lengths) != 1:
        raise ValueError(f"ballot lengths differ between elections: {sorted(lengths)}")
    return lengths.pop()


def intervals_from_tally(counts, length):
    """Number of voters approving each interval {s, ..., s+length-1},
    s = 0..m-length."""
    m = len(counts)
    x = []
    for j in range(m - length + 1):
        x.append(counts[j] - sum(x[max(0, j - length + 1):j]))
    back = [sum(x[max(0, j - length + 1):min(j, m - length) + 1])
            for j in range(m)]
    if min(x) < 0 or back != list(counts):
        raise ValueError(f"tally {counts} is not a profile of "
                         f"{length}-candidate intervals")
    return x


def other_voters(elections):
    """The other voters' ballots: the possible intervals as 0/1 rows
    (m-L+1, m), how many voters cast each in every election (N, m-L+1),
    m and L."""
    ms = {len(e["final_counts"]) for e in elections}
    if len(ms) != 1:
        raise ValueError(f"all elections need the same number of candidates, got {sorted(ms)}")
    m = ms.pop()
    L = ballot_length(elections)
    if not 1 <= L <= m:
        raise ValueError(f"ballots with {L} approvals out of {m} candidates")
    x = np.array([intervals_from_tally(e["final_counts"], L)
                  for e in elections], dtype=np.int64)
    intervals = np.array([[int(s <= c < s + L) for c in range(m)]
                          for s in range(m - L + 1)])
    return intervals, x, m, L


def draw_polls(counts, k, rng):
    """A poll of k of the other voters in each election, chosen uniformly
    without replacement: how many polled voters cast each interval ballot,
    (N, m-L+1). `counts` comes from other_voters; multiply the result by
    its `intervals` to get the poll's approvals per candidate."""
    return np.array([rng.multivariate_hypergeometric(c, k) for c in counts])


def draw_manipulators(elections, m, seed):
    """Her sincere ballot in each election, drawn from its prior: (N, m) 0/1."""
    rng = random.Random(seed)
    sincere = np.zeros((len(elections), m), dtype=np.int64)
    for i, e in enumerate(elections):
        sincere[i, generate_ballot(rng, e["prior"])] = 1
    return sincere


def _duration(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def write_labels(elections, folder, rules=RULES, seed=0, seats=SEATS,
                 progress=False):
    """Compute labels and write them to `folder` (see module docstring)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    intervals, counts, m, L = other_voters(elections)
    if not 1 <= seats <= m:
        raise ValueError(f"{seats} seats with {m} candidates")
    ballots = ballot_list(m, L)
    sincere = draw_manipulators(elections, m, seed)
    if sincere.sum(1).max() > L:
        raise ValueError(f"a sincere ballot has more than {L} approvals")
    column = {tuple(row): j for j, row in enumerate(ballots)}
    np.save(folder / "ballots.npy", ballots.astype(np.int8))
    np.save(folder / "sincere.npy",
            np.array([column[tuple(a)] for a in sincere], dtype=np.int64))
    meta = {"m": m, "seats": seats, "max_approvals": L,
            "n_elections": len(elections), "n_ballots": len(ballots),
            "seed": seed, "rules": list(rules)}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))

    N = len(elections)
    for rule in rules:
        t0 = time.time()
        out = np.lib.format.open_memmap(folder / f"{rule}.npy", mode="w+",
                                        dtype=np.float32,
                                        shape=(N, len(ballots)))
        for e in range(N):
            out[e] = election_gains(intervals, counts[e], sincere[e], rule,
                                    L, seats)
            done = e + 1
            if progress and (done % CHUNK == 0 or done == N):
                elapsed = time.time() - t0
                left = elapsed / done * (N - done)
                print(f"  {rule:9s} {done:>9,} / {N:,} elections "
                      f"({done / N:4.0%})  {_duration(elapsed)} elapsed, "
                      f"~{_duration(left)} left", flush=True)
        out.flush()
        del out
        if progress:
            size = (folder / f"{rule}.npy").stat().st_size / 1e6
            print(f"  {rule:9s} done in {_duration(time.time() - t0)}, "
                  f"{size:,.1f} MB", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("elections", type=Path, help="JSON from election_simulator.py")
    p.add_argument("-o", "--output", type=Path, default=Path("labels"),
                   help="output folder (default: labels)")
    p.add_argument("--seed", type=int, default=0,
                   help="seed for drawing each election's manipulator")
    p.add_argument("--rules", nargs="+", choices=RULES, default=list(RULES))
    args = p.parse_args()

    elections = json.loads(args.elections.read_text(encoding="utf-8"))
    meta = write_labels(elections, args.output, args.rules, args.seed,
                        progress=True)
    print(f"{len(elections):,} elections, {meta['m']} candidates, "
          f"{meta['seats']} seats, ballots of up to {meta['max_approvals']} "
          f"approvals ({meta['n_ballots']} per label): wrote "
          f"{', '.join(args.rules)} -> {args.output.resolve()}")


if __name__ == "__main__":
    main()
