#!/usr/bin/env python3
"""Bayes-optimal benchmark G*(k): the best expected gain any policy can get
from what the manipulator knows (the prior, the number of voters, the poll
and her own ballot).

For each test election, the unpolled voters are filled in many times, each
ballot drawn from the election's prior with election_simulator's
generate_ballot; the polled voters' ballots are known from the poll. Every
ballot's gain is computed in each filled-in election and averaged, which
estimates her expected gain from each ballot given what she knows. The
Bayes policy plays the ballot with the highest estimate if it is positive,
otherwise her sincere ballot, and its realized gain is read from the true
labels, exactly as for the networks.

Run:  python3 bayes_benchmark.py --data data/test.json --labels data/test_labels \\
          -o results/bayes.npz
Then: python3 election_model.py test ... --bayes results/bayes.npz
splits each network's regret into missing information (full information
minus Bayes) and learning error (Bayes minus network), on the same elections.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from election_simulator import generate_ballot
from make_labels import intervals_from_tally
from utility_labels import election_gains

TIE = 1e-6


def _duration(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def bayes_gains(election, sincere, rules, max_approvals, seats, draws, rng):
    """Her estimated expected gain from each ballot, per rule, given what she
    knows: {rule: (B,)}."""
    L, m = max_approvals, len(election["prior"])
    intervals = np.array([[int(s <= c < s + L) for c in range(m)]
                          for s in range(m - L + 1)])
    polled = np.array(intervals_from_tally(election["live_counts"], L))
    unpolled = election["n_voters"] - polled.sum()
    filled = np.tile(polled, (draws, 1))
    for d in range(draws):
        for _ in range(unpolled):
            ballot = generate_ballot(rng, election["prior"])
            if len(ballot) != L:
                raise ValueError("simulator ballots and labels disagree on ballot length")
            filled[d, min(ballot)] += 1
    # Identical filled-in elections only need computing once.
    profiles, weight = np.unique(filled, axis=0, return_counts=True)
    return {rule: sum(w * election_gains(intervals, p, sincere, rule, L, seats)
                      for p, w in zip(profiles, weight)) / draws
            for rule in rules}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="test JSON")
    p.add_argument("--labels", type=Path, required=True, help="its label folder")
    p.add_argument("-o", "--output", type=Path, default=Path("bayes.npz"))
    p.add_argument("--rules", nargs="+", help="default: every rule in the labels")
    p.add_argument("--elections", type=int, default=1000,
                   help="use the first N test elections (default 1000)")
    p.add_argument("--draws", type=int, default=2000,
                   help="filled-in elections per test election (default 2000)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    elections = json.loads(args.data.read_text(encoding="utf-8"))
    meta = json.loads((args.labels / "meta.json").read_text(encoding="utf-8"))
    if meta["n_elections"] != len(elections):
        raise ValueError("label folder does not match the election file")
    rules = args.rules or meta["rules"]
    ballots = np.load(args.labels / "ballots.npy").astype(np.int64)
    sincere_col = np.load(args.labels / "sincere.npy")
    y = {r: np.load(args.labels / f"{r}.npy", mmap_mode="r") for r in rules}
    N = min(args.elections, len(elections))
    rng = random.Random(args.seed)

    out = {r: {"gain": np.zeros(N), "expected": np.zeros(N),
               "choice": np.zeros(N, dtype=np.int64)} for r in rules}
    best = {r: np.asarray(y[r][:N]).max(axis=1) for r in rules}
    t0 = time.time()
    for e in range(N):
        q = bayes_gains(elections[e], ballots[sincere_col[e]], rules,
                        meta["max_approvals"], meta["seats"], args.draws, rng)
        for r in rules:
            choice = int(np.argmax(q[r]))
            if q[r][choice] <= TIE:
                choice = int(sincere_col[e])
            out[r]["choice"][e] = choice
            out[r]["gain"][e] = y[r][e, choice]
            out[r]["expected"][e] = max(q[r].max(), 0.0)
        done = e + 1
        if done % 50 == 0 or done == N:
            elapsed = time.time() - t0
            print(f"  {done:>6,} / {N:,} elections  {_duration(elapsed)} elapsed, "
                  f"~{_duration(elapsed / done * (N - done))} left", flush=True)

    arrays = {"elections": np.arange(N), "draws": np.int64(args.draws),
              "seed": np.int64(args.seed)}
    for r in rules:
        for k, v in out[r].items():
            arrays[f"{r}_{k}"] = v
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)

    print(f"\n{N:,} elections, {args.draws} draws each "
          f"(± is one standard error over elections)")
    for r in rules:
        g, full = out[r]["gain"], best[r]
        se = lambda x: x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
        print(f"  {r:9s} full information {full.mean():+.4f} | Bayes-optimal "
              f"{g.mean():+.4f} ± {se(g):.4f} | information gap "
              f"{(full - g).mean():.4f} ± {se(full - g):.4f}")
    print(f"wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
