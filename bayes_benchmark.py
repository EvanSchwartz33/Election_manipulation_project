#!/usr/bin/env python3
"""Bayes-optimal benchmark G*(k): the best expected gain any policy can get
from what the manipulator knows (the prior, the number of voters, the poll
and her own ballot).

Her expected gain from a ballot averages its gain over every way the
unpolled voters could vote. There are far too many of those to list (17
million for 15 unpolled voters), so this averages over `draws` random ones
instead, each unpolled ballot drawn from the election's prior with
election_simulator's generate_ballot; the polled voters' ballots are known
from the poll. The polls are drawn exactly as election_model.py test draws
them (same --poll-size and --poll-seed give the same polls). The Bayes
policy plays the ballot with the highest average gain if it is positive,
otherwise her sincere ballot, and its realized gain is read from the true
labels, as for the networks.

Run:  python3 bayes_benchmark.py --data data/test.json --labels data/test_labels \\
          --poll-size 5 -o results/bayes.npz
Then: python3 election_model.py test ... --bayes results/bayes.npz
splits each network's regret into missing information (full information
minus Bayes) and learning error (Bayes minus network), on the same elections.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from election_simulator import generate_ballot
from make_labels import draw_polls, other_voters
from utility_labels import election_gains

TIE = 1e-6


def _duration(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def expected_gains(election, polled, intervals, sincere, rules, seats, draws, rng):
    """Her expected gain from each ballot, per rule, given what she knows,
    averaged over `draws` random completions of the unpolled voters.
    `polled`: how many polled voters cast each interval ballot."""
    L = int(intervals[0].sum())
    unpolled = election["n_voters"] - polled.sum()
    totals = {rule: 0.0 for rule in rules}
    for _ in range(draws):
        counts = polled.copy()
        for _ in range(unpolled):
            counts[min(generate_ballot(rng, election["prior"]))] += 1
        for rule in rules:
            totals[rule] = totals[rule] + election_gains(intervals, counts, sincere,
                                                         rule, L, seats)
    return {rule: totals[rule] / draws for rule in rules}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="test JSON")
    p.add_argument("--labels", type=Path, required=True, help="its label folder")
    p.add_argument("-o", "--output", type=Path, default=Path("bayes.npz"))
    p.add_argument("--poll-size", type=int, required=True, help="voters in her poll")
    p.add_argument("--poll-seed", type=int, default=0,
                   help="seed of the test polls; must match election_model.py test")
    p.add_argument("--rules", nargs="+", help="default: every rule in the labels")
    p.add_argument("--elections", type=int, default=1000,
                   help="use the first N test elections (default 1000)")
    p.add_argument("--draws", type=int, default=2000,
                   help="random completions per test election (default 2000)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    elections = json.loads(args.data.read_text(encoding="utf-8"))
    meta = json.loads((args.labels / "meta.json").read_text(encoding="utf-8"))
    if meta["n_elections"] != len(elections):
        raise ValueError("label folder does not match the election file")
    rules = args.rules or meta["rules"]
    ballots = np.load(args.labels / "ballots.npy").astype(np.int64)
    sincere = np.load(args.labels / "sincere.npy")
    y = {r: np.load(args.labels / f"{r}.npy", mmap_mode="r") for r in rules}
    N = min(args.elections, len(elections))
    intervals, counts, _, _ = other_voters(elections)
    if np.any(counts.sum(axis=1) < args.poll_size):
        raise ValueError(f"some elections have fewer than {args.poll_size} voters to poll")
    polls = draw_polls(counts, args.poll_size, np.random.default_rng(args.poll_seed))
    rng = random.Random(args.seed)

    gain = {r: np.zeros(N) for r in rules}
    t0 = time.time()
    for e in range(N):
        q = expected_gains(elections[e], polls[e], intervals, ballots[sincere[e]], rules,
                           meta["seats"], args.draws, rng)
        for r in rules:
            choice = int(np.argmax(q[r]))
            if q[r][choice] <= TIE:
                choice = int(sincere[e])
            gain[r][e] = y[r][e, choice]
        done = e + 1
        if done % 50 == 0 or done == N:
            elapsed = time.time() - t0
            print(f"  {done:>6,} / {N:,} elections  {_duration(elapsed)} elapsed, "
                  f"~{_duration(elapsed / done * (N - done))} left", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, elections=np.arange(N), draws=args.draws,
             poll_size=args.poll_size, poll_seed=args.poll_seed,
             **{f"{r}_gain": gain[r] for r in rules})
    print(f"\n{N:,} elections, polls of {args.poll_size} voters, {args.draws} draws each")
    for r in rules:
        full = np.asarray(y[r][:N]).max(axis=1)
        print(f"  {r:9s} full information {full.mean():+.4f} | Bayes-optimal "
              f"{gain[r].mean():+.4f} | information gap {(full - gain[r]).mean():.4f}")
    print(f"wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
