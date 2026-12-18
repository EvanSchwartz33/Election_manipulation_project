import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from election_simulator import SEATS, generate_ballot
from utility_labels import RULES, ballot_list, election_gains

CHUNK = 5000           # elections per progress line


def intervals_from_tally(counts, length):
    m = len(counts)
    x = []
    for j in range(m - length + 1):
        x.append(counts[j] - sum(x[max(0, j - length + 1):j]))
    return x


def other_voters(elections):
    m = len(elections[0]["final_counts"])
    L = sum(elections[0]["final_counts"]) // elections[0]["n_voters"]
    x = np.array([intervals_from_tally(e["final_counts"], L)
                  for e in elections], dtype=np.int64)
    intervals = np.array([[int(s <= c < s + L) for c in range(m)]
                          for s in range(m - L + 1)])
    return intervals, x, m, L


def draw_polls(counts, fraction, rng):
    return np.array([rng.multivariate_hypergeometric(c, int(fraction * c.sum() + 0.5))
                     for c in counts])


def draw_manipulators(elections, m, seed):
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
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    intervals, counts, m, L = other_voters(elections)
    ballots = ballot_list(m, L)
    sincere = draw_manipulators(elections, m, seed)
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
