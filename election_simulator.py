#!/usr/bin/env python3
"""Simulate variable-candidate, three-seat elections with strict single-peaked preferences.

Run: python3 election_simulator.py
Or:  python3 election_simulator.py -n 10000 -t 4 -c 10 --seed 42 -o elections.json
One voter per election is reserved for an uncast ballot. n_voters includes
that voter; final_counts includes ordinary voters only.
No third-party dependencies required.
"""
import argparse
import json
import math
import random
from pathlib import Path

DEFAULT_CANDIDATES = 6
SEATS = 3
MIN_VOTERS = 5
MAX_VOTERS = 20
DISTANCE_DECAY = 1.0  # Larger values favor ideologically closer candidates.
UTILITY_DECAY = 0.5  # Utility decreases with true preference rank.
MAX_OBSERVED_VOTERS = MAX_VOTERS - 1  # Reserve one voter for the agent.


def generate_prior(rng, n_candidates=DEFAULT_CANDIDATES):
    """Draw a Dirichlet(1, ..., 1) distribution over voter preference peaks."""
    if n_candidates < SEATS:
        raise ValueError('Number of candidates must be at least 3')
    weights = [rng.gammavariate(1.0, 1.0) for _ in range(n_candidates)]
    total = sum(weights)
    return [weight / total for weight in weights]


def weighted_choice(rng, candidates, weights):
    """Draw one candidate using uniform sampling of cumulative weights."""
    draw = rng.uniform(0.0, sum(weights))
    cumulative = 0.0
    for candidate, weight in zip(candidates, weights):
        cumulative += weight
        if draw < cumulative:
            return candidate
    return candidates[-1]  # Floating-point endpoint fallback.


def generate_ranking(rng, prior, length):
    """Generate a prefix of a strict single-peaked preference ranking.

    The axis has n equally spaced candidate positions, indexed 0 to n-1. The prior gives
    each candidate's probability of being the voter's favorite (peak).
    At each subsequent step, only the nearest unranked candidate on either
    side is eligible. This preserves monotonic preferences on each side.
    Between eligible candidates, closer candidates are exponentially favored.
    """
    n_candidates = len(prior)
    if n_candidates < SEATS:
        raise ValueError('Number of candidates must be at least 3')
    if not 1 <= length <= n_candidates:
        raise ValueError('Invalid ranking length')
    peak = weighted_choice(rng, list(range(n_candidates)), prior)
    ballot = [peak]
    left = right = peak

    while len(ballot) < length:
        eligible = []
        if left > 0:
            eligible.append(left - 1)
        if right < n_candidates - 1:
            eligible.append(right + 1)

        # Subtract the minimum distance for numerical stability.
        distances = [abs(c - peak) for c in eligible]
        nearest = min(distances)
        weights = [math.exp(-DISTANCE_DECAY * (d - nearest))
                   for d in distances]
        selected = weighted_choice(rng, eligible, weights)
        ballot.append(selected)
        left = min(left, selected)
        right = max(right, selected)

    return ballot



def generate_ballot(rng, prior):
    """Return the sincere top three candidates of an ordinary voter."""
    return generate_ranking(rng, prior, SEATS)


def generate_true_utility(rng, prior):
    """Sample the agent's full strict single-peaked ranking and assign utilities.

    The agent is drawn from the same peak distribution as ordinary voters.
    Utility is indexed by candidate, not rank, and is not a probability.
    The agent's ballot is not generated or included in either tally.
    """
    ranking = generate_ranking(rng, prior, len(prior))
    utility = [0.0] * len(prior)
    for rank, candidate in enumerate(ranking):
        utility[candidate] = math.exp(-UTILITY_DECAY * rank)
    return utility


def tally(ballots, voter_indices, n_candidates=DEFAULT_CANDIDATES):
    counts = [0] * n_candidates
    for voter in voter_indices:
        for candidate in ballots[voter]:
            counts[candidate] += 1
    return counts


def simulate_election(rng, observed_voters, n_candidates=DEFAULT_CANDIDATES):
    if not 0 <= observed_voters <= MAX_OBSERVED_VOTERS:
        raise ValueError('observed_voters must be between 0 and 19')
    n = rng.randint(max(MIN_VOTERS, observed_voters + 1), MAX_VOTERS)
    prior = generate_prior(rng, n_candidates)
    true_utility = generate_true_utility(rng, prior)
    ballots = [generate_ballot(rng, prior) for _ in range(n - 1)]
    live_order = list(range(n - 1))
    rng.shuffle(live_order)
    return {
        'n_voters': n,
        'prior': prior,
        'true_utility': true_utility,
        'live_counts': tally(ballots, live_order[:observed_voters], n_candidates),
        'final_counts': tally(ballots, range(n - 1), n_candidates),
    }


def generate_dataset(n_elections, observed_voters, seed=None, n_candidates=DEFAULT_CANDIDATES):
    if n_elections < 1:
        raise ValueError('Number of elections must be positive')
    if not 0 <= observed_voters <= MAX_OBSERVED_VOTERS:
        raise ValueError('observed_voters must be between 0 and 19')
    if n_candidates < SEATS:
        raise ValueError('Number of candidates must be at least 3')
    rng = random.Random(seed)
    return [simulate_election(rng, observed_voters, n_candidates) for _ in range(n_elections)]


def prompt_int(message, minimum, maximum=None):
    while True:
        try:
            value = int(input(message))
            if value >= minimum and (maximum is None or value <= maximum):
                return value
        except ValueError:
            pass
        limit = f'{minimum} to {maximum}' if maximum is not None else f'at least {minimum}'
        print(f'Enter an integer {limit}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-n', '--elections', type=int, help='Number of elections')
    parser.add_argument('-t', '--observed-voters', type=int, help='Number of ordinary live ballots observed (0–19)')
    parser.add_argument('-c', '--candidates', type=int, help='Number of candidates (at least 3; default 6 for non-interactive runs)')
    parser.add_argument('--seed', type=int, default=None, help='Optional seed for reproducibility')
    parser.add_argument('-o', '--output', type=Path, default=Path('elections.json'), help='Output JSON path')
    args = parser.parse_args()
    n = args.elections if args.elections is not None else prompt_int('Number of elections: ', 1)
    t = args.observed_voters if args.observed_voters is not None else prompt_int('Number of voters to observe at time t (0–19): ', 0, MAX_OBSERVED_VOTERS)
    c = args.candidates
    if c is None:
        c = (DEFAULT_CANDIDATES if args.elections is not None and args.observed_voters is not None
             else prompt_int('Number of candidates (at least 3): ', SEATS))
    if c < SEATS:
        parser.error('candidates must be at least 3')
    if n < 1 or not 0 <= t <= MAX_OBSERVED_VOTERS:
        parser.error('elections must be positive and observed-voters must be between 0 and 19')
    if t + 1 > MIN_VOTERS:
        print(f'Note: voter pool sizes will range from {t + 1} to {MAX_VOTERS}, including the agent.')
    data = generate_dataset(n, t, args.seed, c)
    with args.output.open('w', encoding='utf-8') as f:
        f.write('[\n')
        for i, entry in enumerate(data):
            f.write('  ' + json.dumps(entry, allow_nan=False) + (',' if i < len(data) - 1 else '') + '\n')
        f.write(']\n')
    print(f'Generated {n:,} elections with {c} candidates and {len(data):,} entries -> {args.output.resolve()}')


if __name__ == '__main__':
    main()
