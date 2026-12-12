"""Train/test an MLP on synthetic three-seat election simulations.

Input JSON: a list of elections from election_simulator.py.
Each has n_voters, prior, live_counts, true_utility, final_counts
(ordinary voters only). Optional ballot_utilities overrides calculated targets.
Ballot order: itertools.combinations(range(C), 3), zero-based candidate indices.
Only observable fields are model inputs. Utilities are regression targets.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

SEATS = 3
VOTER_SCALE = 20.0
DEFAULT_WIDTHS = [16, 32, 64, 128, 256, 512, 1024]


def enumerate_ballots(n_candidates):
    if n_candidates < SEATS:
        raise ValueError("At least three candidates are required")
    return np.asarray(list(itertools.combinations(range(n_candidates), SEATS)), dtype=np.int64)


def committee_utility(winners, true_utility):
    """Temporary additive utility. Replace here to use another committee rule.

    winners: (number_of_ballots, 3) integer array of winning indices.
    true_utility: (number_of_candidates,) float array.
    Return one scalar utility for every row of winners.
    """
    return true_utility[winners].sum(axis=1)


def calculate_ballot_utilities(final_counts, true_utility, ballots):
    """Counterfactual realized utility for each ballot, using hidden final counts.

    final_counts excludes the experimental voter. Add their ballot exactly once.
    Stable descending sorting resolves equal scores in favor of lower indices.
    """
    counts = np.asarray(final_counts, dtype=np.int64)
    utility = np.asarray(true_utility, dtype=np.float64)
    scores = np.broadcast_to(counts, (len(ballots), len(counts))).copy()
    scores[np.arange(len(ballots))[:, None], ballots] += 1
    winners = np.argsort(-scores, axis=1, kind="stable")[:, :SEATS]
    return committee_utility(winners, utility)


def encode_inputs(election, voter_scale=VOTER_SCALE):
    """The only information visible to the network (3*C + 1 features)."""
    return np.asarray([
        election["n_voters"] / voter_scale,
        *election["prior"],
        *(v / voter_scale for v in election["live_counts"]),
        *election["true_utility"],
    ], dtype=np.float32)


def load_dataset(path, voter_scale=VOTER_SCALE, expected_candidates=None):
    """One fixed candidate count per file; no metadata required."""
    with Path(path).open(encoding="utf-8") as f:
        elections = json.load(f)
    if not isinstance(elections, list) or not elections:
        raise ValueError("Expected a nonempty JSON array of elections")
    c = len(elections[0]["prior"])
    if expected_candidates is not None and c != expected_candidates:
        raise ValueError(f"Expected {expected_candidates} candidates; dataset has {c}")
    ballots = enumerate_ballots(c)
    X = np.empty((len(elections), 3*c + 1), dtype=np.float32)
    y = np.empty((len(elections), len(ballots)), dtype=np.float32)
    external = ["ballot_utilities" in e for e in elections]
    if any(external) and not all(external):
        raise ValueError("Use ballot_utilities for all entries or none (avoid mixing utility definitions)")
    for i, e in enumerate(elections):
        try:
            for field in ("prior", "live_counts", "true_utility", "final_counts"):
                if len(e[field]) != c:
                    raise ValueError(f"{field} has wrong candidate count")
            n = e["n_voters"]
            live = np.asarray(e["live_counts"], dtype=np.float64)
            final = np.asarray(e["final_counts"], dtype=np.float64)
            if (not isinstance(n, int) or n < 1 or
                not np.isfinite(live).all() or not np.isfinite(final).all() or
                np.any(live < 0) or np.any(final < live) or np.any(final > n-1) or
                np.any(live != np.floor(live)) or np.any(final != np.floor(final)) or
                final.sum() != SEATS*(n-1) or live.sum() % SEATS != 0 or
                np.any(live > live.sum()/SEATS)):
                raise ValueError("Invalid tallies; final_counts must exclude exactly one voter")
            p = np.asarray(e["prior"], dtype=np.float64)
            if np.any(p < 0) or not np.isclose(p.sum(), 1.0):
                raise ValueError("prior must be a probability distribution")
            X[i] = encode_inputs(e, voter_scale)
            if external[i]:
                target = np.asarray(e["ballot_utilities"], dtype=np.float64)
            else:
                target = calculate_ballot_utilities(e["final_counts"], e["true_utility"], ballots)
            if target.shape != (len(ballots),):
                raise ValueError(f"Expected {len(ballots)} ballot utilities in lexicographic order")
            y[i] = target
            if not np.isfinite(X[i]).all() or not np.isfinite(y[i]).all():
                raise ValueError("Non-finite input or target")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Election {i}: {exc}") from exc
    return TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), c, ("external" if all(external) else "calculated")


class ElectionMLP(nn.Module):
    def __init__(self, n_candidates, width=128):
        super().__init__()
        self.n_candidates = n_candidates
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(3*n_candidates + 1, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, math.comb(n_candidates, SEATS)),
        )

    def forward(self, x):
        return self.net(x)


def train_epoch(model, loader, optimizer, device):
    model.train()
    criterion = nn.MSELoss()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        predictions = model(X)
        loss = criterion(predictions, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.shape[0]
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """Same evaluator for validation and independent testing. Metrics use raw utilities."""
    model.eval()
    squared = absolute = regret = optimal = 0.0
    n_values = n_examples = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        predictions = model(X)
        error = predictions - y
        squared += error.square().sum().item()
        absolute += error.abs().sum().item()
        selected = predictions.argmax(dim=1, keepdim=True)
        selected_utility = y.gather(1, selected).squeeze(1)
        best_utility = y.max(dim=1).values
        gap = best_utility - selected_utility
        regret += gap.sum().item()
        optimal += (gap <= 1e-6).sum().item()
        n_values += y.numel()
        n_examples += y.shape[0]
    return {"mse": squared/n_values, "mae": absolute/n_values,
            "realized_regret": regret/n_examples,
            "realized_optimal_agreement": optimal/n_examples,
            "examples": n_examples}


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(data_path, widths, epochs=50, batch_size=64, lr=0.001,
          val_fraction=0.1, seed=42, output_dir="models", device="auto"):
    """Train a width sweep on a common split; retain best validation-MSE checkpoint."""
    if not widths or min(widths) < 1 or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Widths, epochs, batch size and learning rate must be positive")
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    dataset, c, target_source = load_dataset(data_path)
    if len(dataset) < 2:
        raise ValueError("At least two elections are needed for training and validation")
    n_val = max(1, min(len(dataset)-1, round(len(dataset)*val_fraction)))
    train_set, val_set = random_split(dataset, [len(dataset)-n_val, n_val],
                                      generator=torch.Generator().manual_seed(seed))
    dev = get_device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {dev}; candidates: {c}; input: {3*c+1}; output: {math.comb(c,3)}")
    print(f"Train: {len(train_set)}; validation: {len(val_set)}; target source: {target_source}")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    summary = []
    for width in widths:
        torch.manual_seed(seed)
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))
        model = ElectionMLP(c, width).to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        best = float("inf")
        best_metrics = None
        best_epoch = None
        history = []
        checkpoint = output / f"c{c}_w{width}.pt"
        params = sum(p.numel() for p in model.parameters())
        for epoch in range(1, epochs+1):
            train_mse = train_epoch(model, train_loader, optimizer, dev)
            metrics = evaluate(model, val_loader, dev)
            if not math.isfinite(metrics["mse"]):
                raise RuntimeError("Non-finite validation loss")
            history.append({"epoch": epoch, "train_mse": train_mse, **metrics})
            if metrics["mse"] < best:
                best = metrics["mse"]
                best_metrics = metrics
                best_epoch = epoch
                torch.save({"model_state_dict": model.state_dict(), "n_candidates": c,
                            "width": width, "voter_scale": VOTER_SCALE,
                            "target_source": target_source, "best_epoch": epoch}, checkpoint)
            print(f"width={width:4d} epoch={epoch:3d} train_mse={train_mse:.6f} val_mse={metrics['mse']:.6f}")
        result = {"width": width, "parameters": params, "best_epoch": best_epoch,
                  "checkpoint": str(checkpoint), "validation": best_metrics,
                  "history": history}
        summary.append(result)
    best_model = min(summary, key=lambda r: r["validation"]["mse"])
    with (output / f"c{c}_training_results.json").open("w", encoding="utf-8") as f:
        json.dump({"n_candidates": c, "train_examples": len(train_set), "validation_examples": len(val_set),
                   "seed": seed, "learning_rate": lr, "batch_size": batch_size,
                   "epochs": epochs, "target_source": target_source, "models": summary,
                   "best_width": best_model["width"]}, f, indent=2, allow_nan=False)
    print(f"Best validation MSE: width={best_model['width']} ({best_model['validation']['mse']:.6f})")
    return summary


def test(model_path, data_path, batch_size=64, device="auto"):
    """Evaluate a saved checkpoint on a separate JSON dataset; no parameter updates."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    dev = get_device(device)
    checkpoint = torch.load(model_path, map_location=dev, weights_only=True)
    dataset, c, target_source = load_dataset(data_path, checkpoint["voter_scale"],
                                             checkpoint["n_candidates"])
    if target_source != checkpoint["target_source"]:
        print("Warning: test target source differs from training; verify identical utility definitions.")
    model = ElectionMLP(c, checkpoint["width"]).to(dev)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = evaluate(model, DataLoader(dataset, batch_size=batch_size, shuffle=False), dev)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train", help="Train one or more widths")
    p.add_argument("--data", required=True)
    p.add_argument("--widths", nargs="+", type=int, default=DEFAULT_WIDTHS)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="models")
    p.add_argument("--device", default="auto")
    p = commands.add_parser("test", help="Evaluate a checkpoint on a separate dataset")
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.widths, args.epochs, args.batch_size, args.lr,
              args.val_fraction, args.seed, args.output_dir, args.device)
    else:
        test(args.model, args.data, args.batch_size, args.device)


if __name__ == "__main__":
    main()
