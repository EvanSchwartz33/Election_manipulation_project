"""Train/test an MLP on synthetic approval elections and external gain labels.

JSON from partner simulator: n_voters counts ordinary voters only.
Label folder from make_labels.py: meta.json, ballots.npy, sincere.npy,
and one gain array per voting rule. Only observable fields enter the MLP.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from utility_labels import RULES, ballot_list

SEATS = 3
VOTER_SCALE = 20.0
DEFAULT_WIDTHS = [16, 32, 64, 128, 256, 512, 1024]


def encode_inputs(election, sincere, voter_scale=VOTER_SCALE):
    """Features: ordinary-voter count, prior, live counts, sincere approval mask."""
    return np.asarray([
        election["n_voters"] / voter_scale,
        *election["prior"],
        *(v / voter_scale for v in election["live_counts"]),
        *sincere,
    ], dtype=np.float32)


def load_dataset(path, labels_dir, rule, voter_scale=VOTER_SCALE,
                 expected_candidates=None, expected_max_approvals=None):
    if rule not in RULES:
        raise ValueError(f"Unknown rule: {rule}")
    with Path(path).open(encoding="utf-8") as f:
        elections = json.load(f)
    if not isinstance(elections, list) or not elections:
        raise ValueError("Expected a nonempty JSON array of elections")
    folder = Path(labels_dir)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    c = len(elections[0]["prior"])
    L = meta["max_approvals"]
    if meta["m"] != c or meta["n_elections"] != len(elections):
        raise ValueError("Label metadata does not match election file")
    if meta["seats"] != SEATS or L != SEATS:
        raise ValueError("This simulator/model requires three seats and three ordinary approvals")
    if expected_candidates is not None and c != expected_candidates:
        raise ValueError("Candidate count differs from checkpoint")
    if expected_max_approvals is not None and L != expected_max_approvals:
        raise ValueError("Maximum approvals differs from checkpoint")
    if rule not in meta["rules"]:
        raise ValueError(f"Rule {rule} missing from label metadata")
    ballots = np.load(folder / "ballots.npy", allow_pickle=False)
    if not np.array_equal(ballots, ballot_list(c, L)) or len(ballots) != meta["n_ballots"]:
        raise ValueError("Unexpected ballot-column ordering or count")
    sincere_ids = np.load(folder / "sincere.npy", allow_pickle=False)
    N = len(elections)
    if (sincere_ids.shape != (N,) or sincere_ids.dtype.kind not in "iu" or
        np.any(sincere_ids < 0) or np.any(sincere_ids >= len(ballots))):
        raise ValueError("Invalid sincere ballot indices")
    sincere = ballots[sincere_ids]
    if (np.any(sincere.sum(axis=1) != L) or
        any(np.ptp(np.flatnonzero(row)) != L - 1 for row in sincere)):
        raise ValueError("Sincere ballots must be contiguous and have three approvals")
    y = np.load(folder / f"{rule}.npy", mmap_mode="r", allow_pickle=False)
    if y.shape != (N, len(ballots)) or not np.isfinite(y).all():
        raise ValueError("Invalid gain label matrix")
    if not np.allclose(y[np.arange(N), sincere_ids], 0, atol=1e-6):
        raise ValueError("Sincere ballot gains must be zero")
    X = np.empty((N, 3*c + 1), dtype=np.float32)
    for i, e in enumerate(elections):
        try:
            for field in ("prior", "live_counts", "final_counts"):
                if len(e[field]) != c:
                    raise ValueError(f"{field} has wrong candidate count")
            n = e["n_voters"]
            live = np.asarray(e["live_counts"], dtype=np.float64)
            final = np.asarray(e["final_counts"], dtype=np.float64)
            if (not isinstance(n, int) or not 1 <= n <= 20 or
                not np.isfinite(live).all() or not np.isfinite(final).all() or
                np.any(live < 0) or np.any(final < live) or np.any(final > n) or
                np.any(live != np.floor(live)) or np.any(final != np.floor(final)) or
                final.sum() != L*n or live.sum() % L != 0 or
                np.any(live > live.sum()/L)):
                raise ValueError("Invalid tallies; n_voters must count ordinary voters only")
            p = np.asarray(e["prior"], dtype=np.float64)
            if not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1.0):
                raise ValueError("prior must be a probability distribution")
            X[i] = encode_inputs(e, sincere[i], voter_scale)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Election {i}: {exc}") from exc
    # Copy the labels into writable float32 storage for PyTorch.
    return TensorDataset(torch.from_numpy(X), torch.from_numpy(np.array(y, dtype=np.float32))), c, L


class ElectionMLP(nn.Module):
    def __init__(self, n_candidates, width=128, max_approvals=3):
        super().__init__()
        self.n_candidates = n_candidates
        self.width = width
        self.max_approvals = max_approvals
        self.net = nn.Sequential(
            nn.Linear(3*n_candidates + 1, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, sum(math.comb(n_candidates, r) for r in range(max_approvals + 1))),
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
    """Same evaluator for validation and independent testing. Metrics use realized gains."""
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


def train(data_path, labels_dir, rule, widths, epochs=50, batch_size=64, lr=0.001,
          val_fraction=0.1, seed=42, output_dir="models", device="auto"):
    """Train a width sweep on a common split; retain best validation-MSE checkpoint."""
    if not widths or min(widths) < 1 or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Widths, epochs, batch size and learning rate must be positive")
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    dataset, c, L = load_dataset(data_path, labels_dir, rule)
    if len(dataset) < 2:
        raise ValueError("At least two elections are needed for training and validation")
    n_val = max(1, min(len(dataset)-1, round(len(dataset)*val_fraction)))
    train_set, val_set = random_split(dataset, [len(dataset)-n_val, n_val],
                                      generator=torch.Generator().manual_seed(seed))
    dev = get_device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {dev}; candidates: {c}; input: {3*c+1}; output: {sum(math.comb(c,r) for r in range(L+1))}")
    print(f"Train: {len(train_set)}; validation: {len(val_set)}; rule: {rule}")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    summary = []
    for width in widths:
        torch.manual_seed(seed)
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))
        model = ElectionMLP(c, width, L).to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        best = float("inf")
        best_metrics = None
        best_epoch = None
        history = []
        checkpoint = output / f"{rule}_c{c}_w{width}.pt"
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
                            "rule": rule, "max_approvals": L, "best_epoch": epoch}, checkpoint)
            print(f"width={width:4d} epoch={epoch:3d} train_mse={train_mse:.6f} val_mse={metrics['mse']:.6f}")
        result = {"width": width, "parameters": params, "best_epoch": best_epoch,
                  "checkpoint": str(checkpoint), "validation": best_metrics,
                  "history": history}
        summary.append(result)
    best_model = min(summary, key=lambda r: r["validation"]["mse"])
    with (output / f"{rule}_c{c}_training_results.json").open("w", encoding="utf-8") as f:
        json.dump({"n_candidates": c, "train_examples": len(train_set), "validation_examples": len(val_set),
                   "seed": seed, "learning_rate": lr, "batch_size": batch_size,
                   "epochs": epochs, "rule": rule, "max_approvals": L, "models": summary,
                   "best_width": best_model["width"]}, f, indent=2, allow_nan=False)
    print(f"Best validation MSE: width={best_model['width']} ({best_model['validation']['mse']:.6f})")
    return summary


def test(model_path, data_path, labels_dir, batch_size=64, device="auto"):
    """Evaluate a saved checkpoint on a separate JSON dataset; no parameter updates."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    dev = get_device(device)
    checkpoint = torch.load(model_path, map_location=dev, weights_only=True)
    if "rule" not in checkpoint or "max_approvals" not in checkpoint:
        raise ValueError("Old utility checkpoint; train a new gain model first")
    dataset, c, L = load_dataset(data_path, labels_dir, checkpoint["rule"],
                                 checkpoint["voter_scale"], checkpoint["n_candidates"],
                                 checkpoint["max_approvals"])
    model = ElectionMLP(c, checkpoint["width"], L).to(dev)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = evaluate(model, DataLoader(dataset, batch_size=batch_size, shuffle=False), dev)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train", help="Train one or more widths")
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True, help="Label folder from make_labels.py")
    p.add_argument("--rule", choices=RULES, required=True)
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
    p.add_argument("--labels", required=True, help="Label folder for the test JSON")
    p.add_argument("--model", required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.labels, args.rule, args.widths, args.epochs, args.batch_size, args.lr,
              args.val_fraction, args.seed, args.output_dir, args.device)
    else:
        test(args.model, args.data, args.labels, args.batch_size, args.device)


if __name__ == "__main__":
    main()
