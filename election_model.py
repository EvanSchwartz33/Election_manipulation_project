"""Train/test an MLP on synthetic approval elections and external gain labels.

JSON from partner simulator: n_voters counts ordinary voters only.
Label folder from make_labels.py: meta.json, ballots.npy, sincere.npy,
and one gain array per voting rule. Only observable fields enter the MLP.

Training objectives (--objective):
  value           regress every ballot's gain over sincere voting (squared
                  error); the output for her sincere ballot is fixed at 0,
                  since its gain is 0 by definition
  classification  Holliday et al.: a softmax over ballots, trained to put
                  probability on the ballots that are optimal with full
                  information, loss (1 - P(optimal set))^2

Polls (--poll-size k, fixed for each model): she sees the total approvals
of k of the other voters, chosen at random from the election's ballots
(rebuilt from final_counts; the simulator's live_counts is not used).
Training polls are redrawn every epoch; validation and test polls are drawn
once from --poll-seed, so every model with the same k is tested on the same
polls.

The policy plays the ballot with the highest score (predicted gain, or
probability of being optimal). Metrics use the realized gain of that ballot
over sincere voting.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from make_labels import draw_polls, other_voters
from utility_labels import RULES, ballot_list

SEATS = 3
VOTER_SCALE = 20.0
DEFAULT_WIDTHS = [16, 32, 64, 128, 256, 512, 1024]
OBJECTIVES = ("value", "classification")
TIE = 1e-6  # gains closer than this count as equal (labels are float32)


def encode_inputs(election, poll, sincere, voter_scale=VOTER_SCALE):
    """Features: ordinary-voter count, prior, poll counts, sincere approval mask."""
    return np.asarray([
        election["n_voters"] / voter_scale,
        *election["prior"],
        *(v / voter_scale for v in poll),
        *sincere,
    ], dtype=np.float32)


def load_dataset(path, labels_dir, rule, poll_size, poll_seed=0, voter_scale=VOTER_SCALE,
                 expected_candidates=None, expected_max_approvals=None):
    """Returns (TensorDataset of inputs, gain labels and sincere ballot
    columns, number of candidates, maximum approvals, voters). Each election
    gets a poll of poll_size voters drawn with poll_seed; `voters` is what
    redraw_polls needs to draw new ones."""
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
            for field in ("prior", "final_counts"):
                if len(e[field]) != c:
                    raise ValueError(f"{field} has wrong candidate count")
            n = e["n_voters"]
            final = np.asarray(e["final_counts"], dtype=np.float64)
            if (not isinstance(n, int) or not 1 <= n <= 20 or
                not np.isfinite(final).all() or np.any(final < 0) or np.any(final > n) or
                np.any(final != np.floor(final)) or final.sum() != L*n):
                raise ValueError("Invalid tallies; n_voters must count ordinary voters only")
            p = np.asarray(e["prior"], dtype=np.float64)
            if not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1.0):
                raise ValueError("prior must be a probability distribution")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Election {i}: {exc}") from exc
    intervals, counts, _, _ = other_voters(elections)
    too_small = int((counts.sum(axis=1) < poll_size).sum())
    if too_small:
        raise ValueError(f"{too_small} elections have fewer than {poll_size} voters to poll; "
                         f"simulate with -t {poll_size} or more")
    polls = draw_polls(counts, poll_size, np.random.default_rng(poll_seed)) @ intervals
    for i, e in enumerate(elections):
        X[i] = encode_inputs(e, polls[i], sincere[i], voter_scale)
    # Copy the labels into writable float32 storage for PyTorch.
    dataset = TensorDataset(torch.from_numpy(X),
                            torch.from_numpy(np.array(y, dtype=np.float32)),
                            torch.from_numpy(sincere_ids.astype(np.int64)))
    return dataset, c, L, (counts, intervals)


def redraw_polls(dataset, rows, voters, poll_size, rng, voter_scale=VOTER_SCALE):
    """Give the elections in `rows` fresh polls of poll_size voters, in place."""
    counts, intervals = voters
    c = intervals.shape[1]
    polls = draw_polls(counts[rows], poll_size, rng) @ intervals
    dataset.tensors[0][rows, 1 + c:1 + 2*c] = torch.from_numpy(polls / voter_scale).float()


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


def ballot_scores(output, sincere, objective):
    """What the policy ranks ballots by: predicted gain (value; her sincere
    ballot fixed at 0) or probability of being optimal (classification)."""
    if objective == "value":
        return output.scatter(1, sincere[:, None], 0.0)
    return output.softmax(dim=1)


def objective_loss(output, y, sincere, objective):
    """Per-example loss of the training objective."""
    if objective == "value":
        return (ballot_scores(output, sincere, objective) - y).square().mean(dim=1)
    optimal = y >= y.max(dim=1, keepdim=True).values - TIE
    mass = (output.softmax(dim=1) * optimal).sum(dim=1)
    return (1 - mass).square()


def train_epoch(model, loader, optimizer, device, objective):
    model.train()
    total_loss = 0.0
    for X, y, sincere in loader:
        X, y, sincere = X.to(device), y.to(device), sincere.to(device)
        optimizer.zero_grad()
        loss = objective_loss(model(X), y, sincere, objective).mean()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.shape[0]
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, objective, ballots):
    """Same evaluator for validation and independent testing. The policy
    plays the highest-scoring ballot; metrics use its realized gain over
    sincere voting. Returns the metrics and each example's realized gain."""
    model.eval()
    loss = absolute = 0.0
    gain, best, choice, sincere_ids = [], [], [], []
    for X, y, sincere in loader:
        X, y, sincere = X.to(device), y.to(device), sincere.to(device)
        output = model(X)
        scores = ballot_scores(output, sincere, objective)
        selected = scores.argmax(dim=1)
        loss += objective_loss(output, y, sincere, objective).sum().item()
        absolute += (scores - y).abs().mean(dim=1).sum().item()
        gain.append(y.gather(1, selected[:, None]).squeeze(1).cpu())
        best.append(y.max(dim=1).values.cpu())
        choice.append(selected.cpu())
        sincere_ids.append(sincere.cpu())
    gain, best, choice, sincere_ids = (torch.cat(v).numpy()
                                       for v in (gain, best, choice, sincere_ids))
    n = len(gain)
    deviate = choice != sincere_ids
    manipulable = best > TIE
    free_ride = deviate & (ballots[choice] <= ballots[sincere_ids]).all(axis=1)
    metrics = {
        "loss": loss / n,
        "mean_gain": float(gain.mean()),
        "mean_gain_manipulable": float(gain[manipulable].mean()) if manipulable.any() else None,
        "deviation_rate": float(deviate.mean()),
        "beneficial_rate": float((gain > TIE).mean()),
        "harmful_rate": float((gain < -TIE).mean()),
        "free_ride_share": float(free_ride.sum() / deviate.sum()) if deviate.any() else None,
        "realized_regret": float((best - gain).mean()),
        "realized_optimal_agreement": float((best - gain <= TIE).mean()),
        "examples": n,
    }
    if objective == "value":
        metrics["mse"] = metrics["loss"]
        metrics["mae"] = absolute / n
    return metrics, gain


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(data_path, labels_dir, rule, widths, poll_size, objective="value", seeds=(42,),
          epochs=50, batch_size=64, lr=0.001, val_fraction=0.1, split_seed=42,
          poll_seed=0, output_dir="models", device="auto"):
    """Train every width with every seed on one common train/validation
    split, redrawing the training polls every epoch; retain each run's best
    validation-loss checkpoint."""
    if not widths or min(widths) < 1 or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Widths, epochs, batch size and learning rate must be positive")
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    if objective not in OBJECTIVES:
        raise ValueError(f"Objective must be one of {OBJECTIVES}")
    dataset, c, L, voters = load_dataset(data_path, labels_dir, rule, poll_size, poll_seed)
    if len(dataset) < 2:
        raise ValueError("At least two elections are needed for training and validation")
    n_val = max(1, min(len(dataset)-1, round(len(dataset)*val_fraction)))
    train_set, val_set = random_split(dataset, [len(dataset)-n_val, n_val],
                                      generator=torch.Generator().manual_seed(split_seed))
    ballots = ballot_list(c, L)
    dev = get_device(device)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {dev}; candidates: {c}; input: {3*c+1}; output: {len(ballots)}")
    print(f"Train: {len(train_set)}; validation: {len(val_set)}; rule: {rule}; "
          f"objective: {objective}; poll size: {poll_size}")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    summary = []
    for seed in seeds:
        for width in widths:
            torch.manual_seed(seed)
            train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                      generator=torch.Generator().manual_seed(seed))
            poll_rng = np.random.default_rng(seed)
            model = ElectionMLP(c, width, L).to(dev)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            best = float("inf")
            best_metrics = None
            best_epoch = None
            history = []
            checkpoint = output / f"{rule}_{objective}_c{c}_k{poll_size}_w{width}_s{seed}.pt"
            params = sum(p.numel() for p in model.parameters())
            for epoch in range(1, epochs+1):
                redraw_polls(dataset, train_set.indices, voters, poll_size, poll_rng)
                train_loss = train_epoch(model, train_loader, optimizer, dev, objective)
                metrics, _ = evaluate(model, val_loader, dev, objective, ballots)
                if not math.isfinite(metrics["loss"]):
                    raise RuntimeError("Non-finite validation loss")
                history.append({"epoch": epoch, "train_loss": train_loss, **metrics})
                if metrics["loss"] < best:
                    best = metrics["loss"]
                    best_metrics = metrics
                    best_epoch = epoch
                    torch.save({"model_state_dict": model.state_dict(), "n_candidates": c,
                                "width": width, "voter_scale": VOTER_SCALE, "rule": rule,
                                "objective": objective, "max_approvals": L, "seed": seed,
                                "poll_size": poll_size, "best_epoch": epoch}, checkpoint)
                print(f"seed={seed} width={width:4d} epoch={epoch:3d} train_loss={train_loss:.6f} "
                      f"val_loss={metrics['loss']:.6f} val_mean_gain={metrics['mean_gain']:+.4f}")
            summary.append({"width": width, "seed": seed, "parameters": params,
                            "best_epoch": best_epoch, "checkpoint": str(checkpoint),
                            "validation": best_metrics, "history": history})
    by_width = {w: np.mean([r["validation"]["loss"] for r in summary if r["width"] == w])
                for w in widths}
    best_width = min(by_width, key=by_width.get)
    with (output / f"{rule}_{objective}_c{c}_k{poll_size}_training_results.json").open(
            "w", encoding="utf-8") as f:
        json.dump({"n_candidates": c, "poll_size": poll_size, "validation_poll_seed": poll_seed,
                   "train_examples": len(train_set),
                   "validation_examples": len(val_set), "split_seed": split_seed,
                   "seeds": list(seeds), "learning_rate": lr, "batch_size": batch_size,
                   "epochs": epochs, "rule": rule, "objective": objective,
                   "max_approvals": L, "models": summary, "best_width": best_width},
                  f, indent=2, allow_nan=False)
    print(f"Best validation loss: width={best_width} ({by_width[best_width]:.6f}, "
          f"mean over {len(seeds)} seed(s))")
    return summary


SEED_METRICS = ("mean_gain", "mean_gain_manipulable", "deviation_rate", "beneficial_rate",
                "harmful_rate", "free_ride_share", "realized_regret")


def test(model_paths, data_path, labels_dir, batch_size=64, device="auto",
         bayes_path=None, output_path=None, poll_seed=0):
    """Evaluate saved checkpoints on a separate dataset; no parameter updates.
    Each model is tested with polls of its own size, drawn from poll_seed, so
    models with the same poll size see the same polls. Checkpoints that
    differ only in seed are also summarised together."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    if isinstance(model_paths, (str, Path)):
        model_paths = [model_paths]
    dev = get_device(device)
    bayes = np.load(bayes_path) if bayes_path else None
    datasets, baselines, models = {}, {}, []
    for path in model_paths:
        checkpoint = torch.load(path, map_location=dev, weights_only=True)
        if "rule" not in checkpoint or "max_approvals" not in checkpoint:
            raise ValueError("Old utility checkpoint; train a new gain model first")
        if "poll_size" not in checkpoint:
            raise ValueError(f"{path} was trained before poll sizes were added; retrain it")
        rule, k = checkpoint["rule"], checkpoint["poll_size"]
        objective = checkpoint.get("objective", "value")
        if (rule, k) not in datasets:
            datasets[rule, k] = load_dataset(data_path, labels_dir, rule, k, poll_seed,
                                             checkpoint["voter_scale"], checkpoint["n_candidates"],
                                             checkpoint["max_approvals"])
        dataset, c, L, _ = datasets[rule, k]
        best = dataset.tensors[1].max(dim=1).values.numpy()
        baselines[rule] = {"full_information_gain": float(best.mean()),
                           "always_sincere_gain": 0.0}
        model = ElectionMLP(c, checkpoint["width"], L).to(dev)
        model.load_state_dict(checkpoint["model_state_dict"])
        metrics, gain = evaluate(model, DataLoader(dataset, batch_size=batch_size, shuffle=False),
                                 dev, objective, ballot_list(c, L))
        result = {"model": str(path), "rule": rule, "objective": objective, "poll_size": k,
                  "test_poll_seed": poll_seed, "width": checkpoint["width"],
                  "seed": checkpoint.get("seed"), "test": metrics}
        if bayes is not None and f"{rule}_gain" in bayes.files:
            if (int(bayes["poll_size"]), int(bayes["poll_seed"])) != (k, poll_seed):
                raise ValueError(f"{bayes_path} used polls of {int(bayes['poll_size'])} voters "
                                 f"(seed {int(bayes['poll_seed'])}); this model was tested with "
                                 f"{k} (seed {poll_seed})")
            idx, star = bayes["elections"], bayes[f"{rule}_gain"]
            result["bayes_split"] = {
                "elections": int(len(idx)),
                "full_information_gain": float(best[idx].mean()),
                "bayes_optimal_gain": float(star.mean()),
                "model_gain": float(gain[idx].mean()),
                "information_gap": float((best[idx] - star).mean()),
                "learning_gap": float((star - gain[idx]).mean()),
            }
        models.append(result)
        print(f"{path}: mean gain {metrics['mean_gain']:+.4f}, "
              f"harmful {metrics['harmful_rate']:.2%}, beneficial {metrics['beneficial_rate']:.2%}")
    groups = {}
    for r in models:
        groups.setdefault((r["rule"], r["objective"], r["poll_size"], r["width"]), []).append(r)
    across_seeds = []
    for (rule, objective, k, width), rs in groups.items():
        entry = {"rule": rule, "objective": objective, "poll_size": k, "width": width,
                 "seeds": [r["seed"] for r in rs]}
        for key in SEED_METRICS:
            values = [r["test"][key] for r in rs if r["test"][key] is not None]
            if values:
                entry[key] = {"mean": float(np.mean(values)),
                              "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}
        across_seeds.append(entry)
    report = {"baselines": baselines, "across_seeds": across_seeds, "models": models}
    print(json.dumps({"baselines": baselines, "across_seeds": across_seeds}, indent=2))
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(report, indent=2, allow_nan=False),
                                     encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("train", help="Train one or more widths and seeds")
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True, help="Label folder from make_labels.py")
    p.add_argument("--rule", choices=RULES, required=True)
    p.add_argument("--objective", choices=OBJECTIVES, default="value")
    p.add_argument("--poll-size", type=int, required=True,
                   help="Voters in her poll; training polls are redrawn every epoch")
    p.add_argument("--poll-seed", type=int, default=0, help="Seed of the validation polls")
    p.add_argument("--widths", nargs="+", type=int, default=DEFAULT_WIDTHS)
    p.add_argument("--seeds", nargs="+", type=int, default=[42],
                   help="Training seeds (initialisation and shuffling)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=42,
                   help="Seed of the train/validation split, shared by all training seeds")
    p.add_argument("--output-dir", default="models")
    p.add_argument("--device", default="auto")
    p = commands.add_parser("test", help="Evaluate checkpoints on a separate dataset")
    p.add_argument("--data", required=True)
    p.add_argument("--labels", required=True, help="Label folder for the test JSON")
    p.add_argument("--model", nargs="+", required=True, help="One or more checkpoints")
    p.add_argument("--bayes", help="Output of bayes_benchmark.py for this test set")
    p.add_argument("--output", help="Write the full report to this JSON file")
    p.add_argument("--poll-seed", type=int, default=0,
                   help="Seed of the test polls (same seed = same polls for every model)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.labels, args.rule, args.widths, args.poll_size, args.objective,
              args.seeds, args.epochs, args.batch_size, args.lr, args.val_fraction,
              args.split_seed, args.poll_seed, args.output_dir, args.device)
    else:
        test(args.model, args.data, args.labels, args.batch_size, args.device,
             args.bayes, args.output, args.poll_seed)


if __name__ == "__main__":
    main()
