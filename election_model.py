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

Policy: take the ballot with the highest score (predicted gain, or
probability of being optimal). Play it only if its score beats her sincere
ballot's score by more than a margin tau >= 0, otherwise vote sincerely.
tau is tuned on validation data to maximise mean gain and stored with the
checkpoint; results are reported at the tuned tau and at tau = 0.

Metrics are computed from the full-information gain labels of the test
elections: mean gain in seats over sincere voting (overall and on
manipulable elections), how often she deviates and it helps or hurts, the
share of deviations that are free-rides, regret against the
full-information optimum, and, with --bayes, the split of that regret into
missing information and learning error (see bayes_benchmark.py).
"""
import argparse
import copy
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
OBJECTIVES = ("value", "classification")
TIE = 1e-6  # gains closer than this count as equal (labels are float32)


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
    """Returns (TensorDataset of inputs, gain labels and sincere ballot
    columns, number of candidates, maximum approvals)."""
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
    dataset = TensorDataset(torch.from_numpy(X),
                            torch.from_numpy(np.array(y, dtype=np.float32)),
                            torch.from_numpy(sincere_ids.astype(np.int64)))
    return dataset, c, L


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


# ----------------------------------------------------------------------------
# Objectives
# ----------------------------------------------------------------------------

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


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

@torch.no_grad()
def collect(model, loader, device, objective):
    """Run the model once over a dataset and keep what the policy metrics
    need, so tau can be varied without rerunning it."""
    model.eval()
    parts = {k: [] for k in ("loss", "abs_error", "choice", "margin",
                             "gain_choice", "gain_best", "sincere")}
    for X, y, sincere in loader:
        X, y, sincere = X.to(device), y.to(device), sincere.to(device)
        output = model(X)
        scores = ballot_scores(output, sincere, objective)
        choice = scores.argmax(dim=1)
        margin = (scores.gather(1, choice[:, None]) -
                  scores.gather(1, sincere[:, None])).squeeze(1)
        parts["loss"].append(objective_loss(output, y, sincere, objective))
        parts["abs_error"].append((scores - y).abs().mean(dim=1))
        parts["choice"].append(choice)
        parts["margin"].append(margin)
        parts["gain_choice"].append(y.gather(1, choice[:, None]).squeeze(1))
        parts["gain_best"].append(y.max(dim=1).values)
        parts["sincere"].append(sincere)
    return {k: torch.cat(v).cpu().numpy().astype(np.float64 if v[0].is_floating_point() else np.int64)
            for k, v in parts.items()}


def policy_gains(col, tau):
    """Realized gain over sincere voting of the policy with margin tau, per
    example, and whether it deviated."""
    deviate = (col["margin"] > tau) & (col["choice"] != col["sincere"])
    return np.where(deviate, col["gain_choice"], 0.0), deviate


def policy_metrics(col, tau, ballots, objective):
    gain, deviate = policy_gains(col, tau)
    n = len(gain)
    manipulable = col["gain_best"] > TIE
    played = np.where(deviate, col["choice"], col["sincere"])
    free_ride = deviate & (ballots[played] <= ballots[col["sincere"]]).all(axis=1)
    regret = col["gain_best"] - gain
    metrics = {
        "tau": float(tau),
        "mean_gain": float(gain.mean()),
        "mean_gain_se": float(gain.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
        "mean_gain_manipulable": float(gain[manipulable].mean()) if manipulable.any() else None,
        "deviation_rate": float(deviate.mean()),
        "beneficial_rate": float((deviate & (gain > TIE)).mean()),
        "harmful_rate": float((deviate & (gain < -TIE)).mean()),
        "free_ride_share": float(free_ride.sum() / deviate.sum()) if deviate.any() else None,
        "realized_regret": float(regret.mean()),
        "realized_optimal_agreement": float((regret <= TIE).mean()),
        "loss": float(col["loss"].mean()),
        "examples": int(n),
    }
    if objective == "value":
        metrics["mse"] = metrics["loss"]
        metrics["mae"] = float(col["abs_error"].mean())
    return metrics


def tune_tau(col):
    """The margin tau >= 0 that maximises mean gain on these examples
    (largest such tau if several tie). Candidates are 0 and every positive
    margin; tau = the largest margin means never deviating."""
    margin = np.where(col["choice"] != col["sincere"], col["margin"], -np.inf)
    order = np.argsort(-margin)
    total = np.cumsum(col["gain_choice"][order])          # top-j deviations
    candidates = np.concatenate([[0.0], np.unique(margin[margin > 0])])
    # Number of examples with margin > tau, for each candidate tau.
    k = np.searchsorted(-margin[order], -candidates, side="left")
    gains = np.where(k > 0, total[np.maximum(k - 1, 0)], 0.0)
    best = np.flatnonzero(gains >= gains.max() - 1e-9)[-1]
    return float(candidates[best])


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def train(data_path, labels_dir, rule, widths, objective="value", seeds=(42,),
          epochs=50, batch_size=64, lr=0.001, val_fraction=0.1, split_seed=42,
          output_dir="models", device="auto"):
    """Train every width with every seed on one common train/validation
    split; keep each run's best validation-loss checkpoint, then tune tau
    for it on the validation data."""
    if not widths or min(widths) < 1 or epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("Widths, epochs, batch size and learning rate must be positive")
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    if objective not in OBJECTIVES:
        raise ValueError(f"Objective must be one of {OBJECTIVES}")
    dataset, c, L = load_dataset(data_path, labels_dir, rule)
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
    print(f"Train: {len(train_set)}; validation: {len(val_set)}; rule: {rule}; objective: {objective}")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    summary = []
    for seed in seeds:
        for width in widths:
            torch.manual_seed(seed)
            train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                      generator=torch.Generator().manual_seed(seed))
            model = ElectionMLP(c, width, L).to(dev)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            best, best_epoch, best_state = float("inf"), None, None
            history = []
            params = sum(p.numel() for p in model.parameters())
            for epoch in range(1, epochs+1):
                train_loss = train_epoch(model, train_loader, optimizer, dev, objective)
                col = collect(model, val_loader, dev, objective)
                val_loss = float(col["loss"].mean())
                if not math.isfinite(val_loss):
                    raise RuntimeError("Non-finite validation loss")
                history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                                "val_mean_gain_tau0": float(policy_gains(col, 0.0)[0].mean())})
                if val_loss < best:
                    best, best_epoch = val_loss, epoch
                    best_state = copy.deepcopy(model.state_dict())
                print(f"seed={seed} width={width:4d} epoch={epoch:3d} "
                      f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
            model.load_state_dict(best_state)
            col = collect(model, val_loader, dev, objective)
            tau = tune_tau(col)
            checkpoint = output / f"{rule}_{objective}_c{c}_w{width}_s{seed}.pt"
            torch.save({"model_state_dict": best_state, "n_candidates": c,
                        "width": width, "voter_scale": VOTER_SCALE, "rule": rule,
                        "objective": objective, "max_approvals": L, "seed": seed,
                        "tau": tau, "best_epoch": best_epoch}, checkpoint)
            validation = {"at_tau": policy_metrics(col, tau, ballots, objective),
                          "at_tau0": policy_metrics(col, 0.0, ballots, objective)}
            print(f"seed={seed} width={width:4d} best epoch {best_epoch}: tau={tau:.4g}, "
                  f"validation mean gain {validation['at_tau']['mean_gain']:+.4f} "
                  f"(tau=0: {validation['at_tau0']['mean_gain']:+.4f})")
            summary.append({"width": width, "seed": seed, "parameters": params,
                            "best_epoch": best_epoch, "checkpoint": str(checkpoint),
                            "tau": tau, "validation": validation, "history": history})
    by_width = {w: np.mean([r["validation"]["at_tau"]["mean_gain"]
                            for r in summary if r["width"] == w]) for w in widths}
    best_width = max(by_width, key=by_width.get)
    with (output / f"{rule}_{objective}_c{c}_training_results.json").open("w", encoding="utf-8") as f:
        json.dump({"n_candidates": c, "train_examples": len(train_set),
                   "validation_examples": len(val_set), "split_seed": split_seed,
                   "seeds": list(seeds), "learning_rate": lr, "batch_size": batch_size,
                   "epochs": epochs, "rule": rule, "objective": objective,
                   "max_approvals": L, "models": summary, "best_width": best_width},
                  f, indent=2, allow_nan=False)
    print(f"Best validation mean gain: width={best_width} ({by_width[best_width]:+.4f}, "
          f"mean over {len(seeds)} seed(s))")
    return summary


# ----------------------------------------------------------------------------
# Testing
# ----------------------------------------------------------------------------

def _mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None
    return {"mean": float(x.mean()), "se": se}


SEED_METRICS = ("mean_gain", "mean_gain_manipulable", "deviation_rate", "beneficial_rate",
                "harmful_rate", "free_ride_share", "realized_regret", "tau")


def test(model_paths, data_path, labels_dir, batch_size=64, device="auto",
         bayes_path=None, output_path=None):
    """Evaluate saved checkpoints on a separate dataset; no parameter updates.
    Checkpoints that differ only in seed are also summarised together."""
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
        rule = checkpoint["rule"]
        objective = checkpoint.get("objective", "value")
        tau = checkpoint.get("tau", 0.0)
        if rule not in datasets:
            datasets[rule] = load_dataset(data_path, labels_dir, rule,
                                          checkpoint["voter_scale"], checkpoint["n_candidates"],
                                          checkpoint["max_approvals"])
        dataset, c, L = datasets[rule]
        ballots = ballot_list(c, L)
        model = ElectionMLP(c, checkpoint["width"], L).to(dev)
        model.load_state_dict(checkpoint["model_state_dict"])
        col = collect(model, DataLoader(dataset, batch_size=batch_size, shuffle=False),
                      dev, objective)
        if rule not in baselines:
            baselines[rule] = {"full_information_gain": _mean_se(col["gain_best"]),
                               "always_sincere_gain": 0.0, "examples": len(dataset)}
        result = {"model": str(path), "rule": rule, "objective": objective,
                  "width": checkpoint["width"], "seed": checkpoint.get("seed"),
                  "test": policy_metrics(col, tau, ballots, objective),
                  "test_tau0": policy_metrics(col, 0.0, ballots, objective)}
        if bayes is not None and f"{rule}_gain" in bayes.files:
            idx = bayes["elections"]
            ours = policy_gains(col, tau)[0][idx]
            star = bayes[f"{rule}_gain"]
            result["bayes_split"] = {
                "elections": int(len(idx)),
                "full_information_gain": _mean_se(col["gain_best"][idx]),
                "bayes_optimal_gain": _mean_se(star),
                "model_gain": _mean_se(ours),
                "information_gap": _mean_se(col["gain_best"][idx] - star),
                "learning_gap": _mean_se(star - ours),
            }
        models.append(result)
        t = result["test"]
        print(f"{path}: mean gain {t['mean_gain']:+.4f} (tau={tau:.4g}), "
              f"harmful {t['harmful_rate']:.2%}, beneficial {t['beneficial_rate']:.2%}; "
              f"tau=0: {result['test_tau0']['mean_gain']:+.4f}")
    groups = {}
    for r in models:
        groups.setdefault((r["rule"], r["objective"], r["width"]), []).append(r)
    across_seeds = []
    for (rule, objective, width), rs in groups.items():
        entry = {"rule": rule, "objective": objective, "width": width,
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
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.command == "train":
        train(args.data, args.labels, args.rule, args.widths, args.objective, args.seeds,
              args.epochs, args.batch_size, args.lr, args.val_fraction, args.split_seed,
              args.output_dir, args.device)
    else:
        test(args.model, args.data, args.labels, args.batch_size, args.device,
             args.bayes, args.output)


if __name__ == "__main__":
    main()
