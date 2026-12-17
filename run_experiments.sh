#!/usr/bin/env bash
# The full experiment at the proposal's scale, for one poll size: simulate,
# label, compute the Bayes-optimal benchmark on part of the test set, train
# both objectives for every rule with five seeds, and test every model.
#
# Run:    bash run_experiments.sh
# Quick:  TRAIN=3000 TEST=2000 SEEDS="0 1" EPOCHS=5 BAYES_ELECTIONS=50 DRAWS=200 \
#             bash run_experiments.sh
#
# Settings (environment variables; defaults in brackets):
#   POLL             voters in each poll, election_simulator -t      [5]
#   CANDIDATES       number of candidates                            [15]
#   TRAIN            training + validation elections                 [220000]
#   VAL_FRACTION     share of TRAIN used for validation              [0.0909, i.e. 20,000]
#   TEST             test elections                                  [100000]
#   SEEDS            training seeds                                  ["0 1 2 3 4"]
#   WIDTH            hidden layer width                              [256]
#   EPOCHS, BATCH    epochs and batch size                           [50, 64]
#   BAYES_ELECTIONS  test elections used for the Bayes benchmark     [1000]
#   DRAWS            filled-in elections per Bayes estimate          [2000]
#   PYTHON           interpreter                                     [python3]
# Results (small, meant to be committed) go to results/run_t$POLL; elections,
# labels and checkpoints go to data/run_t$POLL, which git ignores.
set -euo pipefail
cd "$(dirname "$0")"

POLL=${POLL:-5}
CANDIDATES=${CANDIDATES:-15}
TRAIN=${TRAIN:-220000}
VAL_FRACTION=${VAL_FRACTION:-0.0909}
TEST=${TEST:-100000}
SEEDS=${SEEDS:-"0 1 2 3 4"}
WIDTH=${WIDTH:-256}
EPOCHS=${EPOCHS:-50}
BATCH=${BATCH:-64}
BAYES_ELECTIONS=${BAYES_ELECTIONS:-1000}
DRAWS=${DRAWS:-2000}
PYTHON=${PYTHON:-python3}
DATA=data/run_t$POLL
OUT=results/run_t$POLL
mkdir -p "$DATA" "$OUT"

echo "== Simulating $TRAIN training and $TEST test elections, polls of $POLL voters"
$PYTHON election_simulator.py -n "$TRAIN" -t "$POLL" -c "$CANDIDATES" --seed 1 -o "$DATA/train.json"
$PYTHON election_simulator.py -n "$TEST" -t "$POLL" -c "$CANDIDATES" --seed 2 -o "$DATA/test.json"

echo "== Labelling"
$PYTHON make_labels.py "$DATA/train.json" -o "$DATA/train_labels" --seed 11
$PYTHON make_labels.py "$DATA/test.json" -o "$DATA/test_labels" --seed 12

echo "== Bayes-optimal benchmark on the first $BAYES_ELECTIONS test elections"
$PYTHON bayes_benchmark.py --data "$DATA/test.json" --labels "$DATA/test_labels" \
    --elections "$BAYES_ELECTIONS" --draws "$DRAWS" -o "$OUT/bayes.npz"

for rule in av pav phragmen; do
    for objective in value classification; do
        echo "== Training $rule, $objective objective, seeds $SEEDS"
        $PYTHON election_model.py train --data "$DATA/train.json" --labels "$DATA/train_labels" \
            --rule "$rule" --objective "$objective" --widths "$WIDTH" --seeds $SEEDS \
            --epochs "$EPOCHS" --batch-size "$BATCH" --val-fraction "$VAL_FRACTION" \
            --output-dir "$DATA/models"
        cp "$DATA/models/${rule}_${objective}_c${CANDIDATES}_training_results.json" "$OUT/"
        echo "== Testing $rule, $objective objective"
        $PYTHON election_model.py test --data "$DATA/test.json" --labels "$DATA/test_labels" \
            --model "$DATA"/models/${rule}_${objective}_c${CANDIDATES}_w${WIDTH}_s*.pt \
            --bayes "$OUT/bayes.npz" --output "$OUT/test_${rule}_${objective}.json"
    done
done

echo "== Summary (test set; mean over seeds, ± standard deviation across seeds)"
$PYTHON - "$OUT" <<'EOF'
import json, sys
from pathlib import Path

def fmt(d, pct=False):
    if d is None:
        return "-"
    mean, std = d["mean"], d["std"]
    if pct:
        return f"{mean:.1%}" + (f" ± {std:.1%}" if std is not None else "")
    return f"{mean:+.4f}" + (f" ± {std:.4f}" if std is not None else "")

out = Path(sys.argv[1])
print(f"{'rule':9s} {'objective':15s} {'mean gain':>18s} {'harmful':>15s} "
      f"{'beneficial':>15s} {'learning gap':>13s} {'G_full':>8s} {'G* (Bayes)':>11s}")
for path in sorted(out.glob("test_*.json")):
    report = json.loads(path.read_text())
    for g in report["across_seeds"]:
        split = [m["bayes_split"] for m in report["models"]
                 if m["rule"] == g["rule"] and "bayes_split" in m]
        gap = sum(s["learning_gap"]["mean"] for s in split) / len(split) if split else None
        star = split[0]["bayes_optimal_gain"]["mean"] if split else None
        full = report["baselines"][g["rule"]]["full_information_gain"]["mean"]
        print(f"{g['rule']:9s} {g['objective']:15s} {fmt(g['mean_gain']):>18s} "
              f"{fmt(g['harmful_rate'], True):>15s} {fmt(g['beneficial_rate'], True):>15s} "
              f"{(f'{gap:+.4f}' if gap is not None else '-'):>13s} {full:+8.4f} "
              f"{(f'{star:+.4f}' if star is not None else '-'):>11s}")
print("\nLearning gap and G* are on the Bayes subset of the test set; G_full is on all of it.")
EOF
