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
#   POLL             voters in her poll (each model's poll size)     [5]
#                    Training polls are redrawn every epoch; validation and test
#                    polls are fixed. The simulator gets -t $POLL so that every
#                    election has at least that many voters.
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
    --poll-size "$POLL" --elections "$BAYES_ELECTIONS" --draws "$DRAWS" -o "$OUT/bayes.npz"

for rule in av pav phragmen; do
    for objective in value classification; do
        echo "== Training $rule, $objective objective, seeds $SEEDS"
        $PYTHON election_model.py train --data "$DATA/train.json" --labels "$DATA/train_labels" \
            --rule "$rule" --objective "$objective" --poll-size "$POLL" --widths "$WIDTH" --seeds $SEEDS \
            --epochs "$EPOCHS" --batch-size "$BATCH" --val-fraction "$VAL_FRACTION" \
            --output-dir "$DATA/models"
        cp "$DATA/models/${rule}_${objective}_c${CANDIDATES}_k${POLL}_training_results.json" "$OUT/"
        echo "== Testing $rule, $objective objective"
        $PYTHON election_model.py test --data "$DATA/test.json" --labels "$DATA/test_labels" \
            --model "$DATA"/models/${rule}_${objective}_c${CANDIDATES}_k${POLL}_w${WIDTH}_s*.pt \
            --bayes "$OUT/bayes.npz" --output "$OUT/test_${rule}_${objective}.json"
    done
done

echo "== Done: per-model results and summaries across seeds are in $OUT"
