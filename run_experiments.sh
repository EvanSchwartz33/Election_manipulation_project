#!/usr/bin/env bash
# Width x poll size sweep. Simulates and labels one set of elections, used
# for every poll size, so only the poll size differs. Then all poll sizes run
# at the same time, each in its own process with its own log
# ($DATA/log_k<poll size>.txt): the Bayes-optimal benchmark on part of the
# test set, then both objectives for every rule and width, each tested
# against it. Every poll size writes its own files, so they cannot collide.
#
# Run:    bash run_experiments.sh
# Quick:  TRAIN=2000 TEST=1000 POLLS="0 5" WIDTHS="16 64" EPOCHS=3 BAYES_ELECTIONS=10 \
#             DRAWS=50 DATA=/tmp/sweep OUT=/tmp/sweep_results bash run_experiments.sh
# The proposal's scale: TRAIN=220000 TEST=100000 SEEDS="0 1 2 3 4"
#
# Settings (environment variables; defaults in brackets):
#   POLLS            poll sizes, one set of models per size    ["0 1 2 3 5 7 10"]
#   MIN_VOTERS       every election has at least this many voters (the
#                    simulator's -t); at least the largest poll size   [10]
#   CANDIDATES       number of candidates                              [15]
#   TRAIN            training + validation elections                   [22000]
#   VAL_FRACTION     share of TRAIN used for validation                [0.0909, i.e. 2,000]
#   TEST             test elections                                    [10000]
#   SEEDS            training seeds                                    ["0"]
#   WIDTHS           hidden layer widths                ["16 32 64 128 256 512 1024"]
#   EPOCHS, BATCH    epochs and batch size                             [50, 64]
#   BAYES_ELECTIONS  test elections for the Bayes benchmark, per poll size  [300]
#   DRAWS            random completions per Bayes estimate             [2000]
#   DATA             elections, labels and checkpoints (git ignores data/)  [data/sweep]
#   OUT              results, meant to be committed                    [results/sweep]
#   PYTHON           interpreter                                       [python3]
# Training polls are redrawn every epoch; validation and test polls are drawn
# once (seed 0), the same for every model and for the Bayes benchmark.
set -euo pipefail
cd "$(dirname "$0")"

POLLS=${POLLS:-"0 1 2 3 5 7 10"}
MIN_VOTERS=${MIN_VOTERS:-10}
CANDIDATES=${CANDIDATES:-15}
TRAIN=${TRAIN:-22000}
VAL_FRACTION=${VAL_FRACTION:-0.0909}
TEST=${TEST:-10000}
SEEDS=${SEEDS:-"0"}
WIDTHS=${WIDTHS:-"16 32 64 128 256 512 1024"}
EPOCHS=${EPOCHS:-50}
BATCH=${BATCH:-64}
BAYES_ELECTIONS=${BAYES_ELECTIONS:-300}
DRAWS=${DRAWS:-2000}
DATA=${DATA:-data/sweep}
OUT=${OUT:-results/sweep}
PYTHON=${PYTHON:-python3}
mkdir -p "$DATA" "$OUT"

echo "== Simulating $TRAIN training and $TEST test elections, at least $MIN_VOTERS voters each"
$PYTHON election_simulator.py -n "$TRAIN" -t "$MIN_VOTERS" -c "$CANDIDATES" --seed 1 -o "$DATA/train.json"
$PYTHON election_simulator.py -n "$TEST" -t "$MIN_VOTERS" -c "$CANDIDATES" --seed 2 -o "$DATA/test.json"

echo "== Labelling"
$PYTHON make_labels.py "$DATA/train.json" -o "$DATA/train_labels" --seed 11
$PYTHON make_labels.py "$DATA/test.json" -o "$DATA/test_labels" --seed 12

run_poll_size() {
    k=$1
    echo "== Poll size $k: Bayes-optimal benchmark on the first $BAYES_ELECTIONS test elections"
    $PYTHON bayes_benchmark.py --data "$DATA/test.json" --labels "$DATA/test_labels" \
        --poll-size "$k" --elections "$BAYES_ELECTIONS" --draws "$DRAWS" -o "$OUT/bayes_k$k.npz"
    for rule in av pav phragmen; do
        for objective in value classification; do
            echo "== Poll size $k: training $rule, $objective objective, widths $WIDTHS, seeds $SEEDS"
            $PYTHON election_model.py train --data "$DATA/train.json" --labels "$DATA/train_labels" \
                --rule "$rule" --objective "$objective" --poll-size "$k" --widths $WIDTHS \
                --seeds $SEEDS --epochs "$EPOCHS" --batch-size "$BATCH" \
                --val-fraction "$VAL_FRACTION" --output-dir "$DATA/models"
            cp "$DATA/models/${rule}_${objective}_c${CANDIDATES}_k${k}_training_results.json" "$OUT/"
            echo "== Poll size $k: testing $rule, $objective objective"
            $PYTHON election_model.py test --data "$DATA/test.json" --labels "$DATA/test_labels" \
                --model "$DATA"/models/${rule}_${objective}_c${CANDIDATES}_k${k}_w*_s*.pt \
                --bayes "$OUT/bayes_k$k.npz" --output "$OUT/test_${rule}_${objective}_k$k.json"
        done
    done
    echo "== Poll size $k: done"
}

for k in $POLLS; do
    echo "== Poll size $k: started, log in $DATA/log_k$k.txt"
    run_poll_size "$k" > "$DATA/log_k$k.txt" 2>&1 &
done
wait
echo "== Done: results are in $OUT (a poll size without a 'done' line in its log failed)"
