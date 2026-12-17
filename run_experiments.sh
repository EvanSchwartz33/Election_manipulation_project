#!/usr/bin/env bash
# Width x poll fraction sweep. Simulates and labels one set of elections,
# used for every poll fraction, so only the poll differs. A poll fraction f
# shows her round(f * n) of the n other voters (0 = no information, 1 = full
# information). All fractions run at the same time, each in its own process
# with its own log ($DATA/log_f<fraction>.txt): the Bayes-optimal benchmark
# on part of the test set, then both objectives for every rule and width,
# each tested against it. Every fraction writes its own files.
#
# Run:    bash run_experiments.sh
# Quick:  TRAIN=2000 TEST=1000 FRACTIONS="0 0.5" WIDTHS="16 64" EPOCHS=3 BAYES_ELECTIONS=10 \
#             DRAWS=50 DATA=/tmp/sweep OUT=/tmp/sweep_results bash run_experiments.sh
# The proposal's scale: TRAIN=220000 TEST=100000 SEEDS="0 1 2 3 4"
#
# Settings (environment variables; defaults in brackets):
#   FRACTIONS        poll fractions, one set of models each      ["0 0.25 0.5 0.75 1"]
#   MIN_VOTERS       minimum voters per election (the simulator's -t; it
#                    never goes below 5, and the maximum is 20)        [5]
#   CANDIDATES       number of candidates                              [15]
#   TRAIN            training + validation elections                   [22000]
#   VAL_FRACTION     share of TRAIN used for validation                [0.0909, i.e. 2,000]
#   TEST             test elections                                    [10000]
#   SEEDS            training seeds                                    ["0"]
#   WIDTHS           hidden layer widths                ["16 32 64 128 256 512 1024"]
#   EPOCHS, BATCH    epochs and batch size                             [50, 64]
#   BAYES_ELECTIONS  test elections for the Bayes benchmark, per fraction   [300]
#   DRAWS            random completions per Bayes estimate             [2000]
#   DATA             elections, labels and checkpoints (git ignores data/)  [data/sweep]
#   OUT              results, meant to be committed                    [results/sweep]
#   PYTHON           interpreter                                       [python3]
# Training polls are redrawn every epoch; validation and test polls are drawn
# once (seed 0), the same for every model and for the Bayes benchmark.
set -euo pipefail
cd "$(dirname "$0")"

FRACTIONS=${FRACTIONS:-"0 0.25 0.5 0.75 1"}
MIN_VOTERS=${MIN_VOTERS:-5}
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

run_fraction() {
    f=$(printf '%g' "$1")   # same spelling as the file names election_model.py writes
    echo "== Poll fraction $f: Bayes-optimal benchmark on the first $BAYES_ELECTIONS test elections"
    $PYTHON bayes_benchmark.py --data "$DATA/test.json" --labels "$DATA/test_labels" \
        --poll-fraction "$f" --elections "$BAYES_ELECTIONS" --draws "$DRAWS" -o "$OUT/bayes_f$f.npz"
    for rule in av pav phragmen; do
        for objective in value classification; do
            echo "== Poll fraction $f: training $rule, $objective objective, widths $WIDTHS, seeds $SEEDS"
            $PYTHON election_model.py train --data "$DATA/train.json" --labels "$DATA/train_labels" \
                --rule "$rule" --objective "$objective" --poll-fraction "$f" --widths $WIDTHS \
                --seeds $SEEDS --epochs "$EPOCHS" --batch-size "$BATCH" \
                --val-fraction "$VAL_FRACTION" --output-dir "$DATA/models"
            cp "$DATA/models/${rule}_${objective}_c${CANDIDATES}_f${f}_training_results.json" "$OUT/"
            echo "== Poll fraction $f: testing $rule, $objective objective"
            $PYTHON election_model.py test --data "$DATA/test.json" --labels "$DATA/test_labels" \
                --model "$DATA"/models/${rule}_${objective}_c${CANDIDATES}_f${f}_w*_s*.pt \
                --bayes "$OUT/bayes_f$f.npz" --output "$OUT/test_${rule}_${objective}_f$f.json"
        done
    done
    echo "== Poll fraction $f: done"
}

for f in $FRACTIONS; do
    f=$(printf '%g' "$f")
    echo "== Poll fraction $f: started, log in $DATA/log_f$f.txt"
    run_fraction "$f" > "$DATA/log_f$f.txt" 2>&1 &
done
wait
echo "== Done: results are in $OUT (a fraction without a 'done' line in its log failed)"
