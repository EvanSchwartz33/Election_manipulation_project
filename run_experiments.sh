#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

FRACTIONS=${FRACTIONS:-"0 0.25 0.5 0.75 1"}
RESUME=${RESUME:-0}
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
export PYTHONUNBUFFERED=1
mkdir -p "$DATA" "$OUT"

if [ "$RESUME" != 1 ]; then
    echo "== Simulating $TRAIN training and $TEST test elections, at least $MIN_VOTERS voters each"
    $PYTHON election_simulator.py -n "$TRAIN" -t "$MIN_VOTERS" -c "$CANDIDATES" --seed 1 -o "$DATA/train.json"
    $PYTHON election_simulator.py -n "$TEST" -t "$MIN_VOTERS" -c "$CANDIDATES" --seed 2 -o "$DATA/test.json"

    echo "== Labelling"
    $PYTHON make_labels.py "$DATA/train.json" -o "$DATA/train_labels" --seed 11
    $PYTHON make_labels.py "$DATA/test.json" -o "$DATA/test_labels" --seed 12

    for f in $FRACTIONS; do
        f=$(printf '%g' "$f")
        echo "== Poll fraction $f: Bayes-optimal benchmark on the first $BAYES_ELECTIONS test elections, log in $DATA/log_f${f}_bayes.txt"
        $PYTHON bayes_benchmark.py --data "$DATA/test.json" --labels "$DATA/test_labels" \
            --poll-fraction "$f" --elections "$BAYES_ELECTIONS" --draws "$DRAWS" \
            -o "$OUT/bayes_f$f.npz" > "$DATA/log_f${f}_bayes.txt" 2>&1 &
    done
    wait
fi

run_rule() {
    f=$1
    rule=$2
    for objective in value classification; do
        if [ "$RESUME" = 1 ] && [ -f "$OUT/test_${rule}_${objective}_f$f.json" ]; then
            echo "== Poll fraction $f, $rule: $objective objective already finished, skipped"
            continue
        fi
        echo "== Poll fraction $f, $rule: training $objective objective, widths $WIDTHS, seeds $SEEDS"
        $PYTHON election_model.py train --data "$DATA/train.json" --labels "$DATA/train_labels" \
            --rule "$rule" --objective "$objective" --poll-fraction "$f" --widths $WIDTHS \
            --seeds $SEEDS --epochs "$EPOCHS" --batch-size "$BATCH" \
            --val-fraction "$VAL_FRACTION" --output-dir "$DATA/models"
        cp "$DATA/models/${rule}_${objective}_c${CANDIDATES}_f${f}_training_results.json" "$OUT/"
        echo "== Poll fraction $f, $rule: testing $objective objective"
        $PYTHON election_model.py test --data "$DATA/test.json" --labels "$DATA/test_labels" \
            --model "$DATA"/models/${rule}_${objective}_c${CANDIDATES}_f${f}_w*_s*.pt \
            --bayes "$OUT/bayes_f$f.npz" --output "$OUT/test_${rule}_${objective}_f$f.json"
    done
    echo "== Poll fraction $f, $rule: done"
}

for f in $FRACTIONS; do
    f=$(printf '%g' "$f")
    for rule in av pav phragmen; do
        echo "== Poll fraction $f, $rule: started, log in $DATA/log_f${f}_$rule.txt"
        run_rule "$f" "$rule" > "$DATA/log_f${f}_$rule.txt" 2>&1 &
    done
done
wait
echo "== Done: results are in $OUT"
