#!/usr/bin/env bash
# Functional tests: run the real my_torch_analyzer binary and check outputs and exit codes.
# Usage: tests/functional.sh [NETWORK.nn] [DATASET_DIR]
#   NETWORK.nn   trained network used to report accuracy on DATASET_DIR (default: my_torch_network_full.nn)
#   DATASET_DIR  dataset with labelled boards (default: DOCS/dataset)

cd "$(dirname "$0")/.." || exit 1
ANALYZER=./my_torch_analyzer
NETWORK=${1:-my_torch_network_full.nn}
DATASET=${2:-DOCS/dataset}
SAMPLE=2000
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
PASSED=0
FAILED=0

pass() { PASSED=$((PASSED + 1)); echo "  ok    $1"; }
fail() { FAILED=$((FAILED + 1)); echo "  FAIL  $1"; }

# expect NAME CODE ARGS...: exit code is CODE; on 84, stdout is empty and stderr is not
expect() {
    local name=$1 code=$2
    shift 2
    "$ANALYZER" "$@" > "$TMP/out" 2> "$TMP/err"
    local got=$?
    if [ "$got" -ne "$code" ]; then
        fail "$name (exit $got, expected $code)"
    elif [ "$code" -eq 84 ] && { [ -s "$TMP/out" ] || [ ! -s "$TMP/err" ]; }; then
        fail "$name (error must be on stderr only)"
    else
        pass "$name"
    fi
}

make -s re > /dev/null || { echo "make failed"; exit 1; }

cat > "$TMP/boards.txt" << 'EOF'
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 Nothing
8/8/R2k4/4r1p1/8/5K2/5P2/8 b - - 7 59 Check White
rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3 Check White
rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3 Checkmate Black
8/8/8/8/8/8/8/k1K5 w - - 0 1 Nothing
4k3/4Q3/4K3/8/8/8/8/8 b - - 0 1 Checkmate White
EOF
cut -d' ' -f1-6 "$TMP/boards.txt" > "$TMP/nolabel.txt"
printf '%s\n' "8/8/8/8/8/8/8/k1K5 w - - 0 1" "8/8/8 w - - 0 1" > "$TMP/badfen.txt"
printf '%s\n' "8/8/8/8/8/8/8/k1K5 w - - 0 1 Stalemate" > "$TMP/badlabel.txt"
: > "$TMP/empty.txt"
echo "not a network" > "$TMP/bad.nn"

python3 - "$TMP" << 'EOF' || { echo "cannot create test networks"; exit 1; }
import sys
import numpy as np
sys.path.insert(0, ".")
from analyzer import fen, labels
from my_torch import activations, config, losses, serialization
from my_torch.layers import Dense
from my_torch.network import Network

tmp = sys.argv[1]
training = config.load("configs/train.conf")
training["epochs"] = 2
for name, inputs, outputs in [("blank", fen.INPUT_SIZE, 5), ("wrong_input", 10, 5), ("wrong_output", fen.INPUT_SIZE, 3)]:
    rng = np.random.default_rng(0)
    layers = [Dense.create(inputs, 16, "he_normal", rng), activations.ReLU(), Dense.create(16, outputs, "he_normal", rng)]
    metadata = {"classes": labels.CLASSES, "input_size": inputs, "training": training}
    serialization.save(Network(layers, losses.CrossEntropy(), metadata), f"{tmp}/{name}.nn")
EOF
BLANK="$TMP/blank.nn"

echo "help and usage errors"
expect "--help" 0 --help
grep -q "^USAGE" "$TMP/out" && pass "--help prints USAGE" || fail "--help prints USAGE"
expect "no argument" 84
expect "files without mode" 84 "$BLANK" "$TMP/boards.txt"
expect "--predict and --train" 84 --predict --train "$BLANK" "$TMP/boards.txt"
expect "--save without --train" 84 --predict --save "$TMP/x.nn" "$BLANK" "$TMP/boards.txt"
expect "--save without value" 84 --train "$BLANK" "$TMP/boards.txt" --save
expect "unknown option" 84 --predict --verbose "$BLANK" "$TMP/boards.txt"
expect "only LOADFILE" 84 --predict "$BLANK"
expect "too many files" 84 --predict "$BLANK" "$TMP/boards.txt" "$TMP/boards.txt"

echo "file errors"
expect "missing LOADFILE" 84 --predict "$TMP/missing.nn" "$TMP/boards.txt"
expect "missing CHESSFILE" 84 --predict "$BLANK" "$TMP/missing.txt"
expect "directory as CHESSFILE" 84 --predict "$BLANK" "$TMP"
expect "corrupted network" 84 --predict "$TMP/bad.nn" "$TMP/boards.txt"
expect "network with wrong input size" 84 --predict "$TMP/wrong_input.nn" "$TMP/boards.txt"
expect "network with wrong output size" 84 --predict "$TMP/wrong_output.nn" "$TMP/boards.txt"
expect "empty CHESSFILE" 84 --predict "$BLANK" "$TMP/empty.txt"
expect "invalid FEN" 84 --predict "$BLANK" "$TMP/badfen.txt"
grep -q ":2:" "$TMP/err" && pass "invalid FEN reports its line" || fail "invalid FEN reports its line"
expect "train without labels" 84 --train "$BLANK" "$TMP/nolabel.txt"
expect "train with unknown label" 84 --train "$BLANK" "$TMP/badlabel.txt"

echo "predict"
expect "predict with labels" 0 --predict "$BLANK" "$TMP/boards.txt"
cp "$TMP/out" "$TMP/with_labels.out"
expect "predict without labels" 0 --predict "$BLANK" "$TMP/nolabel.txt"
[ "$(wc -l < "$TMP/out")" -eq "$(wc -l < "$TMP/boards.txt")" ] \
    && pass "one line per board" || fail "one line per board"
cmp -s "$TMP/out" "$TMP/with_labels.out" \
    && pass "expected output is ignored" || fail "expected output is ignored"
grep -vqxE "Nothing|Check White|Check Black|Checkmate White|Checkmate Black" "$TMP/out" \
    && fail "only valid answers" || pass "only valid answers"

echo "train"
cp "$BLANK" "$TMP/load.nn"
before=$(md5sum < "$TMP/load.nn")
expect "train with --save" 0 --train --save "$TMP/saved.nn" "$TMP/load.nn" "$TMP/boards.txt"
[ -f "$TMP/saved.nn" ] && pass "SAVEFILE created" || fail "SAVEFILE created"
[ "$(md5sum < "$TMP/load.nn")" = "$before" ] && pass "LOADFILE untouched" || fail "LOADFILE untouched"
expect "trained network predicts" 0 --predict "$TMP/saved.nn" "$TMP/nolabel.txt"
expect "train without --save" 0 --train "$TMP/load.nn" "$TMP/boards.txt"
[ "$(md5sum < "$TMP/load.nn")" != "$before" ] && pass "LOADFILE overwritten" || fail "LOADFILE overwritten"

if [ -f "$NETWORK" ] && [ -d "$DATASET" ]; then
    echo "accuracy of $NETWORK on $SAMPLE boards of $DATASET"
    cat "$DATASET"/*/*.txt | awk 'NF' | shuf -n "$SAMPLE" --random-source=<(openssl enc -aes-256-ctr -pass pass:0 -nosalt < /dev/zero 2> /dev/null) > "$TMP/sample.txt"
    expect "predict on dataset sample" 0 --predict "$NETWORK" "$TMP/sample.txt"
    cut -d' ' -f7- "$TMP/sample.txt" | paste -d'|' - "$TMP/out" \
        | awk -F'|' '{ n++; if ($1 == $2) ok++ } END { printf "  accuracy: %.1f%% (%d/%d)\n", 100 * ok / n, ok, n }'
else
    echo "no $NETWORK or $DATASET: accuracy check skipped"
fi

echo "$PASSED passed, $FAILED failed"
[ "$FAILED" -eq 0 ]
