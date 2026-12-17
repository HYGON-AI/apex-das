#!/usr/bin/env bash
set -euo pipefail

# Run the checkout containing this script, even when invoked from another directory.
cd "$(dirname -- "$0")/../../.."
JIT_CONDITION="${2:-}"
sh tests/jit_build/build.sh condition "$JIT_CONDITION"

# pipefail preserves the test exit status even if tail succeeds.
TEST_RESULTS=$(bash -eo pipefail tests/jit_build/run_tests.sh condition "$JIT_CONDITION" | tail -n 1)
if [[ ! $TEST_RESULTS =~ ^[0-9]+([[:space:]]+[0-9]+){3}$ ]]; then
    echo "Invalid JIT test results for condition $JIT_CONDITION: $TEST_RESULTS" >&2
    exit 1
fi

read -r FAILED_TESTS FAILED_TESTS2 BUILT_SO_COUNT TORCH_EXTENSIONS_COUNT <<< "$TEST_RESULTS"
printf '%s,%s,%s,%s,%s\n' "$JIT_CONDITION" "$FAILED_TESTS" "$FAILED_TESTS2" \
    "$BUILT_SO_COUNT" "$TORCH_EXTENSIONS_COUNT" >> ../results_jit_unit_test.csv
