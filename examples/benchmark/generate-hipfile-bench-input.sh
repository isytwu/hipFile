#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Generate input file for hipfile_benchmark (O_DIRECT-friendly).

Usage:
  bash generate-hipfile-bench-input.sh --output <path> [options]

Options:
  --output <path>               Output file path (required)
  --buffer-size <bytes>         Msg size, default: 32768
  --transfer-batch-size <n>     Batch size, default: 256
  --all                         Match benchmark --all (msg size sweep)
  --sweep-start-size <bytes>    Default: 8
  --sweep-max-size <bytes>      Default: 1048576
  --all-batch                   Match benchmark --all-batch
  --max-sweep-batch <n>         Default: 32768
  --block-size <bytes>          O_DIRECT alignment unit, default: 4096
  --fill <zero|random>          File content pattern, default: random
  -h, --help                    Show help

The script computes:
  required_bytes = max_msg_size * max_batch_size
  aligned_bytes  = ceil(required_bytes / block_size) * block_size
EOF
}

is_positive_int() {
  [[ "${1:-}" =~ ^[1-9][0-9]*$ ]]
}

align_up() {
  local value="$1"
  local align="$2"
  echo $(( (value + align - 1) / align * align ))
}

OUTPUT=""
BUFFER_SIZE=32768
TRANSFER_BATCH_SIZE=256
SWEEP=0
SWEEP_START_SIZE=8
SWEEP_MAX_SIZE=$((2**20))
SWEEP_BATCH=0
MAX_SWEEP_BATCH=32768
BLOCK_SIZE=4096
FILL_MODE="random"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      OUTPUT="${2:-}"
      shift 2
      ;;
    --buffer-size)
      BUFFER_SIZE="${2:-}"
      shift 2
      ;;
    --transfer-batch-size)
      TRANSFER_BATCH_SIZE="${2:-}"
      shift 2
      ;;
    --all)
      SWEEP=1
      shift
      ;;
    --sweep-start-size)
      SWEEP_START_SIZE="${2:-}"
      shift 2
      ;;
    --sweep-max-size)
      SWEEP_MAX_SIZE="${2:-}"
      shift 2
      ;;
    --all-batch)
      SWEEP_BATCH=1
      shift
      ;;
    --max-sweep-batch)
      MAX_SWEEP_BATCH="${2:-}"
      shift 2
      ;;
    --block-size)
      BLOCK_SIZE="${2:-}"
      shift 2
      ;;
    --fill)
      FILL_MODE="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$OUTPUT" ]]; then
  echo "--output is required" >&2
  usage
  exit 1
fi

for v in "$BUFFER_SIZE" "$TRANSFER_BATCH_SIZE" "$SWEEP_START_SIZE" "$SWEEP_MAX_SIZE" "$MAX_SWEEP_BATCH" "$BLOCK_SIZE"; do
  if ! is_positive_int "$v"; then
    echo "All size/count options must be positive integers" >&2
    exit 1
  fi
done

if (( SWEEP_START_SIZE > SWEEP_MAX_SIZE )); then
  echo "--sweep-start-size must be <= --sweep-max-size" >&2
  exit 1
fi

if [[ "$FILL_MODE" != "zero" && "$FILL_MODE" != "random" ]]; then
  echo "--fill must be zero or random" >&2
  exit 1
fi

MAX_MSG_SIZE="$BUFFER_SIZE"
if (( SWEEP == 1 )) && (( SWEEP_MAX_SIZE > MAX_MSG_SIZE )); then
  MAX_MSG_SIZE="$SWEEP_MAX_SIZE"
fi

MAX_BATCH_SIZE="$TRANSFER_BATCH_SIZE"
if (( SWEEP_BATCH == 1 )) && (( MAX_SWEEP_BATCH > MAX_BATCH_SIZE )); then
  MAX_BATCH_SIZE="$MAX_SWEEP_BATCH"
fi

REQUIRED_BYTES=$(( MAX_MSG_SIZE * MAX_BATCH_SIZE ))
ALIGNED_BYTES="$(align_up "$REQUIRED_BYTES" "$BLOCK_SIZE")"

mkdir -p "$(dirname "$OUTPUT")"

if [[ "$FILL_MODE" == "zero" ]]; then
  truncate -s "$ALIGNED_BYTES" "$OUTPUT"
else
  # Use dd for deterministic byte count; conv=fsync helps flush before benchmark.
  dd if=/dev/urandom of="$OUTPUT" bs="$BLOCK_SIZE" count=$(( ALIGNED_BYTES / BLOCK_SIZE )) conv=fsync status=progress
fi

echo "Generated: $OUTPUT"
echo "  max_msg_size:   $MAX_MSG_SIZE"
echo "  max_batch_size: $MAX_BATCH_SIZE"
echo "  required_bytes: $REQUIRED_BYTES"
echo "  aligned_bytes:  $ALIGNED_BYTES"
echo
echo "Run benchmark example:"
echo "  hipfile_benchmark --op-type read --src-file \"$OUTPUT\" --buffer-size $BUFFER_SIZE --transfer-batch-size $TRANSFER_BATCH_SIZE --iters 128"
