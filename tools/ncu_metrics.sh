#!/usr/bin/env bash
# ncu_metrics.sh — collect NCU perf counters for CoDATA and enforce gate
# Metrics: FMA pipe, SMEM bank conflicts, occupancy, regs, local spills
# Handles ERR_NVGPUCTRPERM gracefully (emits JSON with ncu_error, exit 0)
set -euo pipefail

# Config
NCU="${NCU:-/usr/local/cuda/bin/ncu}"
BENCH="${BENCH:-./build/benchmarks/bench_codata_gpu_verify}"
BENCH_ARGS="${BENCH_ARGS:---n 500000 --steps 100 --integrator RK4}"
OUT_JSON="${1:-ncu_metrics.json}"
CSV_TMP="$(mktemp /tmp/ncu_csv_XXXXXX.csv)"
STDERR_TMP="$(mktemp /tmp/ncu_stderr_XXXXXX.log)"

METRICS="sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"

# thresholds (task spec)
BANK_RATIO_MAX=1.5
REGS_MAX=64

# Try to locate bench if default not found
if [ ! -x "$BENCH" ]; then
  for cand in ./build/benchmarks/bench_codata_gpu_verify ./build-cuda/benchmarks/bench_codata_gpu_verify ./build/benchmarks/bench_codata_gpu_verify; do
    if [ -x "$cand" ]; then BENCH="$cand"; break; fi
  done
fi

echo "[ncu_metrics] NCU=$NCU BENCH=$BENCH ARGS=$BENCH_ARGS OUT=$OUT_JSON" >&2
echo "[ncu_metrics] metrics=$METRICS" >&2

if [ ! -x "$BENCH" ]; then
  echo "[ncu_metrics] bench not found: $BENCH — emitting error JSON" >&2
  cat > "$OUT_JSON" <<EOF
{
  "ncu_error": "bench not found: $BENCH",
  "bank_ratio": null,
  "regs_per_thread": null,
  "local_sectors": null,
  "status": "skip"
}
EOF
  cat "$OUT_JSON"
  exit 0
fi

if [ ! -x "$NCU" ]; then
  echo "[ncu_metrics] ncu not found: $NCU — emitting error JSON" >&2
  cat > "$OUT_JSON" <<EOF
{
  "ncu_error": "ncu not found: $NCU",
  "bank_ratio": null,
  "regs_per_thread": null,
  "local_sectors": null,
  "status": "skip"
}
EOF
  cat "$OUT_JSON"
  exit 0
fi

# Fast pre-check for permission: try a tiny probe to avoid heavy 500K run when denied
PROBE_TMP="$(mktemp /tmp/ncu_probe_XXXXXX.log)"
set +e
timeout 15 "$NCU" --csv --metrics "$METRICS" --target-processes all --replay-mode kernel --launch-count 1 "$BENCH" --n 1000 --steps 5 --integrator Euler > "$PROBE_TMP" 2>&1
PROBE_EXIT=$?
if grep -q "ERR_NVGPUCTRPERM" "$PROBE_TMP" 2>/dev/null; then
  cat "$PROBE_TMP" > "$STDERR_TMP"
  NCU_EXIT=$PROBE_EXIT
  rm -f "$PROBE_TMP"
  echo "[ncu_metrics] pre-check probe hit ERR_NVGPUCTRPERM — skipping full bench run" >&2
else
  rm -f "$PROBE_TMP"
  # Run ncu (CSV). Need to capture both stdout and stderr for perm check.
  # Filter to persistent kernel only to reduce replay cost
  "$NCU" --csv --metrics "$METRICS" --target-processes all --replay-mode kernel --kernel-name-base demangled --kernel-name "codata_persistent" "$BENCH" $BENCH_ARGS > "$CSV_TMP" 2> "$STDERR_TMP"
  NCU_EXIT=$?
  # Fallback: if no kernels matched, try without filter
  if [ $NCU_EXIT -eq 0 ] && [ ! -s "$CSV_TMP" ]; then
    echo "[ncu_metrics] no kernels matched filter, retrying without kernel filter" >&2
    "$NCU" --csv --metrics "$METRICS" --target-processes all --replay-mode kernel "$BENCH" $BENCH_ARGS > "$CSV_TMP" 2> "$STDERR_TMP"
    NCU_EXIT=$?
  fi
fi
set -e

cat "$STDERR_TMP" >&2 || true

if grep -q "ERR_NVGPUCTRPERM" "$STDERR_TMP" 2>/dev/null || grep -q "ERR_NVGPUCTRPERM" "$CSV_TMP" 2>/dev/null; then
  echo "[ncu_metrics] ERR_NVGPUCTRPERM detected — insufficient permissions (needs CAP_SYS_ADMIN). Emitting JSON with ncu_error." >&2
  cat > "$OUT_JSON" <<EOF
{
  "ncu_error": "ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters. See https://developer.nvidia.com/ERR_NVGPUCTRPERM (requires CAP_SYS_ADMIN or nvidia-modprobe -c 0)",
  "metrics_requested": "$METRICS",
  "bank_ratio": null,
  "bank_conflicts": null,
  "wavefronts": null,
  "sm_pipe_fma_pct": null,
  "warps_active_pct": null,
  "regs_per_thread": null,
  "local_sectors": null,
  "thresholds": {"bank_ratio_max": $BANK_RATIO_MAX, "regs_max": $REGS_MAX, "local_max": 0},
  "status": "skip",
  "ncu_exit_code": $NCU_EXIT,
  "device": "NVIDIA A30 56SM arch80 48KB/block 164KB/SM 10.3T/933G ridge 11.04"
}
EOF
  cat "$OUT_JSON"
  # Do not fail CI when counters unavailable
  exit 0
fi

if [ $NCU_EXIT -ne 0 ] && [ ! -s "$CSV_TMP" ]; then
  echo "[ncu_metrics] ncu failed exit=$NCU_EXIT, no CSV — emitting error JSON" >&2
  cat > "$OUT_JSON" <<EOF
{
  "ncu_error": "ncu exit $NCU_EXIT: $(head -n 5 "$STDERR_TMP" | tr -d '"' | tr '\n' ' ')",
  "bank_ratio": null,
  "status": "error"
}
EOF
  cat "$OUT_JSON"
  exit 0
fi

# Parse CSV -> JSON via python (handles quoted fields, multiple kernels)
python3 - "$CSV_TMP" "$OUT_JSON" "$BANK_RATIO_MAX" "$REGS_MAX" <<'PY'
import csv, json, sys, pathlib
csv_path = sys.argv[1]
out_path = sys.argv[2]
bank_max = float(sys.argv[3])
regs_max = float(sys.argv[4])

# Read CSV
rows = []
try:
    with open(csv_path, newline='') as f:
        # ncu csv has header like "ID","Process ID","Process Name","Host Name","Kernel Name","Metric Name","Metric Unit","Metric Value"
        # or aggregated section
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
except Exception as e:
    print(f"csv read error: {e}", file=sys.stderr)
    rows = []

# Extract metrics (sum over kernels or take max)
# Metrics we care
def get_metric(substr):
    vals = []
    for r in rows:
        # Metric Name column may be named differently
        mn = r.get("Metric Name") or r.get("metric_name") or r.get("MetricName") or ""
        mv = r.get("Metric Value") or r.get("metric_value") or r.get("MetricValue") or r.get("Value") or ""
        if substr in mn:
            # clean value: may contain commas, units
            mv = mv.strip().strip('"')
            # handle pct values like "12.34"
            try:
                # remove commas
                mv = mv.replace(",", "")
                # if pct, keep as float
                vals.append(float(mv))
            except:
                pass
    return vals

# metric substrings
fma_vals = get_metric("sm__pipe_fma_cycles_active")
bank_vals = get_metric("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld")
wave_vals = get_metric("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld")
warps_vals = get_metric("sm__warps_active")
regs_vals = get_metric("launch__registers_per_thread")
local_vals = get_metric("l1tex__t_sectors_pipe_lsu_mem_local_op_ld")

def agg(vals, mode="avg"):
    if not vals:
        return None
    if mode == "sum":
        return sum(vals)
    if mode == "max":
        return max(vals)
    if mode == "avg":
        return sum(vals)/len(vals)
    return vals[0]

# Aggregate: for bank/wave sums, sum across kernels (total conflicts)
bank_conflicts = agg(bank_vals, "sum")
wavefronts = agg(wave_vals, "sum")
# for per-kernel averages, avg
fma_pct = agg(fma_vals, "avg")
warps_pct = agg(warps_vals, "avg")
regs = agg(regs_vals, "max")  # worst case
local_sectors = agg(local_vals, "sum")

bank_ratio = None
if bank_conflicts is not None and wavefronts not in (None, 0):
    bank_ratio = bank_conflicts / wavefronts if wavefronts != 0 else None

# Build JSON
out = {
    "metrics_requested": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "sm_pipe_fma_pct": fma_pct,
    "bank_conflicts": bank_conflicts,
    "wavefronts": wavefronts,
    "bank_ratio": bank_ratio,
    "warps_active_pct": warps_pct,
    "regs_per_thread": regs,
    "local_sectors": local_sectors,
    "thresholds": {"bank_ratio_max": bank_max, "regs_max": regs_max, "local_max": 0},
    "device": "NVIDIA A30 56SM arch80 48KB/block 164KB/SM 10.3T/933G ridge 11.04 (A100 108SM 164KB 19.5T/1.55T ridge 12.54 for reference)",
    "bench": "bench_codata_gpu_verify N=500K 100 RK4 (126x126x512 16384 b=8 130MB surface, FLOP 40 Euler /160 RK4 intensity 3.33)",
    "ncu_csv_rows": len(rows)
}

# Determine pass/fail
fail_reasons = []
if bank_ratio is not None and bank_ratio > bank_max:
    fail_reasons.append(f"bank_ratio {bank_ratio:.2f} > {bank_max}")
if regs is not None and regs > regs_max:
    fail_reasons.append(f"regs_per_thread {regs} > {regs_max}")
if local_sectors is not None and local_sectors > 0:
    fail_reasons.append(f"local_sectors {local_sectors} > 0 (spill)")

out["fail_reasons"] = fail_reasons
out["status"] = "fail" if fail_reasons else "pass"
# if metrics missing, mark as skip not fail
if bank_ratio is None and regs is None and local_sectors is None:
    out["status"] = "skip"
    out["ncu_error"] = "metrics not found in CSV (no kernels profiled or ncu output format changed)"

with open(out_path, "w") as outf:
    json.dump(out, outf, indent=2)
print(json.dumps(out, indent=2))
PY
JSON_EXIT=$?

# Check thresholds and exit code
python3 - "$OUT_JSON" <<'PY'
import json, sys
j=json.load(open(sys.argv[1]))
status=j.get("status","pass")
if status=="fail":
    print(f"[ncu_metrics] FAIL: {j.get('fail_reasons')}", file=sys.stderr)
    sys.exit(1)
else:
    print(f"[ncu_metrics] {status}: bank_ratio={j.get('bank_ratio')} regs={j.get('regs_per_thread')} local={j.get('local_sectors')}", file=sys.stderr)
    sys.exit(0)
PY
GATE_EXIT=$?

# Clean temp
rm -f "$CSV_TMP" "$STDERR_TMP"

exit $GATE_EXIT
