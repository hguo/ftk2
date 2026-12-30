#!/usr/bin/env bash
# formal_check.sh — verify the unified Lean4 formalization in formal/
# 1. lake build FormalCore (verified core — must pass, 0 errors)
# 2. lake build Formal      (full 11-module track — surfaces in-progress errors)
# 3. sorry/line report vs ROADMAP 6-step
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Formal Verification Check (unified single-track) ==="
echo "Directory: $SCRIPT_DIR"
echo ""

CORE_OK=false
FULL_OK=false

if command -v lake >/dev/null 2>&1; then
  echo "[lake] found: $(command -v lake) ($(lake --version 2>&1 | head -n1 || echo "version unknown"))"
  echo ""

  echo "[lake] running: lake build FormalCore (verified core — must pass)"
  echo "---"
  if lake build FormalCore; then
    echo "---"
    echo "[lake] FormalCore PASSED — verified core (Det3, QuantBounds, PRS) typechecks."
    CORE_OK=true
  else
    RC=$?
    echo "---"
    echo "[lake] FormalCore FAILED (exit $RC) — verified core is broken, fix before merging."
  fi
  echo ""

  echo "[lake] running: lake build Formal (full 11-module track — in-progress modules surface errors)"
  echo "---"
  if lake build Formal; then
    echo "---"
    echo "[lake] Formal PASSED — all 11 modules typecheck, zero sorry, machine-checked closure."
    FULL_OK=true
  else
    RC=$?
    echo "---"
    echo "[lake] Formal FAILED (exit $RC) — expected while ROADMAP modules are in-progress."
    echo "       Per-module errors above; fixed modules continue to pass via FormalCore."
  fi
  echo ""
else
  echo "[lake] not available — skipping lake build, using sorry-count fallback."
  echo ""
fi

# --- Sorry + line counts ---
echo "=== Sorry / Line Count Report ==="

LEAN_FILES=(./*.lean)
if [ ! -e "${LEAN_FILES[0]}" ]; then
  echo "No .lean files found in $SCRIPT_DIR"
  exit 1
fi

TOTAL_LINES=0
TOTAL_SORRY=0

printf "%-20s %8s %8s\n" "FILE" "LINES" "SORRY"
printf "%-20s %8s %8s\n" "--------------------" "--------" "--------"

for f in "${LEAN_FILES[@]}"; do
  LINES=$(wc -l < "$f" | tr -d ' ')
  SORRY=$( (grep -o -w "sorry" "$f" 2>/dev/null || true) | wc -l | tr -d ' ' )
  printf "%-20s %8s %8s\n" "$(basename "$f")" "$LINES" "$SORRY"
  TOTAL_LINES=$((TOTAL_LINES + LINES))
  TOTAL_SORRY=$((TOTAL_SORRY + SORRY))
done

printf "%-20s %8s %8s\n" "--------------------" "--------" "--------"
printf "%-20s %8s %8s\n" "TOTAL" "$TOTAL_LINES" "$TOTAL_SORRY"
echo ""
echo "total lines: $TOTAL_LINES"
echo "sorry remaining: $TOTAL_SORRY"
echo ""

# --- ROADMAP 6-step reference ---
echo "=== ROADMAP 6-Step Progress ==="
echo "Full final = zero sorry, \`lake build Formal\` passes (see ROADMAP.md)."
echo ""
echo " 1. Int256 kernel    — val=hi*2^128+lo, add/mul256_128/horner preserve Z value (|field|<5e6)"
echo " 2. Prem 1280-bit    — pvs_big per-step content reduction preserves pseudo-remainder sign/root set"
echo " 3. CRT resultant    — 32 primes distinct, M=2^992, Hadamard 917b<992b, signed Sylvester determinant"
echo " 4. Qred/RP1 pairing — h=gcd(P0..P3), Qred=Q/h intervals, sign_at_inf, RP1 0~n_qr perfect matching"
echo " 5. Even-T           — finset_double_count + incidentTets_card_closed + owner_unique -> Even"
echo " 6. G_P manifold     — GP_degree_two (rank=3 generic) -> IsDisjointUnionOfCycles, fan_is_disk"
echo ""
if [ "$CORE_OK" = true ] && [ "$TOTAL_SORRY" -eq 0 ] && [ "$FULL_OK" = true ]; then
  echo "Status: COMPLETE — FormalCore + Formal both pass, 0 sorry."
elif [ "$CORE_OK" = true ]; then
  echo "Status: IN PROGRESS — FormalCore passes, $TOTAL_SORRY sorry remaining in full track; see ROADMAP.md."
else
  echo "Status: BLOCKED — FormalCore failed; verified core must be fixed first."
fi
echo ""
echo "Per-file sorry breakdown above; reduce stepwise per ROADMAP.md (Int256 -> Prem -> CRT -> Qred/RP1 -> EvenT -> G_P)."
