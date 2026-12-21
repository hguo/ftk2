import Lake
open Lake DSL

package ftk2_lean where
  version := v!"0.1.0"
  description := "FTK2 ExactPV integer arithmetic verification"
  keywords := #["verification", "exact-pv", "integer-arithmetic"]
  -- Mathlib is optional: to enable, uncomment the require below and run `lake update`.
  -- lean-toolchain must match the mathlib commit's toolchain (see lake-manifest.json).
  -- When offline or without mathlib cache, build succeeds with std-only proofs.
  -- require mathlib from git "https://github.com/leanprover-community/mathlib4.git"

lean_lib FTK2 where
  srcDir := "."
  roots := #[`FTK2]
