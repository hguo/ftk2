import Lake
open Lake DSL

package formal where
  version := v!"0.1.0"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git" @ "v4.22.0"

-- Unified single-track: all 11 modules (7 original + 4 merged from lean/FTK2/ExactPV).
-- `lake build Formal` builds everything — surfaces real errors (non-vacuous).
-- `lake build FormalCore` builds only the 3 fully-verified arithmetic kernels.
lean_lib Formal where
  srcDir := "."
  roots := #[`ArithModel, `EvenT, `GP, `Int256, `PremCRT, `QredRP1, `QuadDisc, `Det3, `QuantBounds, `PRS, `CRT]

lean_lib FormalCore where
  srcDir := "."
  roots := #[`Det3, `QuantBounds, `PRS]
