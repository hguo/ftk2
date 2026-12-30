-- Formal — umbrella for the unified ExactPV verification track (single Lean track).
-- 11 modules: 7 combinatorial/arithmetic (ArithModel, Int256, QuadDisc, PremCRT,
-- QredRP1, EvenT, GP) + 4 integer-arithmetic kernels (Det3, QuantBounds, PRS, CRT)
-- merged from the former lean/FTK2/ExactPV/ scaffold.
-- No floats, odd-T is always a bug, no Sturm.

import ArithModel
import Int256
import QuadDisc
import PremCRT
import QredRP1
import EvenT
import GP
import Det3
import QuantBounds
import PRS
import CRT
