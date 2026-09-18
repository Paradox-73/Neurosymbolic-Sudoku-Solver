"""Replay the two worked examples of the lecture "Reasoning with DPLL and CDCL"
with our own solvers and print the M / C / rule tables.

    python scripts/trace_lecture_examples.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neurosudoku.sat import CDCLSolver, DPLLSolver  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

print("DPLL example: Δ0 = {{1,¬2}, {¬1,¬2}, {2,3}, {¬3,2}, {1,4}}")
d = DPLLSolver(4, [[1, -2], [-1, -2], [2, 3], [-3, 2], [1, 4]], trace=True)
print("result:", "SAT" if d.solve() else "UNSAT")
print(d.format_trace())

print("\nCDCL example: Δ = {C1:{1}, C2:{¬1,2}, C3:{¬3,4}, C4:{¬5,¬6}, C5:{¬1,¬5,7}, C6:{¬2,¬5,6,¬7}}")
c = CDCLSolver(7, [[1], [-1, 2], [-3, 4], [-5, -6], [-1, -5, 7], [-2, -5, 6, -7]],
               decision="ordered", trace=True)
print("result:", "SAT" if c.solve() else "UNSAT")
print(c.format_trace())
print("model:", [v if c.model[v] else -v for v in range(1, 8)])
