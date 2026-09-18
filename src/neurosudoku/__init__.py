"""Neurosymbolic Sudoku solver (AID 851 project).

Pipeline:
    board image --(CNN, neural)--> per-cell digit probabilities
                --(CNF encoding)--> propositional formula
                --(CDCL SAT solver, symbolic)--> solution or UNSAT core
                --(core-guided repair)--> corrected reading + solution
"""

__all__ = ["cnf", "sat", "sudoku", "render", "perception", "neurosymbolic"]
