"""Propositional (CNF) encoding of Sudoku.

Variable x(r, c, d) is true iff cell (r, c) holds digit d.
    r, c in 0..8, d in 1..9  ->  DIMACS variable 81*r + 9*c + d  (1..729)

Two encodings are provided:

* ``extended`` (default): every cell has exactly one digit and every
  row / column / box contains every digit exactly once.  Redundant, but the
  extra "at least once" clauses give the solver more unit propagation.
* ``minimal``: every cell has at least one digit and no digit repeats in a
  row / column / box.  Logically equivalent for a 9x9 grid.
"""

from itertools import combinations

N = 9
NUM_VARS = N * N * N


def var(r, c, d):
    """DIMACS variable for 'cell (r, c) holds digit d' (r, c 0-based, d 1..9)."""
    return 81 * r + 9 * c + d


def decode(v):
    """Inverse of :func:`var`: returns (r, c, d)."""
    v -= 1
    return v // 81, (v // 9) % 9, v % 9 + 1


def units():
    """The 27 units (rows, columns, boxes) as lists of (r, c) cells."""
    rows = [[(r, c) for c in range(N)] for r in range(N)]
    cols = [[(r, c) for r in range(N)] for c in range(N)]
    boxes = [
        [(br + i, bc + j) for i in range(3) for j in range(3)]
        for br in range(0, N, 3)
        for bc in range(0, N, 3)
    ]
    return rows + cols + boxes


def sudoku_clauses(encoding="extended"):
    """Clauses expressing the Sudoku rules (no clues)."""
    if encoding not in ("extended", "minimal"):
        raise ValueError(f"unknown encoding {encoding!r}")
    clauses = []
    for r in range(N):
        for c in range(N):
            # at least one digit per cell
            clauses.append([var(r, c, d) for d in range(1, 10)])
            if encoding == "extended":
                # at most one digit per cell
                for d1, d2 in combinations(range(1, 10), 2):
                    clauses.append([-var(r, c, d1), -var(r, c, d2)])
    for unit in units():
        for d in range(1, 10):
            if encoding == "extended":
                # digit d appears at least once in the unit
                clauses.append([var(r, c, d) for r, c in unit])
            # digit d appears at most once in the unit
            for (r1, c1), (r2, c2) in combinations(unit, 2):
                clauses.append([-var(r1, c1, d), -var(r2, c2, d)])
    return clauses


def clue_literals(grid):
    """Unit literals fixing the given clues (0 = blank)."""
    return [var(r, c, grid[r][c]) for r in range(N) for c in range(N) if grid[r][c]]


def puzzle_cnf(grid, encoding="extended"):
    """Complete CNF for a puzzle: rules + one unit clause per clue."""
    return sudoku_clauses(encoding) + [[lit] for lit in clue_literals(grid)]


def model_to_grid(model):
    """Turn a model (dict var->bool or list indexed by var) into a 9x9 grid."""
    grid = [[0] * N for _ in range(N)]
    for v in range(1, NUM_VARS + 1):
        if model[v]:
            r, c, d = decode(v)
            grid[r][c] = d
    return grid


def to_dimacs(clauses, num_vars=NUM_VARS, comments=()):
    """Serialise clauses in DIMACS CNF format (for external solvers / checking)."""
    lines = [f"c {text}" for text in comments]
    lines.append(f"p cnf {num_vars} {len(clauses)}")
    lines += [" ".join(map(str, cl)) + " 0" for cl in clauses]
    return "\n".join(lines) + "\n"


def from_dimacs(text):
    """Parse DIMACS CNF text back to ``(clauses, num_vars)``.

    Inverse of :func:`to_dimacs`; lets an exported puzzle be loaded by the
    from-scratch solvers (or checked by an external SAT tool) without
    going through the Sudoku encoding.  Raises ValueError on a missing or
    malformed ``p cnf`` header, an unterminated clause, or a literal
    outside ``1..num_vars``.
    """
    num_vars = num_clauses = None
    clauses, current = [], []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("c"):
            continue
        if line == "%":
            break
        if line.startswith("p"):
            parts = line.split()
            if len(parts) != 4 or parts[1] != "cnf":
                raise ValueError(f"line {lineno}: expected 'p cnf <vars> <clauses>'")
            num_vars, num_clauses = int(parts[2]), int(parts[3])
            continue
        if num_vars is None:
            raise ValueError(f"line {lineno}: clause before 'p cnf' header")
        for tok in line.split():
            lit = int(tok)
            if lit == 0:
                clauses.append(current)
                current = []
            elif not 1 <= abs(lit) <= num_vars:
                raise ValueError(f"line {lineno}: literal {lit} outside 1..{num_vars}")
            else:
                current.append(lit)
    if num_vars is None:
        raise ValueError("missing 'p cnf' header")
    if current:
        raise ValueError("unterminated clause (missing trailing 0)")
    if num_clauses is not None and len(clauses) != num_clauses:
        raise ValueError(f"header declares {num_clauses} clauses, found {len(clauses)}")
    return clauses, num_vars
