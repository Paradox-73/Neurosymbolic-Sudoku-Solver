"""Sudoku utilities built on the SAT solver: parsing, checking, an incremental
SAT "oracle" (clues passed as assumptions), uniqueness checking and a puzzle
generator."""

import random

from .cnf import N, var, decode, sudoku_clauses, model_to_grid, units
from .sat import CDCLSolver

# Well-known hard instances (verified unique by tests/test_sudoku.py).
CLASSIC = {
    # Published by Arto Inkala (2012) as "the world's hardest Sudoku".
    "inkala_2012": "800000000003600000070090200050007000000045700000100030001000068008500010090000400",
    # A 17-clue puzzle (17 is the minimum number of clues for a unique solution).
    "clues17": "000000010400000000020000000000050407008000300001090000300400200050100000000806000",
}


def parse(text):
    """81-character string ('0' or '.' = blank) -> 9x9 list of ints."""
    chars = [ch for ch in text if ch in "0123456789."]
    if len(chars) != 81:
        raise ValueError("a puzzle needs exactly 81 cells")
    vals = [0 if ch == "." else int(ch) for ch in chars]
    return [vals[9 * r: 9 * r + 9] for r in range(N)]


def to_string(grid):
    return "".join(str(d) for row in grid for d in row)


def pretty(grid, highlight=()):
    """Text rendering; cells in ``highlight`` are wrapped in brackets."""
    hl = set(highlight)
    lines = []
    for r in range(N):
        if r and r % 3 == 0:
            lines.append("------+-------+------")
        cells = []
        for c in range(N):
            s = str(grid[r][c]) if grid[r][c] else "."
            if (r, c) in hl:
                s = f"[{s}]"
            cells.append(s)
            if c in (2, 5):
                cells.append("|")
        lines.append(" ".join(cells))
    return "\n".join(lines)


def clues_of(grid):
    return {(r, c): grid[r][c] for r in range(N) for c in range(N) if grid[r][c]}


def is_valid_solution(grid):
    for unit in units():
        if sorted(grid[r][c] for r, c in unit) != list(range(1, 10)):
            return False
    return True


def respects_clues(puzzle, solution):
    return all(solution[r][c] == d for (r, c), d in clues_of(puzzle).items())


class SudokuOracle:
    """Incremental SAT oracle.

    The Sudoku rules are loaded once; the clues of each query are passed as
    *assumptions*, so learned clauses are reused across queries and an
    inconsistent set of clues yields an UNSAT core: a subset of the clues that
    together contradict the rules.
    """

    def __init__(self, encoding="extended", **solver_kw):
        self.solver = CDCLSolver(N ** 3, sudoku_clauses(encoding), **solver_kw)
        self.calls = 0

    def solve(self, clues):
        """clues: dict (r, c) -> digit. Returns (status, grid or None, core cells)."""
        self.calls += 1
        assumptions = [var(r, c, d) for (r, c), d in clues.items()]
        st = self.solver.solve(assumptions)
        if st:
            return True, model_to_grid(self.solver.model), []
        core = [decode(l)[:2] for l in (self.solver.core or [])]
        return st, None, core

    def solutions(self, clues, limit=2):
        """Up to ``limit`` distinct solutions (2 is enough to decide uniqueness)."""
        found, activators = [], []
        base = [var(r, c, d) for (r, c), d in clues.items()]
        free = [(r, c) for r in range(N) for c in range(N) if (r, c) not in clues]
        try:
            while len(found) < limit:
                self.calls += 1
                if not self.solver.solve(base + activators):
                    break
                grid = model_to_grid(self.solver.model)
                found.append(grid)
                # block this solution; the clause is switched on by activator b
                b = self.solver.new_var()
                self.solver.add_clause([-b] + [-var(r, c, grid[r][c]) for r, c in free])
                activators.append(b)
        finally:
            for b in activators:  # switch the blocking clauses off for good
                self.solver.add_clause([-b])
        return found

    def is_unique(self, clues, solution):
        """True iff ``solution`` is the only completion of ``clues``."""
        free = [(r, c) for r in range(N) for c in range(N) if (r, c) not in clues]
        if not free:
            return True
        b = self.solver.new_var()
        self.solver.add_clause([-b] + [-var(r, c, solution[r][c]) for r, c in free])
        self.calls += 1
        st = self.solver.solve([var(r, c, d) for (r, c), d in clues.items()] + [b])
        self.solver.add_clause([-b])
        return st is False


def solve_grid(grid, encoding="extended", **solver_kw):
    """Solve a puzzle given as a grid. Returns (solution or None, solver stats)."""
    oracle = SudokuOracle(encoding, **solver_kw)
    st, sol, _ = oracle.solve(clues_of(grid))
    return sol, oracle.solver.stats


def random_full_grid(rng):
    """A uniformly shuffled complete grid, produced by the SAT solver itself
    (random decision order on the empty board) and then randomly relabelled."""
    solver = CDCLSolver(N ** 3, sudoku_clauses(), decision="random", seed=rng.randrange(1 << 30))
    solver.solve()
    grid = model_to_grid(solver.model)
    perm = list(range(1, 10))
    rng.shuffle(perm)
    return [[perm[d - 1] for d in row] for row in grid]


def generate(rng, min_clues=0):
    """Generate a puzzle with a unique solution by removing clues from a full grid
    one at a time (random order), keeping a removal only if the solution stays unique.
    Returns (puzzle, solution)."""
    solution = random_full_grid(rng)
    oracle = SudokuOracle()
    clues = {(r, c): solution[r][c] for r in range(N) for c in range(N)}
    cells = list(clues)
    rng.shuffle(cells)
    for cell in cells:
        if len(clues) <= min_clues:
            break
        trial = dict(clues)
        del trial[cell]
        if oracle.is_unique(trial, solution):
            clues = trial
    puzzle = [[clues.get((r, c), 0) for c in range(N)] for r in range(N)]
    return puzzle, solution


def generate_many(n, seed=0, min_clues=0):
    rng = random.Random(seed)
    return [generate(rng, min_clues) for _ in range(n)]
