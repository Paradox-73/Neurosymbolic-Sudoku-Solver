import random

from neurosudoku.cnf import NUM_VARS, decode, model_to_grid, puzzle_cnf, sudoku_clauses, to_dimacs, var
from neurosudoku.sat import DPLLSolver
from neurosudoku.sudoku import (CLASSIC, SudokuOracle, clues_of, generate, is_valid_solution,
                                parse, respects_clues, solve_grid)


def test_variable_mapping_roundtrip():
    seen = set()
    for r in range(9):
        for c in range(9):
            for d in range(1, 10):
                v = var(r, c, d)
                assert decode(v) == (r, c, d)
                seen.add(v)
    assert seen == set(range(1, NUM_VARS + 1))


def test_clause_counts():
    assert len(sudoku_clauses("extended")) == 81 + 81 * 36 + 27 * 9 + 27 * 9 * 36  # 11988
    assert len(sudoku_clauses("minimal")) == 81 + 27 * 9 * 36                     # 8829


def test_dimacs_header():
    assert to_dimacs([[1, -2], [3]], 3).splitlines()[0] == "p cnf 3 2"


def test_classics_unique_and_valid():
    oracle = SudokuOracle()
    for txt in CLASSIC.values():
        grid = parse(txt)
        sols = oracle.solutions(clues_of(grid))
        assert len(sols) == 1
        assert is_valid_solution(sols[0]) and respects_clues(grid, sols[0])


def test_minimal_encoding_same_answer():
    grid = parse(CLASSIC["inkala_2012"])
    a, _ = solve_grid(grid, "extended")
    b, _ = solve_grid(grid, "minimal")
    assert a == b


def test_dpll_solves_a_generated_puzzle():
    puzzle, solution = generate(random.Random(1))
    s = DPLLSolver(729, puzzle_cnf(puzzle))
    assert s.solve(time_limit=60) is True
    assert model_to_grid(s.model) == solution


def test_generator_produces_unique_puzzles():
    rng = random.Random(0)
    oracle = SudokuOracle()
    for _ in range(3):
        puzzle, solution = generate(rng)
        assert is_valid_solution(solution) and respects_clues(puzzle, solution)
        assert len(oracle.solutions(clues_of(puzzle))) == 1


def test_core_points_at_conflicting_clues():
    clues = clues_of(parse(CLASSIC["inkala_2012"]))
    clues[(0, 1)] = 8  # a second 8 in the first row
    st, _, core = SudokuOracle().solve(clues)
    assert st is False
    assert set(core) == {(0, 0), (0, 1)}
