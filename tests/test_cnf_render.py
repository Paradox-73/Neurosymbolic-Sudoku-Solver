"""Symbolic encoding + board rendering: tests that need no MNIST and no torch."""
import random

import numpy as np
import pytest

from neurosudoku.cnf import (NUM_VARS, decode, model_to_grid, puzzle_cnf,
                              sudoku_clauses, to_dimacs, var)
from neurosudoku.render import (SIZE, TILE, DigitBank, extract_tiles,
                                 render_board)
from neurosudoku.sat import CDCLSolver
from neurosudoku.sudoku import CLASSIC, parse, solve_grid, to_string


def test_var_decode_roundtrip():
    assert NUM_VARS == 729
    for r in range(9):
        for c in range(9):
            for d in range(1, 10):
                assert decode(var(r, c, d)) == (r, c, d)
    vs = {var(r, c, d) for r in range(9) for c in range(9) for d in range(1, 10)}
    assert vs == set(range(1, 730))


@pytest.mark.parametrize("key", CLASSIC)
def test_encodings_agree_and_solution_is_valid(key):
    from neurosudoku.sudoku import is_valid_solution, respects_clues
    puzzle = parse(CLASSIC[key])
    sols = []
    for enc in ("extended", "minimal"):
        sol, _ = solve_grid(puzzle, encoding=enc)
        assert sol is not None and is_valid_solution(sol) and respects_clues(puzzle, sol)
        sols.append(to_string(sol))
    assert sols[0] == sols[1]  # same puzzle, same unique answer


def test_unknown_encoding_rejected():
    with pytest.raises(ValueError):
        sudoku_clauses("bogus")


def test_model_to_grid_and_dimacs():
    puzzle = parse(CLASSIC["clues17"])
    sol, _ = solve_grid(puzzle)
    model = {v: False for v in range(1, 730)}
    for r in range(9):
        for c in range(9):
            model[var(r, c, sol[r][c])] = True
    assert model_to_grid(model) == sol
    clauses = puzzle_cnf(puzzle)
    text = to_dimacs(clauses, comments=["test"])
    lines = text.strip().splitlines()
    assert lines[0] == "c test"
    assert lines[1] == f"p cnf 729 {len(clauses)}"
    assert all(line.endswith(" 0") for line in lines[2:])


def test_dimacs_roundtrip_and_sat():
    from neurosudoku.cnf import from_dimacs
    puzzle = parse(CLASSIC["clues17"])
    clauses = puzzle_cnf(puzzle)
    back, nv = from_dimacs(to_dimacs(clauses, comments=["roundtrip"]))
    assert nv == 729 and back == clauses
    assert CDCLSolver(nv, back).solve() is True


@pytest.mark.parametrize("bad,msg", [
    ("1 0", "header"),
    ("p cnf 2 1\n1 2", "unterminated"),
    ("p cnf 2 1\n3 0", "outside"),
    ("p cnf 2 2\n1 0", "declares"),
])
def test_dimacs_malformed_input(bad, msg):
    from neurosudoku.cnf import from_dimacs
    with pytest.raises(ValueError, match=msg):
        from_dimacs(bad)


def test_parse_roundtrip_and_bad_input():
    assert to_string(parse(CLASSIC["inkala_2012"])) == CLASSIC["inkala_2012"]
    with pytest.raises(ValueError):
        parse("123")


def _constant_bank():
    images, labels = [], []
    for d in range(1, 10):
        for _ in range(3):
            images.append(np.full((TILE, TILE), d / 10, dtype=np.float32))
            labels.append(d)
    return DigitBank(np.array(images), np.array(labels))


def test_render_extract_roundtrip():
    bank = _constant_bank()
    puzzle = parse(CLASSIC["clues17"])
    img = render_board(puzzle, bank, np.random.default_rng(0), noise=0.0)
    assert img.shape == (SIZE, SIZE)
    tiles = extract_tiles(img)
    assert tiles.shape == (81, TILE, TILE)
    for r in range(9):
        for c in range(9):
            want = puzzle[r][c] / 10 if puzzle[r][c] else 0.0
            assert np.allclose(tiles[9 * r + c], want)


def test_render_noise_is_bounded_and_seed_reproducible():
    bank = _constant_bank()
    puzzle = parse(CLASSIC["clues17"])
    a = render_board(puzzle, bank, np.random.default_rng(1), noise=0.1)
    b = render_board(puzzle, bank, np.random.default_rng(1), noise=0.1)
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0


def test_random_puzzle_solves_via_grid_api():
    from neurosudoku.sudoku import generate, is_valid_solution
    puzzle, solution = generate(random.Random(42))
    sol, stats = solve_grid(puzzle)
    assert sol == solution and stats["conflicts"] >= 0
    assert CDCLSolver(729, puzzle_cnf(puzzle)).solve() is True
