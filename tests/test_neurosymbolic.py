import random

import numpy as np

from neurosudoku.neurosymbolic import (NeuroSymbolicSolver, candidate_lists, solve_greedy_drop,
                                       solve_no_feedback)
from neurosudoku.sudoku import generate


def noisy_probs(puzzle, wrong, seed=0):
    """Near one-hot probabilities; cells in ``wrong`` are misread (top-1 wrong, truth 2nd)."""
    rng = np.random.default_rng(seed)
    P = np.full((81, 10), 0.003)
    for i in range(81):
        P[i, puzzle[i // 9][i % 9]] = 0.97
    for i in wrong:
        t = puzzle[i // 9][i % 9]
        w = int(rng.choice([d for d in range(10) if d != t]))
        P[i] = 0.005
        P[i, w], P[i, t] = 0.6, 0.35
    return P / P.sum(1, keepdims=True)


def test_candidate_penalties_are_sorted_and_nonnegative():
    P = np.random.default_rng(0).dirichlet(np.ones(10), size=81)
    for cands in candidate_lists(P, k=3):
        pens = [p for _, p in cands]
        assert pens[0] == 0.0 and pens == sorted(pens) and min(pens) >= 0


def test_clean_reading_needs_no_repair():
    puzzle, solution = generate(random.Random(3))
    res = NeuroSymbolicSolver().solve(noisy_probs(puzzle, []))
    assert res.status == "clean" and res.solution == solution and res.repairs == []


def test_misread_clues_are_repaired():
    rng = random.Random(11)
    fixed = broken = 0
    for t in range(8):
        puzzle, solution = generate(rng)
        clue_cells = [i for i in range(81) if puzzle[i // 9][i % 9]]
        P = noisy_probs(puzzle, random.Random(t).sample(clue_cells, 2), seed=t)
        fixed += NeuroSymbolicSolver().solve(P).solution == solution
        broken += solve_no_feedback(P).solution != solution
    assert fixed >= 7   # the loop recovers (almost) every board
    assert broken == 8  # trusting the CNN blindly never does


def test_greedy_drop_returns_a_grid():
    puzzle, _ = generate(random.Random(5))
    clue_cells = [i for i in range(81) if puzzle[i // 9][i % 9]]
    assert solve_greedy_drop(noisy_probs(puzzle, clue_cells[:2])).solution is not None

def test_beam_clean_reading_needs_no_repair():
    puzzle, solution = generate(random.Random(3))
    res = NeuroSymbolicSolver(strategy="beam", check_ambiguity=False).solve(noisy_probs(puzzle, []))
    assert res.status == "clean" and res.solution == solution and res.repairs == []


def test_beam_repairs_misread_clues():
    rng = random.Random(11)
    fixed = 0
    for t in range(8):
        puzzle, solution = generate(rng)
        clue_cells = [i for i in range(81) if puzzle[i // 9][i % 9]]
        P = noisy_probs(puzzle, random.Random(t).sample(clue_cells, 2), seed=t)
        fixed += NeuroSymbolicSolver(strategy="beam").solve(P).solution == solution
    assert fixed >= 7


def test_beam_respects_sat_call_budget():
    puzzle, _ = generate(random.Random(7))
    clue_cells = [i for i in range(81) if puzzle[i // 9][i % 9]]
    P = noisy_probs(puzzle, clue_cells[:2])
    res = NeuroSymbolicSolver(strategy="beam", max_sat_calls=1).solve(P)
    assert res.status == "failed" and res.sat_calls <= 1


def test_beam_reports_actual_repairs():
    puzzle, solution = generate(random.Random(9))
    clue_cells = [i for i in range(81) if puzzle[i // 9][i % 9]]
    P = noisy_probs(puzzle, clue_cells[:1])
    res = NeuroSymbolicSolver(strategy="beam").solve(P)
    assert res.solution == solution
    for r, c, cnn, new in res.repairs:
        assert res.reading[r][c] == new and cnn != new


def test_unknown_strategy_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        NeuroSymbolicSolver(strategy="bogus")
