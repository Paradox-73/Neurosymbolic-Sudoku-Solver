import itertools
import random

import pytest

from neurosudoku.sat import CDCLSolver, DPLLSolver, luby


def brute_force_sat(n, clauses):
    for bits in itertools.product([False, True], repeat=n):
        if all(any(bits[abs(l) - 1] == (l > 0) for l in c) for c in clauses):
            return True
    return False


def satisfies(model, clauses):
    return all(any(model[abs(l)] == (l > 0) for l in c) for c in clauses)


def random_cnf(rng, n, m, k=3):
    return [[rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), k)] for _ in range(m)]


@pytest.mark.parametrize("make", [
    lambda n, cl: CDCLSolver(n, cl),
    lambda n, cl: CDCLSolver(n, cl, decision="ordered", restarts=False),
    lambda n, cl: CDCLSolver(n, cl, decision="random", seed=3, restart_base=2),
    lambda n, cl: DPLLSolver(n, cl),
    lambda n, cl: DPLLSolver(n, cl, use_pure=False, decision="random"),
])
def test_random_3sat_matches_brute_force(make):
    rng = random.Random(42)
    for _ in range(150):
        n = rng.randint(3, 10)
        clauses = random_cnf(rng, n, rng.randint(1, 5 * n))
        s = make(n, clauses)
        got = s.solve()
        assert got == brute_force_sat(n, clauses)
        if got:
            assert satisfies(s.model, clauses)


def test_empty_and_trivial():
    assert CDCLSolver(0, []).solve() is True
    assert CDCLSolver(1, [[1], [-1]]).solve() is False
    assert DPLLSolver(1, [[1], [-1]]).solve() is False


def test_assumption_core_is_inconsistent_subset():
    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        n = 8
        clauses = random_cnf(rng, n, 20)
        if not brute_force_sat(n, clauses):
            continue
        assumps = [rng.choice([-1, 1]) * v for v in rng.sample(range(1, n + 1), 4)]
        s = CDCLSolver(n, clauses)
        st = s.solve(assumps)
        expected = brute_force_sat(n, clauses + [[a] for a in assumps])
        assert st == expected
        if not st:
            assert set(s.core) <= set(assumps)
            assert not brute_force_sat(n, clauses + [[a] for a in s.core])
            checked += 1
        # the solver stays usable for further (incremental) calls
        assert s.solve() is True
    assert checked > 10


def test_incremental_add_clause():
    s = CDCLSolver(2, [[1, 2]])
    assert s.solve() is True
    s.add_clause([-1])
    assert s.solve() is True and s.model[2]
    s.add_clause([-2])
    assert s.solve() is False


def test_luby():
    assert [luby(i) for i in range(1, 16)] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]


def test_lecture_cdcl_example_trace():
    # the clause set of the lecture's "CDCL Execution Example"
    s = CDCLSolver(7, [[1], [-1, 2], [-3, 4], [-5, -6], [-1, -5, 7], [-2, -5, 6, -7]],
                   decision="ordered", trace=True)
    assert s.solve() is True
    rules = [r[2].split(" (")[0] for r in s.trace_rows]
    assert rules[:10] == ["Propagate", "Propagate", "Decide", "Propagate", "Decide",
                          "Propagate", "Propagate", "Conflict", "Explain", "Explain"]
    # learned clause {¬1, ¬2, ¬5}; backjump to level 0 asserting ¬5, as on the slides
    assert set(s.trace_rows[9][1].strip("{}").split(", ")) == {"¬1", "¬2", "¬5"}
    assert s.trace_rows[10][0] == "1 2 ¬5"


def test_lecture_dpll_example_fails():
    s = DPLLSolver(4, [[1, -2], [-1, -2], [2, 3], [-3, 2], [1, 4]], trace=True)
    assert s.solve() is False
    rules = [r[2] for r in s.trace_rows]
    assert rules[0] == "Pure" and "Backtrack" in rules and rules[-1] == "Fail"
