"""The neurosymbolic loop: neural cell probabilities + symbolic Sudoku rules.

Problem.  The CNN gives, for every cell i, a distribution p_i over
{blank, 1..9}.  A *reading* h picks one class per cell.  We want the most
probable reading that is logically consistent with the Sudoku rules (and,
ideally, has exactly one solution, as every real puzzle does):

    h* = argmin_h  sum_i  -log p_i(h_i)     subject to  Rules AND Clues(h)  satisfiable

(MAP inference with hard logical constraints; the neural net supplies the
likelihood, the SAT solver supplies the constraint check.)

Algorithm: core-guided uniform-cost search (Reiter-style hitting sets).
    * Start from the CNN's top-1 reading (cost 0; costs are measured relative
      to it: penalty(i, k) = log p_i(top) - log p_i(k) >= 0).
    * Check the reading with the CDCL oracle, clues passed as assumptions.
    * If UNSAT, the solver returns a core: clues that jointly contradict the
      rules.  Any consistent reading must change at least one core cell, so
      the children are "the same reading with one core cell switched to one of
      its other top-k candidates" (possibly 'blank').
    * Readings are explored cheapest-first, so the first consistent reading
      popped is the minimum-cost consistent reading within the top-k candidates.
    * If a consistent reading has several solutions, a clue was probably
      missed or misread; we keep it as a fallback and also expand cells whose
      alternatives are plausible (penalty below ``ambiguity_penalty``).
"""

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .sudoku import SudokuOracle

CELLS = [(r, c) for r in range(9) for c in range(9)]


def candidate_lists(probs, k=3, min_prob=1e-4, always_blank=True):
    """Per cell: list of (class, penalty) sorted by probability: the top-k classes,
    plus 'blank' (class 0) if ``always_blank`` so any clue can be dropped.
    penalty = log p(top) - log p(class)."""
    out = []
    for p in np.asarray(probs, dtype=np.float64):
        order = np.argsort(-p)[:k]
        top = math.log(max(p[order[0]], 1e-12))
        cands = [(int(order[0]), 0.0)]
        for cls in order[1:]:
            if p[cls] >= min_prob:
                cands.append((int(cls), top - math.log(max(p[cls], 1e-12))))
        if always_blank and all(cls != 0 for cls, _ in cands):
            cands.append((0, top - math.log(max(p[0], 1e-12))))
        out.append(cands)
    return out


def argmax_grid(probs):
    labels = np.asarray(probs).argmax(1)
    return [[int(labels[9 * r + c]) for c in range(9)] for r in range(9)]


@dataclass
class Result:
    status: str                 # 'clean', 'repaired', 'fallback' or 'failed'
    solution: list = None       # 9x9 solved grid (or None)
    reading: list = None        # 9x9 grid of the clues finally used
    cost: float = 0.0           # total penalty of the reading (0 = CNN top-1)
    sat_calls: int = 0
    repairs: list = field(default_factory=list)  # (row, col, cnn_class, new_class)
    unique: bool = False
    log: list = field(default_factory=list)
    # clue cells where a different, still plausible digit ALSO gives a valid
    # puzzle with a unique solution: logic cannot decide, a human should check
    ambiguous: list = field(default_factory=list)  # (row, col, used, alternative)

    @property
    def solved(self):
        return self.solution is not None


class NeuroSymbolicSolver:
    def __init__(self, oracle=None, k=3, max_sat_calls=300, require_unique=True,
                 ambiguity_penalty=4.0, check_ambiguity=True, ambiguity_margin=math.log(10),
                 strategy="best-first", beam_width=16):
        if strategy not in ("best-first", "beam"):
            raise ValueError(f"unknown repair strategy: {strategy!r}")
        self.oracle = oracle or SudokuOracle()
        self.check_ambiguity = check_ambiguity
        self.ambiguity_margin = ambiguity_margin
        self.k = k
        self.max_sat_calls = max_sat_calls
        self.require_unique = require_unique
        self.ambiguity_penalty = ambiguity_penalty
        self.strategy = strategy
        self.beam_width = beam_width

    def solve(self, probs):
        cands = candidate_lists(probs, self.k)
        if self.strategy == "beam":
            return self._solve_beam(probs, cands)
        root = (0,) * 81
        calls = 0
        heap = [(0.0, 0, root)]
        seen = {root}
        tie = 1
        fallback = None
        log = []

        def clues_of(h):
            return {CELLS[i]: cands[i][h[i]][0] for i in range(81) if cands[i][h[i]][0] != 0}

        def cost_of(h):
            return sum(cands[i][h[i]][1] for i in range(81))

        def push_children(h, cells):
            nonlocal tie
            for i in cells:
                for alt in range(len(cands[i])):
                    if alt == h[i]:
                        continue
                    child = h[:i] + (alt,) + h[i + 1:]
                    if child not in seen:
                        seen.add(child)
                        heapq.heappush(heap, (cost_of(child), tie, child))
                        tie += 1

        while heap and calls < self.max_sat_calls:
            cost, _, h = heapq.heappop(heap)
            clues = clues_of(h)
            st, grid, core = self.oracle.solve(clues)
            calls += 1
            if st is None:
                continue
            if st is False:
                if len(log) < 50:
                    log.append(f"cost {cost:.2f}: UNSAT, core = "
                               + ", ".join(f"r{r + 1}c{c + 1}={clues[(r, c)]}" for r, c in core))
                push_children(h, [9 * r + c for r, c in core])
                continue
            unique = True
            if self.require_unique:
                calls += 1
                unique = self.oracle.is_unique(clues, grid)
            result = self._result(h, cands, grid, cost, calls, unique, log)
            if unique:
                log.append(f"cost {cost:.2f}: SAT, unique solution")
                result.status = "clean" if h == root else "repaired"
                if self.check_ambiguity:
                    result.ambiguous, extra = self._ambiguous_cells(h, cands, clues)
                    result.sat_calls += extra
                return result
            log.append(f"cost {cost:.2f}: SAT but several solutions")
            if fallback is None:
                fallback = result
            ambiguous = [i for i in range(81)
                         if any(pen <= self.ambiguity_penalty for _, pen in cands[i][1:])]
            push_children(h, ambiguous)
        if fallback is not None:
            fallback.status = "fallback"
            fallback.sat_calls = calls
            return fallback
        return Result("failed", sat_calls=calls, reading=argmax_grid(probs), log=log)

    def _solve_beam(self, probs, cands):
        """Beam-search repair (alternative to best-first):
        readings are grouped by depth = number of changes from the CNN top-1
        reading.  Every reading in the current beam is checked; UNSAT ones
        expand along their UNSAT core, and only the ``beam_width`` cheapest
        children survive to the next depth.  The returned reading is therefore
        depth-minimal rather than globally cost-minimal -- usually far fewer
        SAT calls than best-first when the CNN is mostly right, at the price
        of possibly missing a cheaper reading that changes more cells."""
        root = (0,) * 81
        calls = 0
        log = []
        fallback = None
        beam = [root]
        seen = {root}

        def clues_of(h):
            return {CELLS[i]: cands[i][h[i]][0] for i in range(81) if cands[i][h[i]][0] != 0}

        def cost_of(h):
            return sum(cands[i][h[i]][1] for i in range(81))

        while beam and calls < self.max_sat_calls:
            children = []
            for h in beam:
                if calls >= self.max_sat_calls:
                    break
                clues = clues_of(h)
                st, grid, core = self.oracle.solve(clues)
                cost = cost_of(h)
                calls += 1
                if st is None:
                    continue
                if st is False:
                    if len(log) < 50:
                        log.append(f"cost {cost:.2f}: UNSAT, core = "
                                   + ", ".join(f"r{r + 1}c{c + 1}="
                                                 f"{clues[(r, c)]}" for r, c in core))
                    cells = [9 * r + c for r, c in core]
                else:
                    unique = True
                    if self.require_unique:
                        calls += 1
                        unique = self.oracle.is_unique(clues, grid)
                    result = self._result(h, cands, grid, cost, calls, unique, log)
                    if unique:
                        log.append(f"cost {cost:.2f}: SAT, unique solution")
                        result.status = "clean" if h == root else "repaired"
                        if self.check_ambiguity:
                            result.ambiguous, extra = self._ambiguous_cells(
                                h, cands, clues)
                            result.sat_calls += extra
                        return result
                    log.append(f"cost {cost:.2f}: SAT but several solutions")
                    if fallback is None:
                        fallback = result
                    cells = [i for i in range(81)
                             if any(pen <= self.ambiguity_penalty
                                    for _, pen in cands[i][1:])]
                for i in cells:
                    for alt in range(len(cands[i])):
                        if alt == h[i]:
                            continue
                        child = h[:i] + (alt,) + h[i + 1:]
                        if child not in seen:
                            seen.add(child)
                            children.append((cost_of(child), child))
            children.sort(key=lambda t: t[0])
            beam = [h for _, h in children[: self.beam_width]]
        if fallback is not None:
            fallback.status = "fallback"
            fallback.sat_calls = calls
            return fallback
        return Result("failed", sat_calls=calls,
                      reading=argmax_grid(probs), log=log)

    def _ambiguous_cells(self, h, cands, clues):
        """Try each plausible alternative digit of each clue; report those that
        also yield a consistent puzzle with a unique solution."""
        found, calls = [], 0
        for i, (r, c) in enumerate(CELLS):
            used, used_pen = cands[i][h[i]]
            if used == 0:
                continue
            for alt, pen in cands[i]:
                if alt in (0, used) or pen - used_pen > self.ambiguity_margin:
                    continue
                trial = dict(clues)
                trial[(r, c)] = alt
                st, grid, _ = self.oracle.solve(trial)
                calls += 1
                if st:
                    calls += 1
                    if self.oracle.is_unique(trial, grid):
                        found.append((r, c, used, alt))
        return found, calls

    def _result(self, h, cands, grid, cost, calls, unique, log):
        reading = [[0] * 9 for _ in range(9)]
        repairs = []
        for i, (r, c) in enumerate(CELLS):
            reading[r][c] = cands[i][h[i]][0]
            if h[i] != 0:
                repairs.append((r, c, cands[i][0][0], cands[i][h[i]][0]))
        return Result("", grid, reading, cost, calls, repairs, unique, list(log))


# ---------------------------------------------------------------- baselines
def solve_no_feedback(probs, oracle=None):
    """Pipeline without feedback: trust the CNN's top-1 reading, then solve."""
    oracle = oracle or SudokuOracle()
    reading = argmax_grid(probs)
    clues = {(r, c): reading[r][c] for r, c in CELLS if reading[r][c]}
    st, grid, _ = oracle.solve(clues)
    return Result("clean" if st else "failed", grid, reading, 0.0, 1)


def solve_greedy_drop(probs, oracle=None, max_sat_calls=300):
    """Ablation: while UNSAT, delete the least confident clue of the core
    (no alternative digits, no uniqueness reasoning)."""
    oracle = oracle or SudokuOracle()
    probs = np.asarray(probs)
    reading = argmax_grid(probs)
    clues = {(r, c): reading[r][c] for r, c in CELLS if reading[r][c]}
    calls = 0
    while calls < max_sat_calls:
        st, grid, core = oracle.solve(clues)
        calls += 1
        if st:
            final = [[clues.get((r, c), 0) for c in range(9)] for r in range(9)]
            return Result("clean" if calls == 1 else "repaired", grid, final, 0.0, calls)
        if not core:
            break
        worst = min(core, key=lambda rc: probs[9 * rc[0] + rc[1]].max())
        del clues[worst]
    return Result("failed", None, reading, 0.0, calls)
