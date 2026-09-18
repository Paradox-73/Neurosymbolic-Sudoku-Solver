"""SAT solvers written from scratch: DPLL and CDCL.

Both follow the "abstract DPLL / CDCL" transition rules from the AID 851
lecture "Reasoning with DPLL and CDCL":

    DPLL : Propagate, Pure, Decide, Backtrack, Fail
    CDCL : Propagate, Decide, Conflict, Explain, Backjump, Learn, Forget,
           Restart, Fail

Literals use DIMACS convention at the API boundary (variable v >= 1,
literal v or -v).  Internally a literal is the integer 2*v (positive) or
2*v + 1 (negative), so the negation of internal literal p is ``p ^ 1`` and
its variable is ``p >> 1``.

Unit propagation uses two watched literals per clause: a clause is only
inspected when one of its two watched literals becomes false.
"""

import random
import time

UNDEF = -1  # "no reason clause" (decision, assumption or flipped literal)


def _to_int(lit):
    return 2 * lit if lit > 0 else 2 * (-lit) + 1


def _to_dimacs(p):
    return -(p >> 1) if p & 1 else p >> 1


def luby(i):
    """i-th element (1-based) of the Luby restart sequence 1,1,2,1,1,2,4,..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    while (1 << k) - 1 != i:
        i -= (1 << (k - 1)) - 1
        k = 1
        while (1 << k) - 1 < i:
            k += 1
    return 1 << (k - 1)


class _WatchedSolver:
    """Clause database + two-watched-literal unit propagation shared by both solvers."""

    def __init__(self, num_vars=0, clauses=(), trace=False):
        self.num_vars = 0
        self.val = [0, 0]        # val[p]: 1 true, -1 false, 0 unassigned
        self.level = [0]         # decision level of each variable
        self.reason = [UNDEF]    # index of antecedent clause, or UNDEF
        self.trail_pos = [0]     # position of each variable on the trail
        self.watches = [[], []]  # watches[p]: clauses watching literal p
        self.clauses = []        # list of internal-literal lists (None = deleted)
        self.learnt = []         # parallel list: True for learned clauses
        self.num_original = 0
        self.trail = []          # assigned literals in order (the "M" of the lecture)
        self.trail_lim = []      # trail index where each decision level starts
        self.qhead = 0
        self.ok = True           # False once the formula is known UNSAT
        self.trace = trace
        self.trace_rows = []
        self._pending_units = []
        self.stats = dict(decisions=0, propagations=0, conflicts=0, learned=0,
                          restarts=0, deleted=0, backtracks=0, pure=0, time=0.0)
        self.model = None
        self.core = None
        self._grow(num_vars)
        for cl in clauses:
            self.add_clause(cl)

    # ----------------------------------------------------------- variables
    def _grow(self, n):
        while self.num_vars < n:
            self.num_vars += 1
            self.val += [0, 0]
            self.level.append(0)
            self.reason.append(UNDEF)
            self.trail_pos.append(0)
            self.watches += [[], []]
            self._on_new_var()

    def _on_new_var(self):
        pass

    def new_var(self):
        """Create a fresh variable and return its DIMACS index."""
        self._grow(self.num_vars + 1)
        return self.num_vars

    def decision_level(self):
        return len(self.trail_lim)

    # ----------------------------------------------------------- clauses
    def add_clause(self, lits, learnt=False):
        """Add a clause (DIMACS literals). Returns False if the formula became UNSAT."""
        if not self.ok:
            return False
        self._cancel_until(0)
        self._grow(max((abs(l) for l in lits), default=0))
        seen = set()
        clause = []
        for lit in lits:
            if -lit in seen:
                return True  # tautology: always satisfied
            if lit not in seen:
                seen.add(lit)
                clause.append(_to_int(lit))
        if self.trace:
            # keep clauses verbatim (so "C3" means the 3rd input clause) and defer
            # unit clauses to the start of solve(), where they show up as Propagate
            if not clause:
                self.ok = False
                return False
            if len(clause) == 1:
                self._pending_units.append(len(self.clauses))
                self.clauses.append(clause)
                self.learnt.append(learnt)
            else:
                self._attach(clause, learnt)
            self.num_original += 0 if learnt else 1
            return True
        # simplify against permanent (level-0) assignments
        if any(self.val[p] == 1 for p in clause):
            return True
        clause = [p for p in clause if self.val[p] == 0]
        if not clause:
            self.ok = False
            return False
        if len(clause) == 1:
            self._enqueue(clause[0], UNDEF)
            if self._propagate() != UNDEF:
                self.ok = False
            self.clauses.append(clause)
            self.learnt.append(learnt)
            if not learnt:
                self.num_original += 1
            return self.ok
        self._attach(clause, learnt)
        if not learnt:
            self.num_original += 1
        return True

    def _attach(self, clause, learnt):
        ci = len(self.clauses)
        self.clauses.append(clause)
        self.learnt.append(learnt)
        self.watches[clause[0]].append(ci)
        self.watches[clause[1]].append(ci)
        return ci

    # ----------------------------------------------------------- assignment
    def _enqueue(self, p, reason):
        v = p >> 1
        self.val[p] = 1
        self.val[p ^ 1] = -1
        self.level[v] = len(self.trail_lim)
        self.reason[v] = reason
        self.trail_pos[v] = len(self.trail)
        self.trail.append(p)

    def _unassign(self, p):
        v = p >> 1
        self.val[p] = 0
        self.val[p ^ 1] = 0
        self.reason[v] = UNDEF

    def _cancel_until(self, lvl):
        if len(self.trail_lim) > lvl:
            start = self.trail_lim[lvl]
            for i in range(len(self.trail) - 1, start - 1, -1):
                self._unassign(self.trail[i])
            del self.trail[start:]
            del self.trail_lim[lvl:]
            self.qhead = len(self.trail)

    def _propagate(self):
        """Unit propagation to fixpoint. Returns a conflicting clause index or UNDEF."""
        val, clauses, watches, trail = self.val, self.clauses, self.watches, self.trail
        while self.qhead < len(trail):
            p = trail[self.qhead]
            self.qhead += 1
            false_lit = p ^ 1
            ws = watches[false_lit]
            i = j = 0
            n = len(ws)
            while i < n:
                ci = ws[i]
                i += 1
                c = clauses[ci]
                if c is None:          # deleted by Forget: drop lazily
                    continue
                if c[0] == false_lit:  # make sure the false literal is c[1]
                    c[0], c[1] = c[1], false_lit
                first = c[0]
                if val[first] == 1:    # clause already satisfied
                    ws[j] = ci
                    j += 1
                    continue
                for k in range(2, len(c)):  # look for a new literal to watch
                    if val[c[k]] != -1:
                        c[1], c[k] = c[k], false_lit
                        watches[c[1]].append(ci)
                        break
                else:
                    ws[j] = ci
                    j += 1
                    if val[first] == -1:   # all literals false: conflict
                        while i < n:
                            ws[j] = ws[i]
                            j += 1
                            i += 1
                        del ws[j:]
                        self.qhead = len(trail)
                        return ci
                    self.stats["propagations"] += 1
                    self._enqueue(first, ci)   # clause is unit: Propagate
                    if self.trace:
                        self._row("Propagate", f"C{ci + 1}")
            del ws[j:]
        return UNDEF

    def _flush_units(self):
        """Assign deferred unit clauses (trace mode only). False on conflict."""
        for ci in self._pending_units:
            p = self.clauses[ci][0]
            if self.val[p] == -1:
                self._pending_units = []
                return False
            if self.val[p] == 0:
                self._enqueue(p, ci)
                self.stats["propagations"] += 1
                self._row("Propagate", f"C{ci + 1}")
        self._pending_units = []
        return True

    def _extract_model(self):
        self.model = [False] + [self.val[2 * v] == 1 for v in range(1, self.num_vars + 1)]

    # ----------------------------------------------------------- tracing
    def _fmt_lit(self, p):
        d = _to_dimacs(p)
        return str(d) if d > 0 else f"¬{-d}"

    def _fmt_clause(self, lits):
        return "{" + ", ".join(self._fmt_lit(p) for p in lits) + "}"

    def _fmt_trail(self):
        starts = set(self.trail_lim)
        out = []
        for i, p in enumerate(self.trail):
            out.append(("● " if i in starts else "") + self._fmt_lit(p))
        return " ".join(out)

    def _row(self, rule, note="", C="no"):
        self.trace_rows.append((self._fmt_trail(), C, rule + (f" ({note})" if note else "")))

    def format_trace(self):
        width = max([len(r[0]) for r in self.trace_rows] + [1])
        cw = max([len(r[1]) for r in self.trace_rows] + [1])
        lines = [f"{'M':>{width}}  {'C':<{cw}}  rule", "-" * (width + cw + 20)]
        lines += [f"{m:>{width}}  {c:<{cw}}  {rule}" for m, c, rule in self.trace_rows]
        return "\n".join(lines)


class CDCLSolver(_WatchedSolver):
    """Conflict-driven clause learning solver.

    Features: 1-UIP learning (Explain until one current-level literal remains),
    non-chronological Backjump, VSIDS decision heuristic, phase saving, Luby
    restarts, deletion of long learned clauses (Forget), and incremental solving
    under assumptions with extraction of an UNSAT core over the assumptions.
    """

    def __init__(self, num_vars=0, clauses=(), *, decision="vsids", restarts=True,
                 forget=True, phase_saving=True, default_phase=True, restart_base=100,
                 var_decay=0.95, seed=0, trace=False):
        self.activity = [0.0]
        self.phase = [default_phase]
        self.default_phase = default_phase
        super().__init__(num_vars, clauses, trace=trace)
        if decision not in ("vsids", "ordered", "random"):
            raise ValueError(decision)
        self.decision = decision
        self.use_restarts = restarts
        self.use_forget = forget
        self.phase_saving = phase_saving
        self.restart_base = restart_base
        self.var_inc = 1.0
        self.var_decay = var_decay
        self.rng = random.Random(seed)
        self.max_learnts = None

    def _on_new_var(self):
        self.activity.append(0.0)
        self.phase.append(self.default_phase)

    def _unassign(self, p):
        if self.phase_saving:
            self.phase[p >> 1] = not (p & 1)
        super()._unassign(p)

    # ----------------------------------------------------------- heuristics
    def _bump(self, v):
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            self.activity = [a * 1e-100 for a in self.activity]
            self.var_inc *= 1e-100

    def _pick_branch_var(self):
        val = self.val
        if self.decision == "ordered":
            for v in range(1, self.num_vars + 1):
                if val[2 * v] == 0:
                    return v
            return 0
        if self.decision == "random":
            free = [v for v in range(1, self.num_vars + 1) if val[2 * v] == 0]
            return self.rng.choice(free) if free else 0
        best, best_act, act = 0, -1.0, self.activity
        for v in range(1, self.num_vars + 1):
            if val[2 * v] == 0 and act[v] > best_act:
                best, best_act = v, act[v]
        return best

    # ----------------------------------------------------------- conflict analysis
    def _analyze(self, confl):
        """Explain the conflict down to the first UIP. Returns (learnt clause, backjump level)."""
        if self.trace:
            return self._analyze_traced(confl)
        seen = set()
        learnt = [None]
        counter = 0
        p = None
        idx = len(self.trail) - 1
        cur = len(self.trail_lim)
        ci = confl
        while True:
            c = self.clauses[ci]
            for q in (c if p is None else c[1:]):
                v = q >> 1
                if v not in seen and self.level[v] > 0:
                    seen.add(v)
                    self._bump(v)
                    if self.level[v] == cur:
                        counter += 1
                    else:
                        learnt.append(q)
            while (self.trail[idx] >> 1) not in seen:
                idx -= 1
            p = self.trail[idx]
            idx -= 1
            ci = self.reason[p >> 1]
            seen.discard(p >> 1)
            counter -= 1
            if counter == 0:
                break
        learnt[0] = p ^ 1
        return self._finish_learnt(learnt)

    def _analyze_traced(self, confl):
        """Same result as _analyze but applies Explain explicitly, one resolution
        step at a time, so each intermediate conflict clause can be printed."""
        cur = len(self.trail_lim)
        C = list(self.clauses[confl])
        self._row("Conflict", f"C{confl + 1}", self._fmt_clause(C))
        while True:
            at_cur = [q for q in C if self.level[q >> 1] == cur]
            if len(at_cur) <= 1:
                break
            q = max(at_cur, key=lambda x: self.trail_pos[x >> 1])  # last assigned
            ri = self.reason[q >> 1]
            ante = self.clauses[ri]
            C = [x for x in C if x != q] + [x for x in ante if x != (q ^ 1) and x not in C]
            for x in ante:
                self._bump(x >> 1)
            self._row("Explain", f"with C{ri + 1}", self._fmt_clause(C))
        uip = next(q for q in C if self.level[q >> 1] == cur)
        learnt = [uip] + [q for q in C if q != uip]
        return self._finish_learnt(learnt)

    def _finish_learnt(self, learnt):
        if len(learnt) == 1:
            return learnt, 0
        # second watch = literal with the highest level among the rest
        k = max(range(1, len(learnt)), key=lambda i: self.level[learnt[i] >> 1])
        learnt[1], learnt[k] = learnt[k], learnt[1]
        return learnt, self.level[learnt[1] >> 1]

    def _analyze_final(self, a):
        """Assumption a is false: collect the assumptions that imply ¬a (the core)."""
        core = [a]
        v0 = a >> 1
        if self.level[v0] == 0:
            return core
        seen = {v0}
        for i in range(len(self.trail) - 1, self.trail_lim[0] - 1, -1):
            p = self.trail[i]
            v = p >> 1
            if v in seen:
                r = self.reason[v]
                if r == UNDEF:
                    if self.level[v] > 0:
                        core.append(p)
                else:
                    for q in self.clauses[r][1:]:
                        if self.level[q >> 1] > 0:
                            seen.add(q >> 1)
        return core

    # ----------------------------------------------------------- Forget
    def _reduce_db(self):
        locked = set()
        for p in self.trail:
            r = self.reason[p >> 1]
            if r != UNDEF:
                locked.add(r)
        cands = [ci for ci, c in enumerate(self.clauses)
                 if c is not None and self.learnt[ci] and len(c) > 2 and ci not in locked]
        cands.sort(key=lambda ci: len(self.clauses[ci]), reverse=True)
        for ci in cands[: len(cands) // 2]:
            self.clauses[ci] = None
            self.stats["deleted"] += 1

    def _num_learnts(self):
        return self.stats["learned"] - self.stats["deleted"]

    # ----------------------------------------------------------- main loop
    def solve(self, assumptions=(), max_conflicts=None, time_limit=None):
        """Return True (SAT, see .model), False (UNSAT, see .core) or None (limit hit).

        ``core`` is a subset of ``assumptions`` that is already inconsistent with
        the clauses (empty list = the clauses alone are UNSAT)."""
        t0 = time.perf_counter()
        self.model, self.core = None, None
        try:
            return self._search([_to_int(a) for a in assumptions], max_conflicts, time_limit, t0)
        finally:
            self.stats["time"] += time.perf_counter() - t0

    def _search(self, assumps, max_conflicts, time_limit, t0):
        if not self.ok:
            self.core = []
            return False
        self._grow(max((p >> 1 for p in assumps), default=0))
        self._cancel_until(0)
        if not self._flush_units():
            self.ok = False
            self.core = []
            return False
        if self.max_learnts is None:
            self.max_learnts = max(self.num_original // 3, 1000)
        restart_idx = 1
        restart_at = luby(restart_idx) * self.restart_base
        since_restart = 0
        conflicts = 0
        while True:
            confl = self._propagate()
            if confl != UNDEF:
                self.stats["conflicts"] += 1
                conflicts += 1
                since_restart += 1
                if not self.trail_lim:
                    if self.trace:
                        self._row("Fail", "conflict at level 0", self._fmt_clause(self.clauses[confl]))
                    self.ok = False
                    self.core = []
                    return False
                learnt, bt = self._analyze(confl)
                self._cancel_until(bt)
                if len(learnt) == 1:
                    self.clauses.append(learnt)
                    self.learnt.append(True)
                    self._enqueue(learnt[0], UNDEF)
                else:
                    ci = self._attach(learnt, True)
                    self._enqueue(learnt[0], ci)
                self.stats["learned"] += 1
                if self.trace:
                    self._row("Learn + Backjump", f"to level {bt}")
                self.var_inc /= self.var_decay
                if max_conflicts is not None and conflicts >= max_conflicts:
                    self._cancel_until(0)
                    return None
                if time_limit is not None and time.perf_counter() - t0 > time_limit:
                    self._cancel_until(0)
                    return None
                continue
            if self.use_restarts and since_restart >= restart_at:
                self._cancel_until(0)
                self.stats["restarts"] += 1
                restart_idx += 1
                restart_at = luby(restart_idx) * self.restart_base
                since_restart = 0
                if self.trace:
                    self._row("Restart")
                continue
            if self.use_forget and self._num_learnts() - len(self.trail) >= self.max_learnts:
                self._reduce_db()
                self.max_learnts = int(self.max_learnts * 1.1)
            # assumptions are decided first, one decision level each
            nxt = None
            while len(self.trail_lim) < len(assumps):
                a = assumps[len(self.trail_lim)]
                if self.val[a] == 1:
                    self.trail_lim.append(len(self.trail))  # already true: empty level
                elif self.val[a] == -1:
                    self.core = [_to_dimacs(p) for p in self._analyze_final(a)]
                    self._cancel_until(0)
                    return False
                else:
                    nxt = a
                    break
            if nxt is None:
                v = self._pick_branch_var()
                if v == 0:  # every variable assigned, no conflict: SAT
                    self._extract_model()
                    if self.trace:
                        self._row("SAT")
                    self._cancel_until(0)
                    return True
                nxt = 2 * v if self.phase[v] else 2 * v + 1
                self.stats["decisions"] += 1
            self.trail_lim.append(len(self.trail))
            self._enqueue(nxt, UNDEF)
            if self.trace:
                self._row("Decide")


class DPLLSolver(_WatchedSolver):
    """Classic DPLL: Pure (once, since Δ never changes), Propagate, Decide,
    chronological Backtrack, Fail.  No learning, no backjumping.

    ``decision``: 'ordered' (lowest free variable, try True first) or 'random'.
    """

    def __init__(self, num_vars=0, clauses=(), *, decision="ordered", use_pure=True,
                 seed=0, trace=False):
        super().__init__(num_vars, clauses, trace=trace)
        self.decision = decision
        self.use_pure = use_pure
        self.rng = random.Random(seed)
        # flipped[i] is True if decision level i has already been flipped by Backtrack
        self._flipped = []

    def _pure_literals(self):
        occurs = set()
        for c in self.clauses:
            if c is not None:
                occurs.update(c)
        return [p for p in occurs if (p ^ 1) not in occurs]

    def _pick(self):
        free = [v for v in range(1, self.num_vars + 1) if self.val[2 * v] == 0]
        if not free:
            return 0
        return free[0] if self.decision == "ordered" else self.rng.choice(free)

    def solve(self, max_decisions=None, time_limit=None):
        t0 = time.perf_counter()
        self.model = None
        try:
            return self._search(max_decisions, time_limit, t0)
        finally:
            self.stats["time"] += time.perf_counter() - t0

    def _search(self, max_decisions, time_limit, t0):
        if not self.ok:
            return False
        self._cancel_until(0)
        self._flipped = []
        if not self._flush_units():
            self.ok = False
            return False
        if self.use_pure:
            for p in self._pure_literals():
                if self.val[p] == 0:
                    self._enqueue(p, UNDEF)
                    self.stats["pure"] += 1
                    if self.trace:
                        self._row("Pure")
        while True:
            confl = self._propagate()
            if confl != UNDEF:
                self.stats["conflicts"] += 1
                if not any(not f for f in self._flipped):
                    # no decision left to flip: Fail
                    if self.trace:
                        self._row("Fail", "", self._fmt_clause(self.clauses[confl]))
                    self._cancel_until(0)
                    self._flipped = []
                    self.ok = False
                    return False
                # Backtrack: undo to the most recent decision that has not been flipped yet
                while self._flipped[-1]:
                    self._cancel_until(len(self.trail_lim) - 1)
                    self._flipped.pop()
                dec = self.trail[self.trail_lim[-1]]
                self._cancel_until(len(self.trail_lim) - 1)
                self._flipped.pop()
                # the flipped literal stays inside a level so a later conflict can
                # undo it; mark that level as already flipped
                self.trail_lim.append(len(self.trail))
                self._flipped.append(True)
                self._enqueue(dec ^ 1, UNDEF)
                self.stats["backtracks"] += 1
                if self.trace:
                    self._row("Backtrack", "", self._fmt_clause(self.clauses[confl]))
                continue
            if max_decisions is not None and self.stats["decisions"] >= max_decisions:
                self._cancel_until(0)
                return None
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                self._cancel_until(0)
                return None
            v = self._pick()
            if v == 0:
                self._extract_model()
                if self.trace:
                    self._row("SAT")
                self._cancel_until(0)
                return True
            self.stats["decisions"] += 1
            self.trail_lim.append(len(self.trail))
            self._flipped.append(False)
            self._enqueue(2 * v, UNDEF)
            if self.trace:
                self._row("Decide")

    def _fmt_trail(self):
        # show "●" only in front of real (unflipped) decisions, as in the lecture
        starts = {s for s, f in zip(self.trail_lim, self._flipped) if not f}
        return " ".join(("● " if i in starts else "") + self._fmt_lit(p)
                        for i, p in enumerate(self.trail))


def solve_cnf(clauses, num_vars=None, solver="cdcl", **kw):
    """Convenience wrapper: returns (status, model, stats)."""
    num_vars = num_vars or max((abs(l) for c in clauses for l in c), default=0)
    s = CDCLSolver(num_vars, clauses, **kw) if solver == "cdcl" else DPLLSolver(num_vars, clauses, **kw)
    status = s.solve()
    return status, s.model, s.stats
