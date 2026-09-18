# Viva preparation — likely questions and short answers

Every team member should be able to answer these without notes, and run
`scripts/demo.py` and `scripts/trace_lecture_examples.py` live.

## Encoding
**Q: How many variables and clauses?**
729 variables x(r,c,d) = "cell (r,c) holds d", numbered 81r + 9c + d.
Extended encoding: 11,988 clauses (81 cell-at-least-one, 2,916 cell-at-most-one,
243 unit-at-least-once, 8,748 unit-at-most-once). Minimal encoding: 8,829 clauses
(drops cell-at-most-one and unit-at-least-once; still equivalent for 9x9).

**Q: Why is the extended encoding faster if it is redundant?**
The extra "digit d appears somewhere in this row" clauses become unit clauses as soon as
8 cells of the row exclude d, so unit propagation does "hidden single" reasoning for
free. The minimal encoding needs search (decisions/conflicts) to find the same facts.

**Q: How are clues given to the solver?**
As assumptions (literals decided first, one per decision level), not as clauses. This
lets one solver instance keep its learned clauses across many queries, and when the clues
are contradictory the solver returns which of them are responsible (the UNSAT core).

## Solver
**Q: What is unit propagation / the two-watched-literal scheme?**
A clause with all literals false but one forces that one (Propagate rule). Each clause
watches two non-false literals; it is only visited when a watched literal becomes false,
so most clauses are never touched after an assignment. Watches need no undo on backtrack.

**Q: Explain 1-UIP learning.** Starting from the conflicting clause, repeatedly resolve
(Explain rule) with the antecedent clause of the most recently assigned literal, until
exactly one literal of the current decision level remains. That clause is learned (Learn),
and we Backjump to the second-highest level in it, where it becomes unit.
Run `scripts/trace_lecture_examples.py`: it reproduces the lecture example step by step and
learns {¬1, ¬2, ¬5}, backjumping to level 0, exactly as on the slides.

**Q: DPLL vs CDCL?** DPLL: chronological backtracking, no learning, fixed decision order.
CDCL adds Learn, Backjump (non-chronological), VSIDS (prefer variables in recent
conflicts), Restart (Luby sequence x 100 conflicts), Forget (delete half of long learned
clauses when too many).

**Q: How do you get the UNSAT core?** When an assumption a is found false, walk the trail
backwards from ¬a following antecedent clauses; the assumption decisions reached are the
core (MiniSat's analyzeFinal). Tests check that every core is itself unsatisfiable.

## Neurosymbolic part
**Q: What is "neurosymbolic" here?** The neural part gives probabilities, the symbolic part
gives hard constraints; the answer is the most probable reading that satisfies the
constraints (MAP inference under hard constraints). Neither part alone can do it: the CNN
cannot check rules, the solver cannot read images.

**Q: Why is the search correct?** Any consistent reading must change at least one cell of
every UNSAT core found (otherwise it contains that inconsistent core). Children only change
core cells; readings are expanded cheapest first with non-negative costs; so the first
consistent reading popped has minimum cost among readings built from each cell's candidate
list (top-3 + blank). This is Reiter's hitting-set diagnosis with uniform-cost search.

**Q: Why check uniqueness?** Real puzzles have exactly one solution. A reading with several
solutions usually means a clue was lost (read as blank), so we keep searching.

**Q: When does it fail?** (1) The true digit is not in the candidate list (very noisy
images). (2) A misread digit still gives a valid, uniquely solvable puzzle — logic cannot
detect it. We detect this case and flag it ("both 4 and 9 give valid puzzles, please check").

**Q: Why temperature scaling?** Costs are -log p, so probabilities must be calibrated; we
fit one temperature T on validation data by minimising negative log-likelihood.

**Q: Why MNIST test digits for the boards?** So the CNN is always evaluated on handwriting
it never saw in training.

## Limitations to state honestly
- Boards are synthetic (known grid geometry); no photo perspective/cell detection.
- Pure Python solver: ~10–100x slower than MiniSat, fine for 9x9.
- Candidate list limits repairs to top-3 + blank.
