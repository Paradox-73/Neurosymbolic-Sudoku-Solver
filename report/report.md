# Neurosymbolic Sudoku Solver
### Neural digit recognition combined with CDCL SAT reasoning and conflict-guided error correction

**AID 851 — Project Report**  
Team: Kanav Bhardwaj (IMT2023024), Aarpeet Chandrasekhar (IMT2023011), Kaushalraj Puwar (IMT2023063) · IIIT Bangalore · November 2026

---

## 1. Goals

1. Solve Sudoku puzzles given as **images of handwritten digits**, end to end.
2. Implement the reasoning engine ourselves: a **DPLL** and a **CDCL** SAT solver following
   the abstract transition systems taught in the course (Propagate, Decide, Conflict,
   Explain, Backjump, Learn, Forget, Restart).
3. Make the neural and symbolic parts **correct each other**: use the logical structure of
   Sudoku to detect and repair digits the neural network misread — instead of a one-way
   pipeline where any perception error ruins the answer.
4. Measure, on hundreds of boards, how much the symbolic feedback improves accuracy as
   image quality degrades, and compare solver variants.

## 2. Background

**SAT and CNF.** A CNF formula is a conjunction of clauses (disjunctions of literals). SAT
asks whether some truth assignment satisfies every clause.

**DPLL** builds an assignment M by unit propagation (a clause whose literals are all false
except one forces that one), pure-literal elimination and guessing (Decide); on a conflict it
backtracks chronologically to the last decision and flips it.

**CDCL** replaces Backtrack by conflict analysis: starting from the conflicting clause it
resolves with antecedent clauses (Explain) until the clause contains exactly one literal of
the current decision level (the *first unique implication point*, 1-UIP), learns that
clause (Learn) and jumps back non-chronologically to the second-highest level in it
(Backjump), where the learned clause propagates. Modern solvers add activity-based decisions
(VSIDS), restarts and clause deletion (Forget).

**Neurosymbolic AI** combines learned perception (neural networks: robust to noisy input,
but no guarantees) with symbolic reasoning (exact, explainable, but needs clean symbols).
Sudoku from images is a standard benchmark for this combination (e.g. SATNet, 2019).

## 3. Methodology

### 3.1 Architecture

```
board image ──► cut into 81 cells ──► CNN ──► p_i(blank, 1..9) for every cell i
                                                   │
                                                   ▼
                    Sudoku rules (CNF, 729 vars) + clues as assumptions
                                                   │
                                                   ▼
                                           CDCL SAT solver
                              SAT & unique ◄───────┴───────► UNSAT + core
                                   │                               │
                                solution            repair: re-read core cells (next
                                                    most probable digit or blank), retry
```

### 3.2 Perception (neural part)
- **Network:** 3 convolution layers (32/64/128 filters, 3×3, ReLU, max-pool) + 2 fully
  connected layers, dropout 0.3; 10 output classes: *blank* and digits 1–9.
- **Training data:** MNIST training split without digit 0 (54,077 images) + 6,000 blank tiles;
  random Gaussian pixel noise (std uniform in 0–0.3) added as augmentation; 5,000 images held
  out for validation.
- **Training:** Adam, one-cycle learning rate, 3 epochs, batch 128 (≈5 min on a laptop CPU).
  Validation accuracy **99.06 %** on noisy held-out tiles.
- **Calibration:** the repair step uses −log p as a cost, so probabilities must be honest. We
  fit a single temperature T (logits / T) minimising validation negative log-likelihood;
  T = 1.05.

### 3.3 CNF encoding (facts and constraints)
Variable x(r,c,d) is true iff cell (r,c) holds digit d: 9·9·9 = **729 variables**, numbered
81r + 9c + d.

| Constraint | Clauses | Count |
|---|---|---|
| each cell has at least one digit | (x(r,c,1) ∨ … ∨ x(r,c,9)) | 81 |
| each cell has at most one digit | (¬x(r,c,d) ∨ ¬x(r,c,d')) | 2,916 |
| each digit at least once per row/column/box | (∨ over the 9 cells of the unit) | 243 |
| each digit at most once per row/column/box | (¬x(p,d) ∨ ¬x(q,d)) for cells p≠q of a unit | 8,748 |
| **extended encoding (default)** | all of the above | **11,988** |
| **minimal encoding** | rows 1 and 4 only (logically equivalent for 9×9) | **8,829** |

Clues are **not** added as unit clauses: they are passed to the solver as **assumptions**.
The rules are loaded once, learned clauses are kept across queries, and an inconsistent set
of clues yields an **UNSAT core** — the subset of clues responsible for the contradiction.

### 3.4 SAT solvers (symbolic part, written from scratch)
Both solvers are in `src/neurosudoku/sat.py` (≈650 lines, pure Python) and share a
two-watched-literal unit propagation engine.

- **DPLL:** Pure (applied once — in DPLL the clause set never changes, so pure literals are
  fixed), Propagate, Decide (lowest-numbered free variable, True first), chronological
  Backtrack, Fail.
- **CDCL:** Propagate, Decide (VSIDS: variables bumped when they take part in conflict
  analysis, activities decayed by 0.95; phase saving), Conflict, Explain to the first UIP,
  Learn, Backjump, Restart (Luby sequence × 100 conflicts), Forget (when learned clauses
  exceed ⅓ of the original clauses, delete the longer half that is not currently a reason).
- **Assumptions and cores:** assumptions are decided first, one per level. If one is found
  false, we walk the trail backwards from its negation through antecedent clauses and collect
  the assumptions reached (MiniSat's *analyzeFinal*).
- **Trace mode:** prints the M / C / rule table used in the lecture.
  `scripts/trace_lecture_examples.py` replays both lecture examples; on the CDCL example our
  solver produces exactly the slide sequence — Conflict on C6, Explain with C5, Explain with
  C4, learned clause {¬1, ¬2, ¬5}, Backjump to level 0 asserting ¬5.

### 3.5 Neurosymbolic repair: the key contribution
A *reading* h chooses one class per cell. We look for

  h* = argmin over readings h of Σᵢ −log pᵢ(hᵢ), subject to (Sudoku rules ∧ clues of h)
  being satisfiable, with a unique solution,

i.e. the **most probable reading that obeys the rules** (MAP inference with hard logical
constraints). The CNN supplies the probabilities, the SAT solver the constraints.

**Algorithm (core-guided uniform-cost search):**
1. Each cell gets a candidate list: its top-3 classes plus *blank*, with penalty
   log p(top) − log p(candidate) ≥ 0. The CNN's top-1 reading has cost 0.
2. Pop the cheapest reading from a priority queue; solve with its clues as assumptions.
3. **UNSAT →** the solver returns a core C (clues that jointly contradict the rules). Push
   every reading obtained by switching **one cell of C** to another of its candidates.
4. **SAT →** check uniqueness (solve again with a clause blocking the found solution).
   Unique → return. Several solutions (typically a clue was read as blank) → keep as fallback,
   and also expand cells that have a plausible alternative.
5. Stop after 300 SAT calls (return the fallback if any).

**Why it is correct.** Any consistent reading must differ from h on at least one cell of every
core of h — otherwise it contains the same contradictory clues. Children only change core
cells, costs are non-negative, and readings are expanded cheapest-first, so the first
consistent reading found has minimum cost among all readings built from the candidate lists.
This is Reiter's hitting-set approach to diagnosis, with the SAT solver as the consistency
checker.

**Knowing when logic cannot decide.** If a misread digit still yields a valid puzzle with a
unique solution, no amount of reasoning can detect it. After success we try each plausible
alternative (probability within 10× of the chosen one) of every clue; if one also gives a
valid unique puzzle, the cell is **flagged for human confirmation**.

**Example** (`scripts/demo.py`, noise 0.4, figure below): the CNN reads a 6 as 2 at r3c2 and
sees a 5 in the empty cell r8c1. The first check is UNSAT with a core of 7 clues including
both cells; after 12 SAT calls the search switches r3c2 to 6 and r8c1 to blank, finds a
unique solution, and it matches the ground truth. Without feedback the pipeline simply
reports "no solution".

![Demo](figures/demo.png)

### 3.6 Baselines
- **No feedback:** trust the CNN's top-1 reading, solve once (a plain neural → symbolic pipeline).
- **Greedy core dropping:** while UNSAT, delete the least confident clue in the core (uses cores
  but never proposes a different digit and ignores uniqueness).

## 4. Data

| Data | Source | Use |
|---|---|---|
| MNIST train (60k) | LeCun et al. | CNN training (digit 0 removed) |
| MNIST test (10k) | LeCun et al. | handwriting drawn on the evaluation boards — never seen in training |
| 200 puzzles | our generator, seed 2026 | evaluation; 22–27 clues each, unique solutions |
| 2 classic hard puzzles | Inkala 2012 ("world's hardest"), a 17-clue puzzle | solver benchmark |

**Puzzle generator:** the CDCL solver fills an empty grid with random decisions; digits are
randomly relabelled; clues are removed in random order, keeping a removal only if the
solution stays unique (checked with the solver). The resulting puzzles are *minimal*: no
clue can be removed.

**Boards:** 272×272 px, 28×28 cells separated by 2-px lines, each clue a different random MNIST
test image of that digit, plus Gaussian pixel noise of std σ ∈ {0, 0.2, 0.3, 0.35, 0.4, 0.45}
to simulate poor scans.

## 5. Results

All numbers are produced by `python scripts/evaluate.py` (full tables in `results/summary.md`,
raw per-board data in `results/results.json`). Hardware: laptop CPU, pure Python.

### 5.1 Solver benchmark (50 generated + 2 classic puzzles)

| Configuration | solved | median time | max time | mean decisions | mean conflicts |
|---|---|---|---|---|---|
| CDCL, VSIDS + restarts, extended CNF | 52/52 | 0.6 ms | 29 ms | 3 | 2 |
| CDCL, VSIDS + restarts, minimal CNF | 52/52 | 10.2 ms | 413 ms | 61 | 34 |
| CDCL, fixed-order decisions | 52/52 | 1.6 ms | 34 ms | 3 | 2 |
| CDCL, no restarts | 52/52 | 1.9 ms | 20 ms | 3 | 2 |
| DPLL, extended CNF | 52/52 | 3.0 ms | 12 ms | 3 | 2 |
| DPLL, minimal CNF | 52/52 | 18.4 ms | **10,442 ms** | 883 | 879 |

| Configuration | Inkala 2012 | 17-clue puzzle |
|---|---|---|
| CDCL, extended | 29 ms, 22 decisions | 1 ms, 0 decisions |
| CDCL, minimal | 413 ms, 751 decisions | 49 ms, 98 decisions |
| DPLL, extended | 12 ms, 27 decisions | 2 ms, 0 decisions |
| DPLL, minimal | 271 ms, 1,021 decisions | **10,442 ms, 33,682 decisions** |

![Solver benchmark](figures/solver_benchmark.png)

**Observations**
- **The encoding matters more than the algorithm for Sudoku.** With the extended encoding,
  unit propagation alone performs "naked single" and "hidden single" reasoning; most generated
  puzzles and even the 17-clue puzzle need **zero** decisions.
- With the weaker minimal encoding, search is needed and **CDCL's learning pays off**: on the
  17-clue puzzle DPLL needs 33,682 decisions (10.4 s), CDCL 98 decisions (49 ms) — a ≈200×
  speed-up.
- On these small instances restarts and VSIDS bring little; the median times of all extended
  CDCL variants are within a few milliseconds.

### 5.2 End-to-end visual Sudoku (200 boards per noise level)

| noise σ | CNN cell accuracy | boards read perfectly | No feedback | Greedy dropping | **Neurosymbolic repair** | mean SAT calls |
|---|---|---|---|---|---|---|
| 0.00 | 99.81 % | 85.5 % | 85.5 % | 86.5 % | **99.5 %** | 3.0 |
| 0.20 | 99.67 % | 76.0 % | 76.0 % | 77.5 % | **95.5 %** | 9.9 |
| 0.30 | 99.62 % | 72.5 % | 72.5 % | 73.0 % | **95.5 %** | 10.3 |
| 0.35 | 99.54 % | 69.0 % | 69.0 % | 71.0 % | **98.5 %** | 10.0 |
| 0.40 | 98.94 % | 43.0 % | 44.0 % | 55.5 % | **89.5 %** | 18.6 |
| 0.45 | 90.78 % | 0.0 % | 0.0 % | 33.0 % | **42.5 %** | 181.7 |

![Accuracy vs noise](figures/accuracy_vs_noise.png)

*(The "CNN reads every cell correctly" line lies under the "No feedback" line: without feedback,
a board is solved exactly when every cell is read correctly.)*

**Observations**
- A 99.8 %-accurate cell reader still misreads at least one of 81 cells on **14.5 %** of clean
  boards, and one error is enough to make the plain pipeline fail. Board accuracy is
  roughly (cell accuracy)⁸¹.
- The symbolic feedback recovers almost all of these: **85.5 % → 99.5 %** on clean boards and
  **43 % → 89.5 %** at σ = 0.4, typically with 3–20 SAT calls (well under a second).
- Greedy dropping helps much less: deleting a clue can make the puzzle ambiguous, and it
  never proposes the correct digit.
- At σ = 0.45 the CNN is outside its training noise range (every board has errors, blanks
  are read as digits); the search often exhausts its 300-call budget. See §5.4 for a larger
  budget.

### 5.3 Ablation (σ = 0.4, 200 boards)

| Variant | accuracy | mean SAT calls | mean time |
|---|---|---|---|
| k = 2 candidates per cell | 83.0 % | 38.2 | 161 ms |
| **k = 3 (default)** | **89.5 %** | 18.6 | 102 ms |
| k = 5 | 91.5 % | 16.5 | 126 ms |
| k = 3, **no uniqueness check** | 71.0 % | 6.0 | 55 ms |

- Requiring a **unique** solution is worth **18.5 points**: many wrong readings (usually a clue
  lost as blank) are consistent but ambiguous, and the solver would return one arbitrary
  completion.
- More candidates help slightly; k = 3 is a good accuracy/cost trade-off.

### 5.4 Error analysis
- **Undetectable errors.** A misread digit can still form a valid puzzle with a unique
  solution; logic cannot distinguish it from the truth, and the most probable reading wins
  (two such boards were inspected by hand: the CNN preferred 9 over the true 4 with p = 0.64
  vs 0.36, and 5 over the true 3 with p = 0.49 vs 0.46). Our ambiguity check flagged 7 of the
  21 wrong answers at σ = 0.2–0.35, so those would be sent to a human instead of being
  returned silently.
- **Truth not in the candidate list.** At σ = 0.45, 10.5 % of boards have a cell whose true
  class is not among its top-3; no search over these candidates can fix them.
- **Budget.** On the first 60 boards at σ = 0.45, raising the limit from 300 to 2,000 SAT
  calls raises accuracy from 40.0 % to 56.7 %, at 1.2 s instead of 0.26 s per board
  (`results/budget_check.txt`). The remaining failures are mostly boards whose true class is
  missing from a candidate list.

## 6. Conclusions

1. A neural network alone is not enough: even at 99.8 % per-cell accuracy, one board in seven
   is misread, and a one-way neural → symbolic pipeline fails on all of them.
2. Feeding **UNSAT cores** back to perception turns the SAT solver into an error detector and
   localiser. Our core-guided search finds the most probable rule-consistent reading and
   raises board accuracy from 85.5 % to 99.5 % on clean images and from 43 % to 89.5 % on
   noisy ones, at the cost of a handful of extra SAT calls.
3. Global constraints (**uniqueness**) are valuable extra knowledge: removing the uniqueness
   check drops accuracy by 18.5 points.
4. On the reasoning side, a good **encoding** (redundant "at least once" clauses) matters more
   than solver features for Sudoku; when search is required, **CDCL** beats DPLL by orders of
   magnitude (≈200× on a 17-clue puzzle with the minimal encoding).
5. The system knows some of its limits: when two readings are both logically valid it flags
   the cell instead of guessing silently.

**Limitations and future work**
- Boards are synthetic (fixed grid geometry). Real photos need grid detection and perspective
  correction (e.g. OpenCV contour detection) before the same pipeline applies.
- The candidate list bounds what can be repaired; very noisy inputs need a better perception
  model (training with stronger noise, data augmentation) rather than more search.
- Replace the search by a weighted **MaxSAT** formulation (soft clauses with weights −log p),
  solved by a core-guided MaxSAT algorithm; our search is essentially that algorithm
  specialised to one-cell-at-a-time relaxations.
- Pure-Python solver: fine for 9×9, but 16×16 or 25×25 Sudoku would benefit from a C solver
  (e.g. via PySAT) — the encoding and repair code would not change.

## 7. How to reproduce

```bash
pip install numpy pillow matplotlib pytest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q tests                 # 23 tests: solvers vs brute force, cores, encodings, repair
python scripts/trace_lecture_examples.py  # lecture DPLL/CDCL examples, step by step
python scripts/train_cnn.py               # optional: retrain the CNN (model already included)
python scripts/demo.py --noise 0.4        # one board end to end
python scripts/evaluate.py                # all tables and figures of this report
```

**Testing.** The solvers are checked against brute-force enumeration on 750 random 3-SAT
formulas (five solver configurations); every UNSAT core is checked to be a subset of the
assumptions and itself unsatisfiable; the Sudoku encoding, uniqueness check, generator and
repair are covered by further tests.

## 8. Team contributions
| Member | Roll no. | Contribution |
|---|---|---|
| Kanav Bhardwaj | IMT2023024 | [to be filled] |
| Aarpeet Chandrasekhar | IMT2023011 | [to be filled] |
| Kaushalraj Puwar | IMT2023063 | [to be filled] |

## References
1. R. Nieuwenhuis, A. Oliveras, C. Tinelli. Solving SAT and SAT Modulo Theories: from an Abstract DPLL Procedure to DPLL(T). *JACM* 53(6), 2006.
2. J. Marques-Silva, K. Sakallah. GRASP: A Search Algorithm for Propositional Satisfiability. *IEEE Trans. Computers*, 1999.
3. M. Moskewicz et al. Chaff: Engineering an Efficient SAT Solver. *DAC* 2001 (watched literals, VSIDS).
4. N. Eén, N. Sörensson. An Extensible SAT-solver (MiniSat). *SAT* 2003 (assumptions, analyzeFinal).
5. M. Luby, A. Sinclair, D. Zuckerman. Optimal Speedup of Las Vegas Algorithms. *IPL* 1993.
6. R. Reiter. A Theory of Diagnosis from First Principles. *Artificial Intelligence* 32, 1987.
7. I. Lynce, J. Ouaknine. Sudoku as a SAT Problem. *AIMATH* 2006.
8. P.-W. Wang, P. Donti, B. Wilder, Z. Kolter. SATNet: Bridging deep learning and logical reasoning. *ICML* 2019.
9. C. Guo, G. Pleiss, Y. Sun, K. Weinberger. On Calibration of Modern Neural Networks. *ICML* 2017.
10. Y. LeCun, C. Cortes, C. Burges. The MNIST database of handwritten digits.
11. AID 851 lecture notes: Reasoning with DPLL and CDCL.
