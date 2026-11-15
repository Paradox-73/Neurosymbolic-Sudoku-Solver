# Neurosymbolic Sudoku Solver — AID 851 project

A photo-like Sudoku board of **handwritten digits** is read by a **neural network**
(CNN), turned into **propositional logic (CNF)**, and solved by a **CDCL SAT solver
written from scratch**. When the network misreads a digit, the solver's **UNSAT core**
(the set of clues that contradict each other) tells us *which* cells to re-read, and a
cost-ordered search picks the most probable consistent reading.

```
board image ──CNN──▶ p(cell = blank,1..9) ──CNF──▶ CDCL ──SAT──▶ solution
                                  ▲                  │
                                  └── repair ◀─ UNSAT core
```

## Setup (Windows / Linux / macOS, Python 3.10+)

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install numpy pillow matplotlib pytest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Run

| What | Command | Time |
|---|---|---|
| Unit tests (23) | `python -m pytest -q tests` | ~10 s |
| Replay the lecture's DPLL & CDCL examples | `python scripts/trace_lecture_examples.py` | 1 s |
| Train the CNN (downloads MNIST to `data/`) | `python scripts/train_cnn.py` | ~5 min CPU |
| End-to-end demo on one board | `python scripts/demo.py --noise 0.4` | ~10 s |
| All experiments of the report | `python scripts/evaluate.py` (`--quick` for a smoke run) | ~15 min |

A trained model is already at `models/digit_cnn.pt`.

## Layout

| Path | Contents |
|---|---|
| `src/neurosudoku/sat.py` | DPLL and CDCL solvers (watched literals, 1-UIP learning, backjumping, VSIDS, Luby restarts, clause deletion, assumptions + UNSAT cores, lecture-style trace) |
| `src/neurosudoku/cnf.py` | Sudoku → CNF (extended and minimal encodings), DIMACS export |
| `src/neurosudoku/sudoku.py` | Incremental SAT oracle, uniqueness check, puzzle generator |
| `src/neurosudoku/render.py` | Draws boards from MNIST test digits, adds noise, cuts cells |
| `src/neurosudoku/perception.py` | CNN, training, temperature calibration |
| `src/neurosudoku/neurosymbolic.py` | Core-guided repair search + baselines |
| `scripts/` | train / demo / evaluate / lecture traces |
| `results/summary.md` | Result tables (generated) |
| `report/report.tex` | Project report (LaTeX source; compiled PDF in `report/report.pdf`) |
| `docs/project_outline.md` | One-page outline for the 21 Sept submission |
