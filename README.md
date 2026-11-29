# Neurosymbolic Sudoku Solver

**AID 851 — Project Report Work**

A photo-like Sudoku board of **handwritten digits** is read by a **neural network**
(CNN), turned into **propositional logic (CNF)**, and solved by a **CDCL SAT solver
written from scratch**. When the network misreads a digit, the solver's **UNSAT
core** (the set of clues that contradict each other) tells us *which* cells to
re-read, and a cost-ordered search picks the most probable consistent reading —
so the whole pipeline stays sound even when perception is uncertain.

```
board image ──CNN──▶ p(cell = blank, 1..9) ──CNF──▶ CDCL ──SAT──▶ solution
                              ▲                    │
                              └── repair ◀── UNSAT core
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install numpy pillow matplotlib pytest
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

python -m pytest -q tests            # 46 tests
python scripts/trace_lecture_examples.py   # replay the lecture DPLL/CDCL examples
python scripts/demo.py --noise 0.4   # one board, end to end
```

The CNN is already trained (`models/digit_cnn.pt`, 99.06% validation accuracy).
Retrain it with `python scripts/train_cnn.py` (~5 min on CPU; downloads MNIST
to `data/` automatically).

## What is in this repo

| Path | Contents |
|---|---|
| `src/neurosudoku/sat.py` | DPLL and CDCL solvers from scratch (watched literals, 1-UIP clause learning, backjumping, VSIDS, Luby restarts, clause deletion) with assumptions + UNSAT cores and a lecture-style trace |
| `src/neurosudoku/cnf.py` | Sudoku → CNF (extended and minimal encodings, 729 variables), DIMACS export **and** import |
| `src/neurosudoku/sudoku.py` | Incremental SAT oracle, uniqueness check, puzzle generator, brute-force solvers for small instances |
| `src/neurosudoku/render.py` | Draws boards from MNIST test digits, adds Gaussian noise, cuts cells back out |
| `src/neurosudoku/perception.py` | `DigitCNN`, training loop, temperature calibration, `CellReader` |
| `src/neurosudoku/neurosymbolic.py` | Core-guided repair search (best-first, plus a beam-search alternative) + the no-feedback / greedy baselines |
| `scripts/train_cnn.py` | Train the digit CNN (MNIST digits 1–9 + 6,000 blank cells, noise augmentation, one-cycle Adam) |
| `scripts/demo.py` | One-board end-to-end demo (`--noise`, `--seed`, `--out`) |
| `scripts/evaluate.py` | All report experiments (`--quick` = smoke run on 25 boards) |
| `scripts/trace_lecture_examples.py` | Step-by-step replay of the lecture's DPLL / CDCL examples |
| `scripts/build_report.py` | Compile `report/report.tex` → `report/report.pdf` (two xelatex passes) |
| `tests/` | 46 tests: solvers vs brute force on 750 random 3-SAT formulas, UNSAT-core correctness, CNF encodings, DIMACS roundtrip, renderer, repair, model paths |
| `report/report.tex` | Project report (LaTeX source); compiled PDF in `report/report.pdf`; figures in `report/figures/` |
| `results/summary.md` | Generated result tables |
| `docs/project_outline.md`, `docs/viva_prep.md` | Project outline and viva preparation |
| `pyproject.toml` | Packaging metadata (src layout, dependencies, pytest config) |

## How it works

1. **Perception** — a board is rendered from MNIST digits (white digit on black,
   28×28 tiles, 272×272 board) with optional Gaussian noise. The CNN outputs a
   calibrated probability distribution `p(cell = blank, 1..9)` per cell
   (temperature `T = 1.05` fitted on validation data).
2. **Encoding** — variable `x(r, c, d)` means cell `(r, c)` contains digit `d`:
   729 variables, 11,988 clauses (extended encoding) or 8,829 (minimal).
   DIMACS export/import round-trips for interchange with other solvers.
3. **Reasoning** — the from-scratch CDCL solver (watched literals, 1-UIP
   conflict analysis, backjumping, VSIDS, Luby restarts) finds a satisfying
   assignment; UNSAT cores identify the clues responsible for a contradiction.
4. **Feedback repair** — if the most probable reading is inconsistent, a
   uniform-cost best-first search over top-3 candidate digits per cell picks the
   most probable consistent reading (`min \u2211 −log p_i(h_i)`), capped at
   300 SAT calls. A uniqueness check flags boards whose answer is ambiguous.

## Results (200 puzzles, seed 2026)

 End-to-end visual Sudoku — CNN-only vs neurosymbolic repair:

| noise | CNN-only | Greedy core-dropping | **Repair (ours)** |
|---|---|---|---|
| 0.00 | 85.5% | 86.5% | **99.5%** |
| 0.20 | 76.0% | 77.5% | **95.5%** |
| 0.30 | 72.5% | 73.0% | **95.5%** |
| 0.40 | 44.0% | 55.5% | **89.5%** |

Key ablations at noise 0.40: dropping the uniqueness check costs 18.5 points
(89.5% → 71.0%); CDCL solves hard classics (Inkala 2012, 17-clue) in
~0.6 ms median where DPLL needs up to 10 s on the minimal encoding.
Full tables: `results/summary.md` — regenerate with `python scripts/evaluate.py`.

## Commands

| What | Command | Time |
|---|---|---|
| Unit tests (46) | `python -m pytest -q tests` | ~7 s |
| Lecture DPLL/CDCL trace | `python scripts/trace_lecture_examples.py` | 1 s |
| Train the CNN | `python scripts/train_cnn.py` | ~5 min |
| End-to-end demo | `python scripts/demo.py --noise 0.4` | ~10 s |
| All experiments | `python scripts/evaluate.py` (`--quick` smoke) | ~15 min |
| Build the report PDF | `python scripts/build_report.py` | ~30 s |

Shortcuts: `make test | trace | demo | evaluate | train | clean`.

## Troubleshooting

- **Missing model** — `FileNotFoundError` tells you to run
  `python scripts/train_cnn.py`. The trained weights live in `models/digit_cnn.pt`.
- **MNIST download** — first training/demo run downloads MNIST into `data/`
  (gitignored). If it stalls, check your network and re-run; the error message
  says exactly which files are expected.
- **Torch install too large** — use the CPU wheel:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
- **Report build** — needs `xelatex` on PATH (TeX Live / MacTeX). Only
  `report/report.tex` and `report/report.pdf` are tracked; LaTeX intermediates
  are gitignored.
- **Import errors** — tests insert `src/` into `sys.path` automatically;
  `pip install -e .` (via `pyproject.toml`) also works.

## Team

| Name | Roll number | Role |
|---|---|---|
| Kanav Bhardwaj | IMT2023024 | Report (LaTeX), DIMACS parser, CNF/DIMACS tests |
| Aarpeet Chandrasekhar | IMT2023011 | CI, dependency pinning, report build & gitignore hygiene |
| Kaushalraj Puwar | IMT2023063 | Model-path fixes, beam-search repair strategy, Makefile + license, packaging (`pyproject.toml`), README |

## License

MIT — see `LICENSE`.
