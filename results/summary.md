# Results summary

Puzzles: 200 generated (seed 2026) + classic hard instances for the benchmark.

## 1. Solver benchmark

| Configuration | solved | median time (ms) | max time (ms) | mean decisions | mean conflicts |
|---|---|---|---|---|---|
| CDCL: VSIDS + restarts, extended CNF | 52/52 | 0.6 | 29 | 3 | 2 |
| CDCL: VSIDS + restarts, minimal CNF | 52/52 | 10.2 | 413 | 61 | 34 |
| CDCL: fixed-order decisions | 52/52 | 1.6 | 34 | 3 | 2 |
| CDCL: no restarts | 52/52 | 1.9 | 20 | 3 | 2 |
| DPLL: extended CNF | 52/52 | 3.0 | 12 | 3 | 2 |
| DPLL: minimal CNF | 52/52 | 18.4 | 10442 | 883 | 879 |

Hard classic instances:

| Configuration | inkala_2012 | clues17 |
|---|---|---|
| CDCL: VSIDS + restarts, extended CNF | 29 ms, 22 dec | 1 ms, 0 dec |
| CDCL: VSIDS + restarts, minimal CNF | 413 ms, 751 dec | 49 ms, 98 dec |
| CDCL: fixed-order decisions | 34 ms, 34 dec | 0 ms, 0 dec |
| CDCL: no restarts | 7 ms, 22 dec | 0 ms, 0 dec |
| DPLL: extended CNF | 12 ms, 27 dec | 2 ms, 0 dec |
| DPLL: minimal CNF | 271 ms, 1021 dec | 10442 ms, 33682 dec |

## 2. End-to-end visual Sudoku

| noise | CNN cell acc. | CNN perfect boards | truth in top-3 | No feedback (CNN top-1 -> SAT) | Greedy core dropping | Neurosymbolic repair (ours) | repair: mean SAT calls | repair: wrong answers flagged ambiguous |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 99.81% | 85.5% | 100.0% | 85.5% | 86.5% | 99.5% | 3.0 | 0/1 |
| 0.20 | 99.67% | 76.0% | 98.5% | 76.0% | 77.5% | 95.5% | 9.9 | 2/9 |
| 0.30 | 99.62% | 72.5% | 97.5% | 72.5% | 73.0% | 95.5% | 10.3 | 5/9 |
| 0.35 | 99.54% | 69.0% | 98.5% | 69.0% | 71.0% | 98.5% | 10.0 | 0/3 |
| 0.40 | 98.94% | 43.0% | 95.0% | 44.0% | 55.5% | 89.5% | 18.6 | 4/21 |
| 0.45 | 90.78% | 0.0% | 89.5% | 0.0% | 33.0% | 42.5% | 181.7 | 7/115 |

## 3. Ablation at noise 0.4

| Variant | accuracy | mean SAT calls | mean time (ms) |
|---|---|---|---|
| k = 2 candidates | 83.0% | 38.2 | 161 |
| k = 3 candidates (default) | 89.5% | 18.6 | 102 |
| k = 5 candidates | 91.5% | 16.5 | 126 |
| k = 3, no uniqueness check | 71.0% | 6.0 | 55 |
