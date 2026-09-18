"""Run every experiment in the report and write results/ + report/figures/.

    python scripts/evaluate.py            # full run (about 10-20 minutes on a laptop CPU)
    python scripts/evaluate.py --quick    # small smoke run

Experiments
  1. Symbolic solver benchmark: DPLL vs CDCL variants vs CNF encodings.
  2. End-to-end visual Sudoku over increasing image noise:
       CNN only -> SAT (no feedback)  vs  greedy core dropping  vs  neurosymbolic repair.
  3. Ablations of the repair loop (candidate list size k, uniqueness check).
"""

import argparse
import json
import os
import statistics as st
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neurosudoku.cnf import puzzle_cnf  # noqa: E402
from neurosudoku.neurosymbolic import (NeuroSymbolicSolver, candidate_lists,  # noqa: E402
                                       solve_greedy_drop, solve_no_feedback)
from neurosudoku.perception import CellReader  # noqa: E402
from neurosudoku.render import DigitBank, extract_tiles, render_board  # noqa: E402
from neurosudoku.sat import CDCLSolver, DPLLSolver  # noqa: E402
from neurosudoku.sudoku import CLASSIC, SudokuOracle, generate_many, parse, to_string  # noqa: E402

# categorical slots 1-4 of the validated default palette (fixed order)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_puzzles(path, n, seed):
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        if data["seed"] == seed and len(data["puzzles"]) >= n:
            return [(parse(p), parse(s)) for p, s in data["puzzles"][:n]]
    t = time.perf_counter()
    pairs = generate_many(n, seed=seed)
    print(f"generated {n} puzzles in {time.perf_counter() - t:.1f}s")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"seed": seed, "puzzles": [[to_string(p), to_string(s)] for p, s in pairs]}, f)
    return pairs


# ------------------------------------------------------------------ experiment 1
def solver_benchmark(puzzles, time_limit):
    configs = {
        "CDCL: VSIDS + restarts, extended CNF": lambda cnf: CDCLSolver(729, cnf),
        "CDCL: VSIDS + restarts, minimal CNF": lambda cnf: CDCLSolver(729, cnf),
        "CDCL: fixed-order decisions": lambda cnf: CDCLSolver(729, cnf, decision="ordered"),
        "CDCL: no restarts": lambda cnf: CDCLSolver(729, cnf, restarts=False),
        "DPLL: extended CNF": lambda cnf: DPLLSolver(729, cnf),
        "DPLL: minimal CNF": lambda cnf: DPLLSolver(729, cnf),
    }
    rows = {}
    for name, make in configs.items():
        enc = "minimal" if "minimal" in name else "extended"
        recs = []
        for label, grid in puzzles:
            s = make(puzzle_cnf(grid, enc))
            t = time.perf_counter()
            res = s.solve(time_limit=time_limit)
            recs.append(dict(puzzle=label, solved=res is True, time=time.perf_counter() - t,
                             decisions=s.stats["decisions"], conflicts=s.stats["conflicts"],
                             propagations=s.stats["propagations"]))
        rows[name] = recs
        ok = [r for r in recs if r["solved"]]
        print(f"  {name:40s} solved {len(ok)}/{len(recs)}  "
              f"median {st.median(r['time'] for r in recs) * 1000:.1f} ms  "
              f"mean decisions {st.mean(r['decisions'] for r in recs):.0f}")
    return rows


# ------------------------------------------------------------------ experiment 2
def board_probs(reader, bank, puzzle, idx, noise, seed):
    rng = np.random.default_rng([seed, idx, int(round(noise * 1000))])
    img = render_board(puzzle, bank, rng, noise)
    return img, reader.probs(extract_tiles(img))


def run_methods(P, solution, oracle, methods):
    out = {}
    for name, fn in methods.items():
        t = time.perf_counter()
        res = fn(P, oracle)
        out[name] = dict(correct=res.solution == solution, status=res.status,
                         sat_calls=res.sat_calls, time=time.perf_counter() - t,
                         repairs=len(res.repairs), flagged=bool(res.ambiguous))
    return out


def pipeline_experiment(pairs, reader, bank, noises, seed, max_calls):
    methods = {
        "No feedback (CNN top-1 -> SAT)": lambda P, o: solve_no_feedback(P, o),
        "Greedy core dropping": lambda P, o: solve_greedy_drop(P, o, max_calls),
        "Neurosymbolic repair (ours)": lambda P, o: NeuroSymbolicSolver(o, max_sat_calls=max_calls).solve(P),
    }
    results = {}
    oracle = SudokuOracle()
    for noise in noises:
        recs = []
        t0 = time.perf_counter()
        for idx, (puzzle, solution) in enumerate(pairs):
            _, P = board_probs(reader, bank, puzzle, idx, noise, seed)
            truth = np.array(puzzle).ravel()
            pred = P.argmax(1)
            cands = candidate_lists(P, 3)
            recoverable = all(any(cls == truth[i] for cls, _ in cands[i]) for i in range(81))
            rec = dict(idx=idx, cell_errors=int((pred != truth).sum()),
                       clue_errors=int(((pred != truth) & (truth != 0)).sum()),
                       blank_errors=int(((pred != truth) & (truth == 0)).sum()),
                       recoverable_top3=recoverable,
                       methods=run_methods(P, solution, oracle, methods))
            recs.append(rec)
            if oracle.solver.num_vars > 5000:  # keep the incremental oracle small
                oracle = SudokuOracle()
        results[noise] = recs
        n = len(recs)
        line = f"  noise {noise:.2f}: CNN perfect boards {sum(r['cell_errors'] == 0 for r in recs) / n:.3f}"
        for m in methods:
            line += f" | {m.split(' (')[0]} {sum(r['methods'][m]['correct'] for r in recs) / n:.3f}"
        print(line + f"  ({time.perf_counter() - t0:.0f}s)")
    return results


# ------------------------------------------------------------------ experiment 3
def ablation(pairs, reader, bank, noise, seed, max_calls):
    variants = {
        "k = 2 candidates": dict(k=2),
        "k = 3 candidates (default)": dict(k=3),
        "k = 5 candidates": dict(k=5),
        "k = 3, no uniqueness check": dict(k=3, require_unique=False),
    }
    oracle = SudokuOracle()
    out = {}
    probs = [board_probs(reader, bank, p, i, noise, seed)[1] for i, (p, _) in enumerate(pairs)]
    for name, kw in variants.items():
        recs = []
        for P, (_, solution) in zip(probs, pairs):
            t = time.perf_counter()
            res = NeuroSymbolicSolver(oracle, max_sat_calls=max_calls, **kw).solve(P)
            recs.append(dict(correct=res.solution == solution, sat_calls=res.sat_calls,
                             time=time.perf_counter() - t))
            if oracle.solver.num_vars > 5000:
                oracle = SudokuOracle()
        out[name] = recs
        print(f"  {name:30s} accuracy {sum(r['correct'] for r in recs) / len(recs):.3f}  "
              f"mean SAT calls {st.mean(r['sat_calls'] for r in recs):.1f}")
    return out


# ------------------------------------------------------------------ figures & tables
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pipeline(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noises = sorted(results)
    first = results[noises[0]][0]["methods"]
    series = [("CNN reads every cell correctly",
               [st.mean(r["cell_errors"] == 0 for r in results[s]) for s in noises])]
    series += [(m, [st.mean(r["methods"][m]["correct"] for r in results[s]) for s in noises]) for m in first]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
    markers = ["s", "o", "^", "D"]
    for (name, ys), color, mk in zip(series, COLORS, markers):
        ax.plot(noises, [100 * y for y in ys], color=color, linewidth=2, marker=mk, markersize=6,
                label=name, markeredgecolor="white", markeredgewidth=1.5)
    _style(ax)
    ax.set_xlabel("Gaussian pixel noise (std) added to the board image", color=INK, fontsize=10)
    ax.set_ylabel("Boards solved correctly (%)", color=INK, fontsize=10)
    ax.set_ylim(0, 102)
    ax.set_xticks(noises)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("End-to-end accuracy on visual Sudoku", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_solver(bench, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(bench)
    med = [1000 * st.median(r["time"] for r in bench[n]) for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=160)
    y = np.arange(len(names))[::-1]
    ax.barh(y, med, color=COLORS[0], height=0.6)
    for yi, v in zip(y, med):
        ax.text(v * 1.08, yi, f"{v:.1f} ms", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, color=INK)
    ax.set_xscale("log")
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Median solve time per puzzle (ms, log scale)", color=INK, fontsize=10)
    ax.set_title("Solver benchmark (pure Python)", color=INK, fontsize=11, loc="left")
    ax.set_xlim(right=max(med) * 6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summarise(bench, pipeline, abl, n_pairs, args):
    L = ["# Results summary", "",
         f"Puzzles: {n_pairs} generated (seed {args.seed}) + classic hard instances for the benchmark.", ""]
    L += ["## 1. Solver benchmark", "",
          "| Configuration | solved | median time (ms) | max time (ms) | mean decisions | mean conflicts |",
          "|---|---|---|---|---|---|"]
    for name, recs in bench.items():
        L.append(f"| {name} | {sum(r['solved'] for r in recs)}/{len(recs)} | "
                 f"{1000 * st.median(r['time'] for r in recs):.1f} | {1000 * max(r['time'] for r in recs):.0f} | "
                 f"{st.mean(r['decisions'] for r in recs):.0f} | {st.mean(r['conflicts'] for r in recs):.0f} |")
    L += ["", "Hard classic instances:", "",
          "| Configuration | " + " | ".join(CLASSIC) + " |", "|---|" + "---|" * len(CLASSIC)]
    for name, recs in bench.items():
        cells = []
        for label in CLASSIC:
            r = next(x for x in recs if x["puzzle"] == label)
            cells.append(f"{r['time'] * 1000:.0f} ms, {r['decisions']} dec" if r["solved"] else "time-out")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "## 2. End-to-end visual Sudoku", "",
          "| noise | CNN cell acc. | CNN perfect boards | truth in top-3 | "
          + " | ".join(pipeline[min(pipeline)][0]["methods"]) + " | repair: mean SAT calls | repair: wrong answers flagged ambiguous |",
          "|---" * 9 + "|"]
    for s in sorted(pipeline):
        recs = pipeline[s]
        n = len(recs)
        acc = 1 - sum(r["cell_errors"] for r in recs) / (81 * n)
        row = [f"{s:.2f}", f"{100 * acc:.2f}%", f"{100 * sum(r['cell_errors'] == 0 for r in recs) / n:.1f}%",
               f"{100 * sum(r['recoverable_top3'] for r in recs) / n:.1f}%"]
        for m in recs[0]["methods"]:
            row.append(f"{100 * sum(r['methods'][m]['correct'] for r in recs) / n:.1f}%")
        ours = "Neurosymbolic repair (ours)"
        row.append(f"{st.mean(r['methods'][ours]['sat_calls'] for r in recs):.1f}")
        wrong = [r for r in recs if not r["methods"][ours]["correct"]]
        row.append(f"{sum(r['methods'][ours]['flagged'] for r in wrong)}/{len(wrong)}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", f"## 3. Ablation at noise {args.ablation_noise}", "",
          "| Variant | accuracy | mean SAT calls | mean time (ms) |", "|---|---|---|---|"]
    for name, recs in abl.items():
        L.append(f"| {name} | {100 * st.mean(r['correct'] for r in recs):.1f}% | "
                 f"{st.mean(r['sat_calls'] for r in recs):.1f} | {1000 * st.mean(r['time'] for r in recs):.0f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="number of generated puzzles")
    ap.add_argument("--bench-n", type=int, default=50, help="generated puzzles used in the solver benchmark")
    ap.add_argument("--noises", default="0,0.2,0.3,0.35,0.4,0.45")
    ap.add_argument("--ablation-noise", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--time-limit", type=float, default=60.0, help="per-puzzle limit in the benchmark (s)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.n, args.bench_n, args.time_limit = 20, 5, 10.0

    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.join("report", "figures"), exist_ok=True)
    pairs = load_puzzles(os.path.join("data", "puzzles.json"), args.n, args.seed)

    print("1. solver benchmark")
    bench_set = [(f"gen{i}", p) for i, (p, _) in enumerate(pairs[:args.bench_n])]
    bench_set += [(k, parse(v)) for k, v in CLASSIC.items()]
    bench = solver_benchmark(bench_set, args.time_limit)

    print("2. end-to-end pipeline")
    reader, bank = CellReader(), DigitBank.mnist()
    noises = [float(x) for x in args.noises.split(",")]
    pipeline = pipeline_experiment(pairs, reader, bank, noises, args.seed, args.max_calls)

    print("3. ablation")
    abl = ablation(pairs, reader, bank, args.ablation_noise, args.seed, args.max_calls)

    with open(os.path.join("results", "results.json"), "w") as f:
        json.dump({"benchmark": bench, "pipeline": {str(k): v for k, v in pipeline.items()},
                   "ablation": abl, "args": vars(args)}, f, indent=1)
    summary = summarise(bench, pipeline, abl, len(pairs), args)
    with open(os.path.join("results", "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    plot_pipeline(pipeline, os.path.join("report", "figures", "accuracy_vs_noise.png"))
    plot_solver(bench, os.path.join("report", "figures", "solver_benchmark.png"))
    print(summary)


if __name__ == "__main__":
    main()
