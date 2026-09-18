"""End-to-end demo on one visual Sudoku board.

    python scripts/demo.py                         # finds a board the CNN misreads, fixes it
    python scripts/demo.py --noise 0.3 --seed 7
    python scripts/demo.py --puzzle 8000000000036...   # your own 81-char puzzle

Prints every step (CNN reading, UNSAT cores, repairs, solution) and saves a
figure to report/figures/demo.png.
"""

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neurosudoku.neurosymbolic import NeuroSymbolicSolver, argmax_grid, solve_no_feedback  # noqa: E402
from neurosudoku.perception import CellReader  # noqa: E402
from neurosudoku.render import DigitBank, extract_tiles, render_board  # noqa: E402
from neurosudoku.sudoku import generate, parse, pretty  # noqa: E402

RED, GREEN, INK, MUTED = "#e34948", "#008300", "#0b0b0b", "#8a8984"


def draw_grid(ax, grid, title, colors=None):
    ax.set_xlim(0, 9)
    ax.set_ylim(9, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    for k in range(10):
        lw = 2 if k % 3 == 0 else 0.6
        ax.plot([0, 9], [k, k], color=INK, lw=lw)
        ax.plot([k, k], [0, 9], color=INK, lw=lw)
    for r in range(9):
        for c in range(9):
            if grid[r][c]:
                col = (colors or {}).get((r, c), INK)
                ax.text(c + 0.5, r + 0.55, str(grid[r][c]), ha="center", va="center",
                        fontsize=13, color=col, fontweight="bold" if col != MUTED else "normal")
    ax.set_title(title, fontsize=10, color=INK, loc="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--noise", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--puzzle", help="81-character puzzle string, 0 or . for blanks")
    ap.add_argument("--any", action="store_true", help="do not search for a board with misreadings")
    ap.add_argument("--out", default=os.path.join("report", "figures", "demo.png"))
    args = ap.parse_args()

    reader, bank = CellReader(), DigitBank.mnist()
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    for attempt in range(200):
        if args.puzzle:
            puzzle, solution = parse(args.puzzle), None
        else:
            puzzle, solution = generate(rng)
        img = render_board(puzzle, bank, nrng, args.noise)
        P = reader.probs(extract_tiles(img))
        reading = argmax_grid(P)
        if args.any or args.puzzle or reading != puzzle:
            break

    wrong = {(r, c) for r in range(9) for c in range(9) if reading[r][c] != puzzle[r][c]}
    print("True puzzle:\n" + pretty(puzzle) + "\n")
    print("CNN reading (misread cells in brackets):\n" + pretty(reading, wrong) + "\n")
    for r, c in sorted(wrong):
        p = P[9 * r + c]
        print(f"  r{r + 1}c{c + 1}: true {puzzle[r][c] or 'blank'}, CNN says {reading[r][c] or 'blank'} "
              f"(p={p.max():.2f}; p(true)={p[puzzle[r][c]]:.3f})")

    nf = solve_no_feedback(P)
    print(f"\nWithout feedback: {'SAT' if nf.solution else 'UNSAT'}"
          + (" (wrong solution)" if solution and nf.solution and nf.solution != solution else ""))

    res = NeuroSymbolicSolver().solve(P)
    print(f"\nNeurosymbolic repair: status={res.status}, SAT calls={res.sat_calls}, cost={res.cost:.2f}")
    for line in res.log[:12]:
        print("   ", line)
    for r, c, old, new in res.repairs:
        print(f"  repaired r{r + 1}c{c + 1}: {old or 'blank'} -> {new or 'blank'}")
    for r, c, used, alt in res.ambiguous:
        print(f"  WARNING r{r + 1}c{c + 1}: {used} and {alt} both give a valid puzzle - please check")
    if res.solution:
        print("\nSolution:\n" + pretty(res.solution))
        if solution:
            print("matches ground truth:", res.solution == solution)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), dpi=150)
    axes[0].imshow(1 - img, cmap="gray", vmin=0, vmax=1)
    axes[0].axis("off")
    axes[0].set_title(f"Input image (noise std {args.noise})", fontsize=10, loc="left")
    draw_grid(axes[1], reading, "CNN reading (red = misread)", {rc: RED for rc in wrong})
    if res.solution:
        colors = {(r, c): MUTED for r in range(9) for c in range(9) if not res.reading[r][c]}
        colors.update({(r, c): GREEN for r, c, _, _ in res.repairs})
        draw_grid(axes[2], res.solution, "After repair + SAT (green = repaired clue)", colors)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out)
    print(f"\nfigure saved to {args.out}")


if __name__ == "__main__":
    main()
