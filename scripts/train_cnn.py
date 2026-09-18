"""Train the cell-reading CNN on MNIST (+ blank tiles) and save models/digit_cnn.pt."""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from neurosudoku.perception import train  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-noise", type=float, default=0.3,
                    help="max std of Gaussian pixel noise used as augmentation")
    ap.add_argument("--out", default=os.path.join("models", "digit_cnn.pt"))
    args = ap.parse_args()
    train(epochs=args.epochs, max_noise=args.max_noise, out=args.out)
